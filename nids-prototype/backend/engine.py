"""Model engine for the NIDS prototype.

Loads the final model from the repository's artifacts/ folder using the artifact's own loader
(nids_final_model.py), which checks the SHA-256 in svm_5class_bagged_ensemble.json
before unpickling. Prediction runs on the laptop GPU when PyTorch + CUDA are available
(an exact float64 re-implementation of libsvm's one-vs-one RBF decision, verified
against scikit-learn at start-up) and falls back to scikit-learn on the CPU otherwise.
"""
from __future__ import annotations

import io
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT_DIR = HERE.parents[1]                       # repository root
ARTIFACT_DIR = Path(os.environ.get("NIDS_ARTIFACT_DIR", PROJECT_DIR / "artifacts"))
DATA_DIR = Path(os.environ.get("NIDS_DATA_DIR", PROJECT_DIR / "data"))
CACHE_DIR = HERE / "cache"

sys.path.insert(0, str(ARTIFACT_DIR))
import nids_final_model as nfm  # noqa: E402  (the loader saved next to the pickle)

CLASSES = list(nfm.CLASSES)
RAW_COLUMNS = list(nfm.RAW_COLUMNS)
CATEGORICAL = ["protocol_type", "service", "flag"]
NUMERIC = [c for c in RAW_COLUMNS if c not in CATEGORICAL]

# attack name -> 5-class family (official NSL-KDD mapping, same as the notebook)
ATTACK_MAP = {"normal": "Normal"}
ATTACK_MAP.update({a: "DoS" for a in ["neptune", "smurf", "pod", "teardrop", "land", "back", "apache2", "udpstorm",
                                      "processtable", "mailbomb", "worm"]})
ATTACK_MAP.update({a: "Probe" for a in ["ipsweep", "satan", "nmap", "portsweep", "mscan", "saint"]})
ATTACK_MAP.update({a: "R2L" for a in ["guess_passwd", "ftp_write", "imap", "phf", "multihop", "warezmaster",
                                      "warezclient", "spy", "xlock", "xsnoop", "snmpguess", "snmpgetattack",
                                      "httptunnel", "sendmail", "named"]})
ATTACK_MAP.update({a: "U2R" for a in ["buffer_overflow", "loadmodule", "perl", "rootkit", "sqlattack", "xterm", "ps"]})

# the 17 attack types that appear only in KDDTest+ (never seen in training)
UNSEEN_ATTACKS = {"apache2", "mailbomb", "processtable", "udpstorm", "worm", "mscan", "saint", "httptunnel",
                  "named", "sendmail", "snmpgetattack", "snmpguess", "xlock", "xsnoop", "ps", "sqlattack", "xterm"}

DERIVED_INFO = {
    "total_bytes": "src_bytes + dst_bytes",
    "src_dst_log_ratio": "log1p(src_bytes) - log1p(dst_bytes)",
    "zero_payload": "1 if no bytes in either direction",
    "serror_mean": "mean of the 4 SYN-error rates",
    "rerror_mean": "mean of the 4 REJ-error rates",
    "content_activity": "sum of 8 host-content counters",
    "srv_host_ratio_100": "dst_host_srv_count / (dst_host_count + 1)",
    "srv_host_ratio_2s": "srv_count / (count + 1)",
}


# ---------------------------------------------------------------------------
# GPU prediction (same maths as the notebook's svc_predict_gpu, cell 7.x)
# ---------------------------------------------------------------------------
class GpuPredictor:
    """Caches each member's support vectors on the GPU and reproduces libsvm's one-vs-one votes."""

    def __init__(self, members, torch, device):
        self.torch, self.device = torch, device
        self.members = []
        for pipe in members:
            svc = pipe.named_steps["svm"]
            sv = torch.as_tensor(svc.support_vectors_, dtype=torch.float64, device=device)
            self.members.append({
                "prep": pipe[:-1],
                "classes": svc.classes_,
                "gamma": float(svc._gamma),
                "sv": sv,
                "sv_sq": (sv * sv).sum(1),
                "coef": torch.as_tensor(svc.dual_coef_, dtype=torch.float64, device=device),
                "b": torch.as_tensor(svc.intercept_, dtype=torch.float64, device=device),
                "start": np.r_[0, np.cumsum(svc.n_support_)],
            })

    def _member_predict(self, m, Z, batch=4096):
        torch = self.torch
        n_cls = len(m["classes"])
        out = np.zeros(Z.shape[0], dtype=np.int64)
        for lo in range(0, Z.shape[0], batch):
            x = torch.as_tensor(np.asarray(Z[lo:lo + batch]), dtype=torch.float64, device=self.device)
            K = torch.exp(-m["gamma"] * ((x * x).sum(1, keepdim=True) + m["sv_sq"][None, :]
                                         - 2.0 * x @ m["sv"].T).clamp_min_(0))
            v, pair, st = torch.zeros((x.shape[0], n_cls), dtype=torch.int64, device=self.device), 0, m["start"]
            for i in range(n_cls):
                for j in range(i + 1, n_cls):
                    si, sj = slice(st[i], st[i + 1]), slice(st[j], st[j + 1])
                    dec = K[:, si] @ m["coef"][j - 1, si] + K[:, sj] @ m["coef"][i, sj] + m["b"][pair]
                    v[:, i] += dec > 0
                    v[:, j] += dec <= 0
                    pair += 1
            out[lo:lo + batch] = v.argmax(1).cpu().numpy()
        return m["classes"][out]

    def member_votes(self, X):
        return np.stack([self._member_predict(m, m["prep"].transform(X)) for m in self.members], axis=1)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
class Engine:
    def __init__(self):
        t0 = time.time()
        self.meta = json.loads((ARTIFACT_DIR / "svm_5class_bagged_ensemble.json").read_text(encoding="utf-8"))
        self.bundle = nfm.load_bundle()                       # raises if the SHA-256 does not match
        self.model = self.bundle["model"]
        self.class_ids = np.asarray(self.model.classes_)      # 0..4 -> CLASSES
        self.load_seconds = round(time.time() - t0, 2)
        self.lock = threading.Lock()

        self.test = self._read_nsl(DATA_DIR / "KDDTest+.txt")
        self.test_by_class = {c: np.where(self.test["true_class"].values == c)[0] for c in CLASSES}
        train_cats = pd.read_csv(DATA_DIR / "KDDTrain+.txt", header=None, usecols=[1, 2, 3])
        self.categories = {name: sorted(set(train_cats[i]) | set(self.test[name]))
                           for i, name in zip([1, 2, 3], CATEGORICAL)}

        self.gpu, self.device_name = None, "CPU · scikit-learn"
        self._init_gpu()

        self.evaluation = None
        self.evaluation_error = None
        threading.Thread(target=self._evaluate_test_set, daemon=True).start()

    # ---- set-up -------------------------------------------------------------
    @staticmethod
    def _read_nsl(path):
        df = pd.read_csv(path, header=None, names=RAW_COLUMNS + ["attack", "difficulty"])
        df["attack"] = df["attack"].str.strip().str.lower()
        df["true_class"] = df["attack"].map(ATTACK_MAP)
        return df

    def _init_gpu(self):
        if os.environ.get("NIDS_DEVICE", "auto").lower() == "cpu":
            return
        try:
            import torch
            if not torch.cuda.is_available():
                return
            gpu = GpuPredictor(self.model.estimators_, torch, torch.device("cuda"))
            # safety check: GPU votes must equal scikit-learn's on real test rows
            X = nfm.add_derived_features(self.test[RAW_COLUMNS].iloc[:600])
            cpu_votes = np.stack([m.predict(X) for m in self.model.estimators_], axis=1)
            if np.array_equal(cpu_votes, gpu.member_votes(X)):
                self.gpu = gpu
                self.device_name = f"GPU · {torch.cuda.get_device_name(0)}"
            else:
                print("[engine] GPU votes differ from scikit-learn - using the CPU", flush=True)
        except Exception as exc:  # torch missing, driver problem, out of memory ...
            print(f"[engine] GPU unavailable ({exc}) - using the CPU", flush=True)

    # ---- prediction -----------------------------------------------------------
    def clean(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Coerce an input table to the 41 raw columns with the right types."""
        missing = [c for c in RAW_COLUMNS if c not in raw.columns]
        if missing:
            raise ValueError(f"missing columns: {', '.join(missing)}")
        df = raw[RAW_COLUMNS].copy()
        for c in CATEGORICAL:
            df[c] = df[c].astype(str).str.strip()
        bad = []
        for c in NUMERIC:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            if df[c].isna().any():
                bad.append(c)
        if bad:
            raise ValueError(f"non-numeric values in: {', '.join(bad)}")
        return df

    def member_votes(self, df):
        X = nfm.add_derived_features(df)
        with self.lock:
            if self.gpu is not None:
                return self.gpu.member_votes(X), X
            return np.stack([m.predict(X) for m in self.model.estimators_], axis=1), X

    def predict(self, df):
        """Returns predicted class names, the vote table (rows x 5) and the derived-feature frame."""
        t0 = time.perf_counter()
        votes, X = self.member_votes(df)
        counts = np.stack([(votes == c).sum(1) for c in self.class_ids], axis=1)
        pred = np.array(CLASSES)[self.class_ids[counts.argmax(1)]]   # same tie rule as RareKeepingBaggedSVM
        return pred, counts, X, (time.perf_counter() - t0) * 1000

    # ---- full KDDTest+ evaluation (cached on disk) ------------------------------
    def _evaluate_test_set(self):
        try:
            CACHE_DIR.mkdir(exist_ok=True)
            cache = CACHE_DIR / f"kddtest_eval_{self.meta['sha256'][:16]}.json"
            if cache.exists():
                self.evaluation = json.loads(cache.read_text(encoding="utf-8"))
                self.evaluation["from_cache"] = True
                return
            pred, counts, _, ms = self.predict(self.test[RAW_COLUMNS])
            self.evaluation = summarise(self.test["true_class"].values, pred, self.test["attack"].values)
            self.evaluation.update(seconds=round(ms / 1000, 2), device=self.device_name, from_cache=False)
            cache.write_text(json.dumps(self.evaluation), encoding="utf-8")
        except Exception as exc:
            self.evaluation_error = str(exc)


def summarise(truth, pred, attack_names=None):
    """Accuracy, macro-F1, per-class metrics, confusion matrix and the binary (attack vs normal) view."""
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
    truth, pred = np.asarray(truth), np.asarray(pred)
    p, r, f, s = precision_recall_fscore_support(truth, pred, labels=CLASSES, zero_division=0)
    present = [c for c in CLASSES if (truth == c).any()]
    out = {
        "n": int(len(truth)),
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(f1_score(truth, pred, labels=present, average="macro", zero_division=0)),
        "per_class": [{"cls": c, "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                       "support": int(s[i])} for i, c in enumerate(CLASSES)],
        "confusion": confusion_matrix(truth, pred, labels=CLASSES).tolist(),
    }
    is_attack, flagged = truth != "Normal", pred != "Normal"
    out["binary"] = {
        "accuracy": float((is_attack == flagged).mean()),
        "detection_rate": float(flagged[is_attack].mean()) if is_attack.any() else None,
        "false_alarm_rate": float(flagged[~is_attack].mean()) if (~is_attack).any() else None,
    }
    if attack_names is not None:
        names = np.asarray(attack_names)
        unseen = np.isin(names, list(UNSEEN_ATTACKS))
        seen = is_attack & ~unseen
        out["seen_vs_unseen"] = {
            "seen_attacks": int(seen.sum()), "seen_flagged": float(flagged[seen].mean()) if seen.any() else None,
            "unseen_attacks": int(unseen.sum()),
            "unseen_flagged": float(flagged[unseen].mean()) if unseen.any() else None,
        }
    return out


def read_uploaded_csv(raw_bytes: bytes) -> tuple[pd.DataFrame, pd.Series | None, pd.Series | None]:
    """Accepts a headed CSV (41 named columns, optional label column) or the raw headerless
    NSL-KDD format (41 / 42 / 43 columns). Returns (features, true_class or None, attack name or None)."""
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    first = text.split("\n", 1)[0]
    if "protocol_type" in first:
        df = pd.read_csv(io.StringIO(text))
        df.columns = [c.strip() for c in df.columns]
        label_col = next((c for c in ["true_label", "label", "class", "attack", "true_class"] if c in df.columns), None)
        if label_col is None:
            return df, None, None
        lab = df[label_col].astype(str).str.strip()
        if lab.isin(CLASSES).all():
            return df, lab, None
        low = lab.str.lower()
        return df, low.map(ATTACK_MAP), low
    df = pd.read_csv(io.StringIO(text), header=None)
    if df.shape[1] not in (41, 42, 43):
        raise ValueError(f"expected 41 columns (+ optional label, difficulty), found {df.shape[1]}")
    names = RAW_COLUMNS + ["attack", "difficulty"][: df.shape[1] - 41]
    df.columns = names
    if "attack" not in df.columns:
        return df, None, None
    low = df["attack"].astype(str).str.strip().str.lower()
    return df, low.map(ATTACK_MAP), low
