"""Loader for the final NSL-KDD 5-class intrusion detection model.

Model: rare-preserving bagged RBF-SVM ensemble (10 members), trained in
"NEW_intrusion_model.ipynb" (Step 7.5) and selected in Step 9.

Usage
-----
    import sys; sys.path.insert(0, r"path/to/artifacts")
    import nids_final_model as nfm

    bundle = nfm.load_bundle()                       # checks the SHA-256 before unpickling
    labels = nfm.predict_records(raw_df, bundle)     # raw_df: the 41 original NSL-KDD columns
    # -> array of "Normal" / "DoS" / "Probe" / "R2L" / "U2R"

Only load pickle files you created yourself: unpickling can execute code.
Install the scikit-learn version recorded in svm_5class_bagged_ensemble.json.
"""
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.parallel import Parallel, delayed

ARTIFACT_DIR = Path(__file__).resolve().parent
MODEL_FILE = ARTIFACT_DIR / "svm_5class_bagged_ensemble.pkl"
META_FILE = ARTIFACT_DIR / "svm_5class_bagged_ensemble.json"

CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]

RAW_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login",
    "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]

# ---- Step 4: derived features (row-wise, identical for training and new data) ----
SERROR_GROUP = ["serror_rate", "srv_serror_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate"]
RERROR_GROUP = ["rerror_rate", "srv_rerror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate"]
CONTENT_GROUP = ["hot", "num_failed_logins", "num_compromised", "root_shell", "su_attempted",
                 "num_file_creations", "num_shells", "num_access_files"]


def add_derived_features(df):
    """Each new feature uses only the values of the same row, so it is computed identically for train and test."""
    out = df.copy()
    out["total_bytes"]        = out["src_bytes"] + out["dst_bytes"]                              # traffic volume
    out["src_dst_log_ratio"]  = np.log1p(out["src_bytes"]) - np.log1p(out["dst_bytes"])          # transfer direction
    out["zero_payload"]       = ((out["src_bytes"] == 0) & (out["dst_bytes"] == 0)).astype(int)  # no data at all
    out["serror_mean"]        = out[SERROR_GROUP].mean(axis=1)                                   # SYN-error evidence
    out["rerror_mean"]        = out[RERROR_GROUP].mean(axis=1)                                   # REJ-error evidence
    out["content_activity"]   = out[CONTENT_GROUP].sum(axis=1)                                   # suspicious host actions
    out["srv_host_ratio_100"] = out["dst_host_srv_count"] / (out["dst_host_count"] + 1)          # same-service vs same-host (100 conn)
    out["srv_host_ratio_2s"]  = out["srv_count"] / (out["count"] + 1)                            # same-service vs same-host (2 s)
    return out


# ---- Step 7.5: rare-preserving bagging (same code as the notebook) ----
def _fit_member(model, X, y):
    return model.fit(X, y)


class RareKeepingBaggedSVM(BaseEstimator, ClassifierMixin):
    """Under-bagging: each member = ALL rare-class rows + a different 1/n slice of the abundant classes.
    The slices do not overlap, so together the members use every training row. Prediction = majority vote."""

    def __init__(self, base_model, n_estimators=10, rare_classes=(3, 4), random_state=42, n_jobs=-1):
        self.base_model, self.n_estimators = base_model, n_estimators
        self.rare_classes, self.random_state, self.n_jobs = rare_classes, random_state, n_jobs

    def fit(self, X, y):
        y   = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        rare = np.where(np.isin(y, self.rare_classes))[0]
        slices = [[] for _ in range(self.n_estimators)]
        for c in np.setdiff1d(np.unique(y), self.rare_classes):        # stratified split of each abundant class
            for k, part in enumerate(np.array_split(rng.permutation(np.where(y == c)[0]), self.n_estimators)):
                slices[k].extend(part)
        self.member_rows_ = [np.r_[np.array(s, dtype=int), rare] for s in slices]
        self.estimators_ = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_member)(clone(self.base_model), X.iloc[rows], y[rows]) for rows in self.member_rows_)
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        votes  = np.stack([m.predict(X) for m in self.estimators_], axis=1)
        counts = np.stack([(votes == c).sum(axis=1) for c in self.classes_], axis=1)
        return self.classes_[counts.argmax(axis=1)]


# ---- loading and prediction ----
def load_bundle(model_file=MODEL_FILE, meta_file=META_FILE, verify_hash=True):
    """Load the saved bundle; refuses to unpickle if the file's SHA-256 differs from the metadata."""
    model_file, meta_file = Path(model_file), Path(meta_file)
    if verify_hash:
        expected = json.loads(meta_file.read_text(encoding="utf-8"))["sha256"]
        actual = hashlib.sha256(model_file.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {model_file.name}: the file was changed or corrupted")
    with open(model_file, "rb") as fh:
        return pickle.load(fh)


def predict_records(raw_df, bundle=None):
    """raw_df: DataFrame with the 41 original NSL-KDD columns. Returns class names."""
    bundle = bundle or load_bundle()
    missing = [c for c in bundle["raw_columns"] if c not in raw_df.columns]
    if missing:
        raise ValueError(f"missing input columns: {missing}")
    X = add_derived_features(raw_df[bundle["raw_columns"]])
    ids = bundle["model"].predict(X)
    return np.array(bundle["classes"])[ids]
