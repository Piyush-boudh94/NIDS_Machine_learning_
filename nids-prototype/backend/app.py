"""Flask API + static host for the NIDS prototype.

Run:   python backend/app.py          (from the nids-prototype folder)
Open:  http://127.0.0.1:5050
"""
from __future__ import annotations

import io
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, abort, jsonify, request, send_from_directory

from engine import (CATEGORICAL, CLASSES, DERIVED_INFO, NUMERIC, RAW_COLUMNS, UNSEEN_ATTACKS, Engine,
                    read_uploaded_csv, summarise)

HERE = Path(__file__).resolve().parent
DIST = HERE.parent / "frontend" / "dist"
MAX_UPLOAD_ROWS = 50_000

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024            # 25 MB upload limit

print("[nids] loading model and data ...", flush=True)
ENGINE = Engine()
print(f"[nids] model loaded in {ENGINE.load_seconds}s, predicting on {ENGINE.device_name}", flush=True)
RNG = np.random.default_rng()


def num(v):
    """JSON-safe number (ints stay ints)."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if math.isnan(v) else round(float(v), 6)
    return v


def record_dict(row: pd.Series) -> dict:
    return {c: num(row[c]) if c not in CATEGORICAL else str(row[c]) for c in RAW_COLUMNS}


def result_rows(df, pred, counts, X, truth=None, attack=None, limit=None):
    rows = []
    n = len(df) if limit is None else min(limit, len(df))
    for i in range(n):
        r = {
            "protocol_type": str(df["protocol_type"].iat[i]), "service": str(df["service"].iat[i]),
            "flag": str(df["flag"].iat[i]), "src_bytes": num(df["src_bytes"].iat[i]),
            "dst_bytes": num(df["dst_bytes"].iat[i]),
            "predicted": str(pred[i]), "votes": dict(zip(CLASSES, map(int, counts[i]))),
            "agreement": int(counts[i].max()),
        }
        if truth is not None:
            t = truth[i]
            r["true_class"] = None if (t is None or (isinstance(t, float) and math.isnan(t))) else str(t)
        if attack is not None:
            r["attack"] = str(attack[i])
            r["unseen"] = str(attack[i]) in UNSEEN_ATTACKS
        rows.append(r)
    return rows


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
@app.get("/api/model")
def model_info():
    m = ENGINE.meta
    return jsonify({
        "model": m["model"], "file": m["file"], "size_bytes": m["size_bytes"], "sha256": m["sha256"],
        "sha_verified": True, "created_utc": m["created_utc"], "source_notebook": m["source_notebook"],
        "member_svm": m["member_svm"], "members": m["members"], "support_vectors_total": m["support_vectors_total"],
        "training_data": m["training_data"], "preprocessing": m["preprocessing"], "metrics": m["metrics"],
        "versions": m["versions"], "classes": CLASSES, "raw_columns": RAW_COLUMNS, "numeric": NUMERIC,
        "categorical": CATEGORICAL, "categories": ENGINE.categories,
        "derived_features": [{"name": k, "formula": v} for k, v in DERIVED_INFO.items()],
        "model_input_features": ENGINE.bundle["model_input_features"],
        "device": ENGINE.device_name, "load_seconds": ENGINE.load_seconds,
        "test_rows": int(len(ENGINE.test)),
        "test_class_counts": {c: int(len(ENGINE.test_by_class[c])) for c in CLASSES},
    })


@app.get("/api/sample")
def sample():
    """One random KDDTest+ connection, optionally of a given true class."""
    cls = request.args.get("cls")
    pool = ENGINE.test_by_class.get(cls) if cls else np.arange(len(ENGINE.test))
    if pool is None:
        abort(400, f"cls must be one of {CLASSES}")
    i = int(RNG.choice(pool))
    row = ENGINE.test.iloc[i]
    return jsonify({"index": i, "record": record_dict(row), "true_class": row["true_class"],
                    "attack": row["attack"], "unseen": row["attack"] in UNSEEN_ATTACKS,
                    "difficulty": int(row["difficulty"])})


@app.post("/api/predict")
def predict():
    body = request.get_json(silent=True) or {}
    records = body.get("records")
    if not isinstance(records, list) or not records or len(records) > 1000:
        abort(400, "send {'records': [ {41 NSL-KDD fields}, ... ]} with 1-1000 records")
    try:
        df = ENGINE.clean(pd.DataFrame(records))
    except ValueError as exc:
        abort(400, str(exc))
    pred, counts, X, ms = ENGINE.predict(df)
    out = []
    for i in range(len(df)):
        out.append({
            "predicted": str(pred[i]),
            "votes": dict(zip(CLASSES, map(int, counts[i]))),
            "agreement": int(counts[i].max()),
            "derived": {k: num(X[k].iat[i]) for k in DERIVED_INFO},
            "unknown_categories": [c for c in CATEGORICAL if str(df[c].iat[i]) not in ENGINE.categories[c]],
        })
    return jsonify({"results": out, "ms": round(ms, 2), "device": ENGINE.device_name})


@app.get("/api/stream")
def stream():
    """A batch of random KDDTest+ connections classified live (feeds the monitor cards)."""
    n = max(1, min(int(request.args.get("n", 24)), 500))
    idx = RNG.choice(len(ENGINE.test), size=n, replace=False)
    df = ENGINE.test.iloc[idx].reset_index(drop=True)
    pred, counts, X, ms = ENGINE.predict(df[RAW_COLUMNS])
    rows = result_rows(df, pred, counts, X, df["true_class"].values, df["attack"].values)
    return jsonify({"rows": rows, "ms": round(ms, 2), "device": ENGINE.device_name, "t": time.time()})


@app.post("/api/predict-csv")
def predict_csv():
    f = request.files.get("file")
    if f is None:
        abort(400, "upload a CSV file in the 'file' field")
    try:
        raw, truth, attack = read_uploaded_csv(f.read())
        if len(raw) == 0:
            raise ValueError("the file has no rows")
        if len(raw) > MAX_UPLOAD_ROWS:
            raise ValueError(f"at most {MAX_UPLOAD_ROWS:,} rows per upload (found {len(raw):,})")
        df = ENGINE.clean(raw)
    except ValueError as exc:
        abort(400, str(exc))
    except Exception as exc:  # malformed CSV
        abort(400, f"could not read the CSV: {exc}")
    pred, counts, X, ms = ENGINE.predict(df)
    truth_arr = None if truth is None else truth.to_numpy(dtype=object)
    attack_arr = None if attack is None else attack.to_numpy(dtype=object)
    resp = {
        "n": int(len(df)), "ms": round(ms, 2), "device": ENGINE.device_name, "filename": f.filename,
        "predicted_counts": {c: int((pred == c).sum()) for c in CLASSES},
        "rows": result_rows(df, pred, counts, X, truth_arr, attack_arr, limit=300),
        "has_labels": truth is not None,
    }
    if truth is not None:
        known = truth.notna().to_numpy()
        resp["unknown_labels"] = int((~known).sum())
        if known.any():
            resp["summary"] = summarise(truth_arr[known], pred[known],
                                        None if attack_arr is None else attack_arr[known])
    out = df.copy()
    out["predicted"] = pred
    for j, c in enumerate(CLASSES):
        out[f"votes_{c}"] = counts[:, j]
    if truth is not None:
        out["true_class"] = truth.values
    buf = io.StringIO()
    out.to_csv(buf, index=False)
    resp["csv"] = buf.getvalue() if len(df) <= MAX_UPLOAD_ROWS else None
    return jsonify(resp)


@app.get("/api/evaluation")
def evaluation():
    if ENGINE.evaluation_error:
        return jsonify({"status": "error", "error": ENGINE.evaluation_error}), 500
    if ENGINE.evaluation is None:
        return jsonify({"status": "running"})
    return jsonify({"status": "ready", **ENGINE.evaluation})


@app.get("/api/sample-csv")
def sample_csv():
    """20 labelled records saved next to the model, for trying the batch upload."""
    from engine import ARTIFACT_DIR
    return send_from_directory(ARTIFACT_DIR, "sample_records.csv", as_attachment=True)


@app.errorhandler(400)
def bad_request(err):
    return jsonify({"error": getattr(err, "description", str(err))}), 400


@app.errorhandler(413)
def too_large(err):
    return jsonify({"error": "file is larger than 25 MB"}), 413


# ---------------------------------------------------------------------------
# Built React app (npm run build -> frontend/dist)
# ---------------------------------------------------------------------------
@app.get("/", defaults={"path": ""})
@app.get("/<path:path>")
def spa(path):
    if path.startswith("api/"):
        abort(404)
    if not DIST.exists():
        return ("Frontend not built yet. Run: cd frontend && npm install && npm run build", 503)
    if path and (DIST / path).is_file():
        return send_from_directory(DIST, path)
    return send_from_directory(DIST, "index.html")


if __name__ == "__main__":
    port = int(os.environ.get("NIDS_PORT", 5050))
    print(f"[nids] open http://127.0.0.1:{port}", flush=True)
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
