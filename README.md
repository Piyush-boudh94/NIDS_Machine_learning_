# NIDS Machine Learning — 5-class SVM Intrusion Detection on NSL-KDD

A network intrusion detection system (NIDS) that classifies each network connection in the **NSL-KDD**
dataset as **Normal, DoS, Probe, R2L or U2R** using Support Vector Machines. The repository contains:

* **`NEW_intrusion_model.ipynb`** — the full study, executed with all results and plots saved:
  dataset understanding → EDA → preprocessing → feature selection → splitting → four SVM models →
  evaluation on KDDTest+ → statistical comparison → feature importance.
* **`nids-prototype/`** — a local web app (Flask + React) that serves the final model.
* **`artifacts/`** — the trained final model with its loader and metadata.

## Results (official KDDTest+, 22,544 records)

| Model | Validation macro-F1 | Test accuracy | Test macro-F1 | Detection rate | False-alarm rate |
|---|---|---|---|---|---|
| Linear SVM | 0.829 | 74.01 % | 0.579 | 63.33 % | 7.83 % |
| RBF SVM (base paper's C, γ) | 0.699 | 73.63 % | 0.489 | 56.30 % | 2.52 % |
| Tuned, class-weighted RBF SVM | 0.925 | 76.14 % | 0.567 | 61.82 % | 2.81 % |
| **Bagged RBF-SVM ensemble (final)** | **0.941** | **76.20 %** | **0.581** | 61.91 % | 2.82 % |

The final model is a rare-preserving bagged ensemble of 10 RBF SVMs (C = 3, γ = 0.03, 7,567 support vectors),
selected on the validation split before KDDTest+ was used. It scores 99.58 % accuracy on the validation part of
KDDTrain+; the lower KDDTest+ score is mostly due to the 17 attack types that appear only in the test set.

---

## Quick start

**Requirements:** Python **3.10 – 3.13** ([python.org](https://www.python.org/downloads/); on Windows tick
*"Add python.exe to PATH"*) and Git. Node.js is **not** needed — the built frontend is included.

```bash
git clone https://github.com/Piyush-boudh94/NIDS_Machine_learning_.git
cd NIDS_Machine_learning_
```

| | Windows | macOS / Linux |
|---|---|---|
| 1. Install (once) | double-click **`setup.bat`** | `./setup.sh` |
| 2. Start the web app | double-click **`run_prototype.bat`** | `./run_prototype.sh` |

Then open **http://127.0.0.1:5050**. Manual equivalent:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python nids-prototype/backend/app.py
```

### The web app

| Page | What it does |
|---|---|
| Live monitor | Classifies random KDDTest+ connections every 1.5 s: flagged-vs-actual chart, detection log, throughput |
| Try it | Load a real record of any class, edit any of the 41 fields, see the 10 member votes and 8 derived features |
| Evaluation | Re-scores all 22,544 KDDTest+ rows: confusion matrix, per-class precision/recall/F1, seen vs unseen attacks |
| Batch | Upload a CSV (or raw `KDDTest+.txt`) and download the predictions |
| Model card | Model metadata: hyperparameters, metrics, versions, SHA-256 |

It uses an NVIDIA GPU through PyTorch when available and scikit-learn on the CPU otherwise — no setup needed
either way. Details and frontend development: [`nids-prototype/README.md`](nids-prototype/README.md).

### Re-running the notebook

```bash
pip install -r requirements-notebooks.txt
jupyter notebook NEW_intrusion_model.ipynb
```
The notebook finds `data/` automatically. A full run took about 20 minutes on a laptop (5 parallel CPU workers + an RTX 4050 for prediction).
On Windows, if you see *"The paging file is too small"* during the grid searches, close memory-heavy apps
or limit the parallel workers before starting Jupyter: `set LOKY_MAX_CPU_COUNT=4`.

### Using the model in your own code

```python
import sys; sys.path.insert(0, "artifacts")
import pandas as pd, nids_final_model as nfm

bundle = nfm.load_bundle()                                   # verifies the SHA-256 before unpickling
df = pd.read_csv("artifacts/sample_records.csv")
print(nfm.predict_records(df[nfm.RAW_COLUMNS], bundle))      # -> ['DoS', 'DoS', ..., 'Normal', ...]
```

## Repository layout

```
.
├── NEW_intrusion_model.ipynb       the study (executed, with outputs)
├── nids-prototype/
│   ├── backend/   app.py (Flask API + static host) · engine.py (model, GPU predictor, evaluation)
│   └── frontend/  React 18 + TypeScript + Tailwind source, and dist/ (prebuilt)
├── artifacts/
│   ├── svm_5class_bagged_ensemble.pkl    final model
│   ├── svm_5class_bagged_ensemble.json   metadata: SHA-256, metrics, library versions
│   ├── nids_final_model.py               loader + derived features + predict_records()
│   └── sample_records.csv                20 labelled test records
├── data/          NSL-KDD: KDDTrain+.txt (125,973 rows) · KDDTest+.txt (22,544 rows)
├── docs/          notebook guide · base paper (PDF)
├── setup.bat / setup.sh · run_prototype.bat / run_prototype.sh
└── requirements.txt · requirements-notebooks.txt
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `pip install` fails building numpy / scikit-learn | You are on Python 3.14+ or older than 3.10. Install Python 3.12, delete `.venv`, run setup again. |
| Model fails to load / `InconsistentVersionWarning` | The pickle needs **scikit-learn 1.7.2** exactly — install from `requirements.txt` and don't upgrade it. |
| Port 5050 already in use | Set another port: `NIDS_PORT=5051` (Windows: `set NIDS_PORT=5051`). |
| Force CPU even with a GPU | `NIDS_DEVICE=cpu` |

## Dataset and references

* NSL-KDD — Canadian Institute for Cybersecurity, University of New Brunswick: <https://www.unb.ca/cic/datasets/nsl.html>
* Base paper: *Machine learning-based intrusion detection framework using NSL-KDD dataset* (in `docs/`).
* Tavallaee et al. (2009), *A detailed analysis of the KDD CUP 99 data set* — the NSL-KDD paper.

Pickle files can run code when loaded: only load the model in this repository or one you trained yourself.
