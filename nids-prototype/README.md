# NIDS prototype · 5-class SVM on NSL-KDD

A local web prototype of the final model from `NEW_intrusion_model.ipynb` (repository root).
It loads **`artifacts/svm_5class_bagged_ensemble.pkl`** (the rare-preserving bagged RBF-SVM ensemble)
through **`artifacts/nids_final_model.py`**, which checks the SHA-256 stored in
**`artifacts/svm_5class_bagged_ensemble.json`** before unpickling.

## Run it (presentation mode)

Double-click **`start_prototype.bat`**, or:

```powershell
cd nids-prototype
python backend\app.py        # http://127.0.0.1:5050
```

The server serves the built React app from `frontend/dist`. Start-up takes ~10 s (loading the model,
reading KDDTest+, and checking that GPU predictions equal scikit-learn's). It only listens on 127.0.0.1.

## Pages

| Section | What it shows | Backend |
|---|---|---|
| Live monitor | Bento grid: random KDDTest+ connections classified every 1.5 s, flagged-vs-actual chart, detection log, saved scores, throughput, model pipeline | `GET /api/stream` |
| Try it | Load a real record of any class, edit any of the 41 fields, see the 10 member votes and the 8 derived features | `GET /api/sample`, `POST /api/predict` |
| Evaluation | All 22,544 KDDTest+ rows re-scored from the pickle: confusion matrix, per-class P/R/F1, seen vs unseen attacks | `GET /api/evaluation` (cached in `backend/cache/`) |
| Batch | Upload a CSV (headed) or raw `KDDTest+.txt`; download predictions | `POST /api/predict-csv` |
| Model card | Contents of the metadata JSON | `GET /api/model` |

## Develop

```powershell
python backend\app.py                 # terminal 1 (API on :5050)
cd frontend; npm install; npm run dev  # terminal 2 (http://localhost:5173, proxies /api)
npm run build                          # rebuild frontend/dist for presentation mode
```

## Structure (shadcn layout)

```
nids-prototype/
├─ backend/
│  ├─ app.py        Flask API + static host
│  └─ engine.py     model loading, GPU predictor, evaluation, CSV parsing
├─ frontend/        Vite + React 18 + TypeScript + Tailwind 3 (+ components.json for the shadcn CLI)
│  └─ src/
│     ├─ components/ui/interactive-tech-stack-bento-grid-with-hover-effects.tsx   adapted bento grid (GlowCard etc.)
│     ├─ components/predictor.tsx · evaluation-panel.tsx · batch-panel.tsx · metrics-view.tsx
│     ├─ lib/api.ts (typed API client, class colours) · lib/utils.ts (shadcn cn())
│     ├─ App.tsx · main.tsx · demo.tsx
├─ start_prototype.bat
└─ requirements.txt
```

`components/ui` is the folder the shadcn CLI installs components into (`components.json` → `aliases.ui`),
so components added later with `npx shadcn@latest add <name>` land next to the bento grid and share the `@/` alias.

## Environment variables (optional)

`NIDS_PORT` (default 5050) · `NIDS_DEVICE=cpu` (skip the GPU) · `NIDS_ARTIFACT_DIR`, `NIDS_DATA_DIR` (default: `../artifacts`, `../data`).
