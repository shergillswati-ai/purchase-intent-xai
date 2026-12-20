# E-Commerce Purchase Intent Prediction using Explainable AI

Predicts whether an online shopping session ends in a purchase, explains why, and
(in later steps) serves it through a FastAPI service and a Streamlit dashboard.

> Status: Steps 1-3 done (scaffold, config, loader, preprocessing, baseline model).

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```powershell
python -m pytest -q                      # tests
python -m src.models.train_baseline      # train + save baseline model
python -m src.models.predict_baseline    # score one example session
```

## Project layout

See `dataset/` (data + dictionary), `src/` (code), `tests/`, `notebooks/`, `models/`.
All settings live in `src/config/config.yaml`.

## Notes

- `OperatingSystems`, `Browser`, `Region`, `TrafficType` are int-coded **categories**; they are one-hot encoded, not scaled.
- Preprocessing lives inside a scikit-learn `Pipeline`, so it is fitted on training data only (no leakage).
- Only ~16% of sessions convert, so we report PR-AUC and recall, not just accuracy.
