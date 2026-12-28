# E-Commerce Purchase Intent Prediction using Explainable AI

[![CI](https://github.com/shergillswati-ai/purchase-intent-xai/actions/workflows/ci.yml/badge.svg)](https://github.com/shergillswati-ai/purchase-intent-xai/actions/workflows/ci.yml)

Predicts whether an online shopping session ends in a purchase, and (in the next steps)
explains each prediction with SHAP and LIME and serves it through a FastAPI service and a
Streamlit dashboard.

> **Status:** data, EDA, feature engineering, model comparison, explainability (SHAP, LIME,
> model card), the FastAPI service, the Streamlit dashboard, Docker, MLflow logging and GitHub
> Actions CI are done (CI is green). The demo video comes last (see the roadmap at the bottom).

## Screenshots

**Dashboard: overview.** Accuracy is a trap (84.3% by predicting "no purchase"), and 55% of sessions have `PageValues = 0`.

![Dashboard overview](docs/images/dashboard-overview.jpeg)

**Live scoring.** One session in, a probability, a yes/no decision and the reasons (SHAP) out.

![Live scoring](docs/images/dashboard-live-scoring.jpeg)

**Model comparison.** Cross-validated PR-AUC, with and without `PageValues`.

![Model comparison](docs/images/dashboard-model-comparison.jpeg)

**Explainability.** SHAP importance, example sessions and how far LIME agrees with SHAP.

![Explainability](docs/images/dashboard-explainability.jpeg)

**MLflow.** The `no_pagevalues` run (the deployed variant): parameters and metrics.

![MLflow run](docs/images/mlflow-metrics.jpeg)

<details>
<summary>More metrics from the same run</summary>

![MLflow run, remaining metrics](docs/images/mlflow-metrics-2.jpeg)

</details>

## What the data says

12,000 browsing sessions, 17 behaviour columns, and one target (`Converted`). Only **15.7%** of
sessions end in a purchase, so accuracy is a trap: predicting "no purchase" every time is 84.3%
accurate and finds no buyers. This project judges models by **PR-AUC and recall**.

![Class balance](docs/images/01_class_balance.png)

### The most important finding: `PageValues`

None of the 6,612 sessions with `PageValues = 0` bought anything, and `PageValues` is only known
late in a purchase journey. A model that uses it looks great but may not be usable for early,
live predictions. So two versions are trained and reported side by side:

![PageValues](docs/images/08_pagevalues_zero.png)

<!-- RESULTS:START -->
## Results

Stratified 5-fold cross-validation on the training rows (80%), then **one** look at the
held-out test rows (20%). Mean PR-AUC across folds:

| Model | With `PageValues` | Without `PageValues` |
|---|---|---|
| LightGBM | **0.835** | 0.508 |
| Random Forest | 0.826 | **0.523** |
| Logistic Regression | 0.820 | 0.517 |
| Decision Tree | 0.799 | 0.476 |

XGBoost, CatBoost could not be loaded on the machine that produced these numbers (a Windows Application Control policy blocked their libraries), so they are not in the table. The code skips a blocked model and carries on.

![Model comparison](docs/images/16_model_comparison.png)

- The leading models are statistically close: the best beats the runner-up by at most 0.009, while the fold-to-fold spread is about 0.017. The choice between them is about speed and explainability, not a big score gap.
- Allowing or forbidding `PageValues` changes the best score by about 0.31. Choosing between the top models changes it by about 0.009.
- Held-out test PR-AUC agrees with cross-validation (0.840 vs 0.826 with `PageValues`, 0.535 vs 0.523 without), so there is no sign of overfitting to the validation folds.
- Handling the class imbalance (nothing, class weights or SMOTE) changes profit by only about 1% in the experiment in notebook 03. Choosing the **threshold** matters far more.

### Threshold from business value, not 0.5

Profit = buyers reached x value per buyer - sessions flagged x cost per contact (assumptions in `src/config/config.yaml`: 25 and 2). The best threshold for the deployed model is about 0.12, which earns roughly 47% more than the default 0.5 on out-of-fold predictions.

![Profit curve](docs/images/18_profit_curve.png)

The deployed model is the **no-PageValues** RandomForest (`deployment.variant` and `deployment.model` in the config), the honest early-session model. The other variant is saved too, as the upper bound.

At the business threshold it finds 92% of the buyers in the test rows; 24% of the sessions it flags really buy.
<!-- RESULTS:END -->

<!-- XAI:START -->
## Explainability (SHAP and LIME)

The deployed Random Forest is explained with **SHAP** (exact for tree models, values add up to the model score) and cross-checked with **LIME**. Share of the total SHAP importance on 800 random held-out test rows:

| Feature | Share | Effect |
|---|---|---|
| ProductRelated | 17.1% | higher value raises the buy score |
| total_pages | 14.2% | higher value raises the buy score |
| ExitRates | 11.9% | higher value lowers the buy score |
| BounceRates | 9.2% | higher value lowers the buy score |
| bounce_exit_gap | 6.8% | higher value lowers the buy score |

![SHAP global importance](docs/images/22_shap_global.png)

One prediction at a time, SHAP shows what pushed that visitor's score up or down:

![One session explained](docs/images/26_shap_local_borderline.png)

On 30 random test sessions LIME's top 3 features matched SHAP's top 3 52% of the time, and LIME matched itself across two runs 78% of the time. SHAP is therefore the main explanation and LIME a sanity check. Details: `notebooks/04_xai.ipynb` and the [model card](docs/model_card.md).
<!-- XAI:END -->

## API (FastAPI)

The deployed model is served as a small web service. It is loaded once at startup, so a
prediction takes a few milliseconds.

```powershell
uvicorn src.api.main:app --reload
```

Open <http://127.0.0.1:8000/docs> for the interactive test page, or call it from PowerShell:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body (Get-Content docs\example_session.json -Raw)
```

| Endpoint | What it does |
|---|---|
| `GET /health` | Is the service up and the model loaded? |
| `GET /model-info` | Deployed model, threshold, held-out metrics, expected input columns |
| `POST /predict` | Purchase probability, yes/no at the business threshold, top SHAP reasons for one session (`?explain=false`, `?top_k=3`) |
| `POST /predict/batch` | Up to 500 sessions at once (reasons are off by default) |

Every request is validated first: a rate above 1, an unknown month or a missing field is
refused with a clear `422` message and never reaches the model. Only categories the model saw
in training are accepted. `PageValues` is optional because the deployed model does not use it.

## Dashboard (Streamlit)

```powershell
streamlit run dashboard/app.py
```

Six tabs: **Overview** (KPIs and the PageValues warning), **Live scoring** (pick a preset or type a
session, get the probability, the yes/no decision and the top reasons), **Funnel and cohorts**,
**Model comparison**, **Explainability** (SHAP importance, LIME agreement, model card) and
**Metrics** (confusion matrix and the profit curve). The dashboard never trains anything: it only
reads the files in `models/`, and the loaded model is cached so pages stay fast.

## Docker, MLflow and CI

```powershell
docker compose up --build        # API on :8000 and dashboard on :8501, one small image
```

- **Docker:** one image (`Dockerfile`, runs as a non-root user) serves both apps. It installs only
  `requirements-serve.txt` (no training libraries) and never trains: it reads the saved files in `models/`.
- **MLflow:** `python -m src.tracking.mlflow_log` writes the saved results (parameters, metrics, files)
  of each variant to a local MLflow store without retraining. Browse them with
  `mlflow ui --backend-store-uri sqlite:///mlflow.db`.
- **CI (GitHub Actions):** every push runs ruff, the tests, retrains all six models from the raw CSV
  on Linux (where nothing blocks the libraries), then builds the Docker image and checks that
  the API answers `/health`.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Run

```powershell
python -m pytest -q                     # tests
python -m ruff check .                  # lint
python -m src.models.train              # compare the models, save the winners (about 1 minute)
python -m src.explain.run               # SHAP + LIME summary and docs/model_card.md
python -m src.models.readme_results     # refresh the Results and Explainability sections from models/
uvicorn src.api.main:app --reload       # start the API on http://127.0.0.1:8000/docs
streamlit run dashboard/app.py          # start the dashboard on http://localhost:8501
```

Notebooks (open in VS Code and choose the `.venv` kernel):

| Notebook | Content |
|---|---|
| `notebooks/01_eda.ipynb` | Exploratory analysis, 10 charts with takeaways |
| `notebooks/02_features.ipynb` | Feature engineering and two importance methods |
| `notebooks/03_modeling.ipynb` | Model comparison, threshold, imbalance experiment |
| `notebooks/04_xai.ipynb` | SHAP (global and per session), LIME, SHAP vs LIME agreement |

## Project layout

```
dataset/                 data + data dictionary
src/config/              config.yaml (every setting) + typed loader
src/data/                loading and validation
src/features/            FeatureEngineer (8 behaviour features)
src/preprocessing/       ColumnTransformer inside a Pipeline
src/models/              model zoo, training, threshold logic, imbalance experiment
src/explain/             SHAP and LIME explainers, model card builder
src/api/                 FastAPI service (schemas, scoring logic, web layer)
dashboard/               Streamlit dashboard (data.py = numbers, charts.py = plots, app.py = pages)
src/utils/               logging and metrics
tests/                   pytest suite
notebooks/               EDA, features, modelling, explainability
models/                  saved pipelines, reports, comparison table
docs/                    PRD, chart images, model card
```

## Design decisions

- **No leakage:** every transformation (feature engineering, encoding, scaling, SMOTE) lives
  inside a scikit-learn pipeline and is fitted on training folds only.
- **ID columns are categories:** `OperatingSystems`, `Browser`, `Region` and `TrafficType` are
  one-hot encoded, never scaled.
- **Reproducible:** fixed seed, pinned dependencies, settings in one YAML file.
- **Honest evaluation:** the test rows are used once, after all choices were made.

## Roadmap

- [x] Data loading and validation, configuration, tests
- [x] EDA with takeaways
- [x] Feature engineering and importance analysis
- [x] Six models, stratified CV, business threshold, imbalance experiment
- [x] SHAP and LIME explanations, model card
- [x] FastAPI service (`/predict`, `/predict/batch`, `/health`, `/model-info`)
- [x] Streamlit dashboard (overview, live scoring, funnel and cohorts, model comparison, explainability, metrics)
- [x] Docker, MLflow, GitHub Actions (CI green)
