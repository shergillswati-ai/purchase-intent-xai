# E-Commerce Purchase Intent Prediction using Explainable AI

Predicts whether an online shopping session ends in a purchase, and (in the next steps)
explains each prediction with SHAP and LIME and serves it through a FastAPI service and a
Streamlit dashboard.

> **Status:** data, EDA, feature engineering and the six-model comparison are done.
> Explainability, API, dashboard, Docker and CI are next (see the roadmap at the bottom).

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

## Results

Stratified 5-fold cross-validation on the training rows (80%), then **one** look at the held-out
test rows (20%). Mean PR-AUC across folds:

| Model | With `PageValues` | Without `PageValues` |
|---|---|---|
| CatBoost | **0.847** | **0.525** |
| XGBoost | 0.846 | 0.519 |
| LightGBM | 0.835 | 0.508 |
| Random Forest | 0.826 | 0.523 |
| Logistic Regression | 0.820 | 0.517 |
| Decision Tree | 0.799 | 0.476 |

![Model comparison](docs/images/16_model_comparison.png)

- The top models are statistically close (fold-to-fold spread is about 0.01), so the choice
  between them is about speed and explainability, not a big score gap.
- Allowing or forbidding `PageValues` changes the score by about 0.32. Choosing between models
  changes it by about 0.01-0.03.
- Held-out test PR-AUC agrees with cross-validation (0.860 and 0.549 for XGBoost), so there is no sign of
  overfitting to the validation folds.
- Handling the class imbalance (nothing, class weights or SMOTE) changes profit by under 1.5%.
  Choosing the **threshold** matters far more.

### Threshold from business value, not 0.5

Profit = buyers reached x value per buyer - sessions flagged x cost per contact (assumptions in
`src/config/config.yaml`: 25 and 2). The best threshold for the deployed model is about 0.21,
which earns roughly 16% more than the default 0.5 on out-of-fold predictions.

![Profit curve](docs/images/18_profit_curve.png)

The deployed model is the **no-PageValues** XGBoost (`deployment.variant` and `deployment.model`
in the config), the honest early-session model. CatBoost scores 0.006 higher in cross-validation,
which is inside the fold noise, and XGBoost is faster and loads on every machine. The with-PageValues model is saved too, as the upper bound.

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
python -m src.models.train              # compare the six models, save the winners (about 1 minute)
```

Notebooks (open in VS Code and choose the `.venv` kernel):

| Notebook | Content |
|---|---|
| `notebooks/01_eda.ipynb` | Exploratory analysis, 10 charts with takeaways |
| `notebooks/02_features.ipynb` | Feature engineering and two importance methods |
| `notebooks/03_modeling.ipynb` | Model comparison, threshold, imbalance experiment |

## Project layout

```
dataset/                 data + data dictionary
src/config/              config.yaml (every setting) + typed loader
src/data/                loading and validation
src/features/            FeatureEngineer (8 behaviour features)
src/preprocessing/       ColumnTransformer inside a Pipeline
src/models/              model zoo, training, threshold logic, imbalance experiment
src/utils/               logging and metrics
tests/                   pytest suite
notebooks/               EDA, features, modelling
models/                  saved pipelines, reports, comparison table
docs/                    PRD, chart images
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
- [ ] SHAP and LIME explanations, model card
- [ ] FastAPI service (`/predict`, `/health`)
- [ ] Streamlit dashboard
- [ ] Docker, MLflow, GitHub Actions
