# Model card: RandomForest (no pagevalues)

*Built automatically from `models/` by `python -m src.explain.run`. Do not edit by hand.*

## Model details
- **What it is:** a classifier (RandomForest) inside one scikit-learn pipeline (feature
  engineering, encoding, model). It estimates how likely a website session is to end in a purchase.
- **Version:** trained 2026-12-27T05:14:36+00:00 with random seed 42;
  scikit-learn 1.9.1, xgboost 3.5.0,
  lightgbm 4.7.0.
- **Variant:** `no_pagevalues`. It does **not** use `PageValues`, so it can score a visit while it is still happening.
- **Served by:** the API and dashboard (`deployment.variant` and `deployment.model` in `config.yaml`).

## Intended use
- **For:** ranking live sessions by purchase likelihood so a shop can decide where a
  discount, a chat prompt or a reminder is worth its cost.
- **Not for:** decisions about a person that matter to them (credit, pricing that discriminates,
  access to a service), other shops or markets, or users that are not website sessions.


## Data
- 12,000 sessions from one public e-commerce dataset (9,600 for
  training and cross-validation, 2,400 held out for one final test).
- About 15.7% of sessions end in a purchase, so a model that never predicts a
  purchase is already "84.3% accurate". This is why accuracy is not used to judge it.
- Columns are browsing behaviour and technical or regional IDs. No names, emails or other
  direct personal identifiers are used.

## Performance
| Measure | Value |
|---|---|
| Cross-validated PR-AUC (5 folds, mean +/- spread) | 0.523 +/- 0.026 |
| Cross-validated ROC-AUC | 0.822 |
| Held-out test PR-AUC | 0.535 |
| Recall at the chosen threshold | 0.920 |
| Precision at the chosen threshold | 0.240 |
| Accuracy at the chosen threshold | 0.530 |
| Recall / precision at the default 0.5 | 0.565 / 0.559 |

At the chosen threshold the model finds 347 of the 377 real buyers in the test rows and
flags 1,444 sessions in total, so about 24.0% of flagged sessions really buy.

## Decision threshold
**0.12**, chosen from business value on out-of-fold training predictions
(a flagged real buyer is worth 25, every contact costs 2; both are
assumptions in `config.yaml`). On the test rows it earns about 2411 per 1,000 sessions.

## Explainability
SHAP (exact for tree models) shows what pushed each prediction up or down; LIME gives a second,
independent local view. Share of total SHAP importance on 800 random test rows:

| Feature | Share | Effect |
|---|---|---|
| ProductRelated | 17.1% | higher value raises the buy score |
| total_pages | 14.2% | higher value raises the buy score |
| ExitRates | 11.9% | higher value lowers the buy score |
| BounceRates | 9.2% | higher value lowers the buy score |
| bounce_exit_gap | 6.8% | higher value lowers the buy score |
| ProductRelated_Duration | 6.6% | higher value raises the buy score |
| total_duration | 6.1% | higher value raises the buy score |
| product_page_share | 3.7% | higher value raises the buy score |

SHAP values add up to the model score (largest error 8.1e-13). On
30 random test sessions LIME's top 3 features matched SHAP's top 3 about
52.2% of the time, and LIME agreed with itself across two runs
77.8% of the time. Use SHAP as the main explanation and LIME as a sanity check.

## Limitations and risks
- **Most flagged sessions are not buyers** (precision about 24.0%). The model is
  deliberately generous because missing a buyer costs more than a wasted contact. Use it to prioritise, not to decide.
- **Scores are not calibrated probabilities.** Treat them as a ranking.
- **Explanations describe the model, not the world.** A feature that pushes the score up is associated with
  buying; it does not prove it causes buying.
- **One dataset, one period.** Behaviour changes with seasons and campaigns; re-check performance on new data
  and retrain when it drifts.
- **Region, browser, operating system and traffic source** are used as categories. Review them regularly to be
  sure they do not stand in for groups of people in an unfair way.

## How to reproduce
```
python -m src.models.train
python -m src.explain.run
```
