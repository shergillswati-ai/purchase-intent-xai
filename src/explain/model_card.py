"""Build docs/model_card.md from the saved reports (nothing is typed in by hand).

A model card is the one-page "label on the box" of a model: what it is for, how well it
works, where it can fail. Every number below is read from `models/` so it cannot go stale.
"""

from __future__ import annotations

import json
from pathlib import Path

SUMMARY_FILE = "xai_summary.json"


def _pct(x: float) -> str:
    return f"{x:.1%}"


def build_model_card(models_dir: Path) -> str:
    """Return the model card as Markdown, built from the report and XAI summary files."""
    summary = json.loads((models_dir / SUMMARY_FILE).read_text(encoding="utf-8"))
    variant = summary["variant"]
    report = json.loads((models_dir / f"{variant}_report.json").read_text(encoding="utf-8"))
    cv, hold, half = report["cv"], report["holdout_at_threshold"], report["holdout_at_0.5"]
    cm = hold["confusion_matrix"]
    buyers = sum(cm[1])
    rows = sum(cm[0]) + buyers
    flagged = cm[0][1] + cm[1][1]
    biz = report["business"]
    versions = report["library_versions"]
    uses_pv = report["uses_page_values"]
    lime = summary["lime"]
    k = int(lime["k"])

    features = "\n".join(
        f"| {f['feature']} | {_pct(f['share'])} | {f['direction']} |"
        for f in summary["top_features"][:8]
    )
    return f"""# Model card: {report["model"]} ({variant.replace("_", " ")})

*Built automatically from `models/` by `python -m src.explain.run`. Do not edit by hand.*

## Model details
- **What it is:** a classifier ({report["model"]}) inside one scikit-learn pipeline (feature
  engineering, encoding, model). It estimates how likely a website session is to end in a purchase.
- **Version:** trained {report["trained_at_utc"]} with random seed {report["random_seed"]};
  scikit-learn {versions.get("scikit-learn")}, xgboost {versions.get("xgboost")},
  lightgbm {versions.get("lightgbm")}.
- **Variant:** `{variant}`. {"It uses the `PageValues` column, which is only known late in a visit." if uses_pv else "It does **not** use `PageValues`, so it can score a visit while it is still happening."}
- **Served by:** the API and dashboard (`deployment.variant` and `deployment.model` in `config.yaml`).

## Intended use
- **For:** ranking live sessions by purchase likelihood so a shop can decide where a
  discount, a chat prompt or a reminder is worth its cost.
- **Not for:** decisions about a person that matter to them (credit, pricing that discriminates,
  access to a service), other shops or markets, or users that are not website sessions.
{"- **Not for:** real-time scoring early in a visit, because this variant needs `PageValues`." if uses_pv else ""}

## Data
- {rows + report["n_train"]:,} sessions from one public e-commerce dataset ({report["n_train"]:,} for
  training and cross-validation, {rows:,} held out for one final test).
- About {_pct(buyers / rows)} of sessions end in a purchase, so a model that never predicts a
  purchase is already "{_pct(1 - buyers / rows)} accurate". This is why accuracy is not used to judge it.
- Columns are browsing behaviour and technical or regional IDs. No names, emails or other
  direct personal identifiers are used.

## Performance
| Measure | Value |
|---|---|
| Cross-validated PR-AUC (5 folds, mean +/- spread) | {cv["pr_auc_mean"]:.3f} +/- {cv["pr_auc_std"]:.3f} |
| Cross-validated ROC-AUC | {cv["roc_auc_mean"]:.3f} |
| Held-out test PR-AUC | {hold["pr_auc"]:.3f} |
| Recall at the chosen threshold | {hold["recall"]:.3f} |
| Precision at the chosen threshold | {hold["precision"]:.3f} |
| Accuracy at the chosen threshold | {hold["accuracy"]:.3f} |
| Recall / precision at the default 0.5 | {half["recall"]:.3f} / {half["precision"]:.3f} |

At the chosen threshold the model finds {cm[1][1]} of the {buyers} real buyers in the test rows and
flags {flagged:,} sessions in total, so about {_pct(cm[1][1] / flagged)} of flagged sessions really buy.

## Decision threshold
**{report["threshold"]:.2f}**, chosen from business value on out-of-fold training predictions
(a flagged real buyer is worth {biz["value_per_buyer"]:g}, every contact costs {biz["cost_per_contact"]:g}; both are
assumptions in `config.yaml`). On the test rows it earns about {report["holdout_profit_per_1000"]:.0f} per 1,000 sessions.

## Explainability
SHAP (exact for tree models) shows what pushed each prediction up or down; LIME gives a second,
independent local view. Share of total SHAP importance on {summary["n_test_rows"]} random test rows:

| Feature | Share | Effect |
|---|---|---|
{features}

SHAP values add up to the model score (largest error {summary["shap_additivity_max_error"]:.1e}). On
{int(lime["sessions"])} random test sessions LIME's top {k} features matched SHAP's top {k} about
{_pct(lime["shap_lime_top_k_overlap"])} of the time, and LIME agreed with itself across two runs
{_pct(lime["lime_repeat_top_k_overlap"])} of the time. Use SHAP as the main explanation and LIME as a sanity check.

## Limitations and risks
- **Most flagged sessions are not buyers** (precision about {_pct(hold["precision"])}). The model is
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
"""
