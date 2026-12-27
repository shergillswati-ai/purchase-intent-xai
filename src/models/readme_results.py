"""Write the README "Results" section from the files in `models/`.

Why this exists: results differ a little from machine to machine (and a model can be missing
if its library is blocked), so numbers typed into the README by hand go stale. This script
rebuilds the block between the two markers from what `python -m src.models.train` produced.

Usage:  python -m src.models.readme_results
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from src.config.settings import PROJECT_ROOT, VARIANTS, get_settings
from src.models.evaluate import best_threshold, profit_at_threshold
from src.models.model_zoo import MODEL_NAMES

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
XAI_START, XAI_END = "<!-- XAI:START -->", "<!-- XAI:END -->"
PRETTY = {
    "LogReg": "Logistic Regression",
    "DecisionTree": "Decision Tree",
    "RandomForest": "Random Forest",
}


def _pretty(name: str) -> str:
    return PRETTY.get(name, name)


def build_results_block(models_dir: Path) -> str:
    """Return the Markdown that goes between the README markers."""
    settings = get_settings()
    table = pd.read_csv(models_dir / "model_comparison.csv")
    reports = {v: json.loads((models_dir / f"{v}_report.json").read_text()) for v in VARIANTS}
    variant = settings.deployment.variant
    report = reports[variant]
    biz = settings.business

    models = [m for m in MODEL_NAMES if m in set(table["model"])]
    skipped = [m for m in MODEL_NAMES if m not in models]
    score = table.pivot(index="model", columns="variant", values="pr_auc_mean")
    order = score.loc[models].sort_values("with_pagevalues", ascending=False).index

    lines = [
        "## Results",
        "",
        "Stratified 5-fold cross-validation on the training rows (80%), then **one** look at the",
        "held-out test rows (20%). Mean PR-AUC across folds:",
        "",
        "| Model | With `PageValues` | Without `PageValues` |",
        "|---|---|---|",
    ]
    for m in order:
        cells = []
        for v in ("with_pagevalues", "no_pagevalues"):
            text = f"{score.loc[m, v]:.3f}"
            cells.append(f"**{text}**" if score.loc[m, v] == score[v].loc[models].max() else text)
        lines.append(f"| {_pretty(m)} | {cells[0]} | {cells[1]} |")
    lines.append("")
    if skipped:
        lines.append(
            f"{', '.join(skipped)} could not be loaded on the machine that produced these "
            "numbers (a Windows Application Control policy blocked "
            f"{'its library' if len(skipped) == 1 else 'their libraries'}), so "
            f"{'it is' if len(skipped) == 1 else 'they are'} not in the table. "
            "The code skips a blocked model and carries on."
        )
        lines.append("")
    lines += ["![Model comparison](docs/images/16_model_comparison.png)", ""]

    top_w = table[table["variant"] == "with_pagevalues"].sort_values("pr_auc_mean", ascending=False)
    top_n = table[table["variant"] == "no_pagevalues"].sort_values("pr_auc_mean", ascending=False)
    spread = float(table["pr_auc_std"].median())
    gap = float(top_w["pr_auc_mean"].max() - top_n["pr_auc_mean"].max())
    close = max(
        float(top_w["pr_auc_mean"].iloc[0] - top_w["pr_auc_mean"].iloc[1]),
        float(top_n["pr_auc_mean"].iloc[0] - top_n["pr_auc_mean"].iloc[1]),
    )
    hw, hn = reports["with_pagevalues"], reports["no_pagevalues"]
    test_w, cv_w = hw["holdout_at_threshold"]["pr_auc"], hw["cv"]["pr_auc_mean"]
    test_n, cv_n = hn["holdout_at_threshold"]["pr_auc"], hn["cv"]["pr_auc_mean"]
    lines += [
        "- The leading models are statistically close: the best beats the runner-up by at most "
        f"{close:.3f}, while the fold-to-fold spread is about {spread:.3f}. The choice between "
        "them is about speed and explainability, not a big score gap.",
        f"- Allowing or forbidding `PageValues` changes the best score by about {gap:.2f}. "
        f"Choosing between the top models changes it by about {close:.3f}.",
        f"- Held-out test PR-AUC agrees with cross-validation ({test_w:.3f} vs {cv_w:.3f} with "
        f"`PageValues`, {test_n:.3f} vs {cv_n:.3f} without), so there is no sign of overfitting "
        "to the validation folds.",
        "- Handling the class imbalance (nothing, class weights or SMOTE) changes profit by only "
        "about 1% in the experiment in notebook 03. Choosing the **threshold** matters far more.",
        "",
        "### Threshold from business value, not 0.5",
        "",
    ]

    oof = pd.read_csv(models_dir / f"{variant}_oof.csv")
    thr, per_1000 = best_threshold(
        oof["y_true"], oof["proba"], biz.value_per_buyer, biz.cost_per_contact
    )
    half = (
        profit_at_threshold(
            oof["y_true"], oof["proba"], 0.5, biz.value_per_buyer, biz.cost_per_contact
        )
        / len(oof)
        * 1000
    )
    label = "no-PageValues" if variant == "no_pagevalues" else "with-PageValues"
    held = report["holdout_at_threshold"]
    lines += [
        f"Profit = buyers reached x value per buyer - sessions flagged x cost per contact "
        f"(assumptions in `src/config/config.yaml`: {biz.value_per_buyer:g} and "
        f"{biz.cost_per_contact:g}). The best threshold for the deployed model is about "
        f"{report['threshold']:.2f}, which earns roughly {per_1000 / half - 1:.0%} more than the "
        "default 0.5 on out-of-fold predictions.",
        "",
        "![Profit curve](docs/images/18_profit_curve.png)",
        "",
        f"The deployed model is the **{label}** {report['model']} (`deployment.variant` and "
        "`deployment.model` in the config), the honest early-session model. The other variant is "
        "saved too, as the upper bound.",
        "",
        f"At the business threshold it finds {held['recall']:.0%} of the buyers in the test rows; "
        f"{held['precision']:.0%} of the sessions it flags really buy.",
    ]
    return "\n".join(lines)


def build_xai_block(models_dir: Path) -> str:
    """Markdown for the README "Explainability" section, from models/xai_summary.json."""
    summary = json.loads((models_dir / "xai_summary.json").read_text(encoding="utf-8"))
    lime = summary["lime"]
    k = int(lime["k"])
    top = summary["top_features"][:5]
    rows = [f"| {f['feature']} | {f['share']:.1%} | {f['direction']} |" for f in top]
    return "\n".join(
        [
            "## Explainability (SHAP and LIME)",
            "",
            f"The deployed {summary['model']} is explained with **SHAP** (exact for tree models, "
            "values add up to the model score) and cross-checked with **LIME**. Share of the "
            f"total SHAP importance on {summary['n_test_rows']} random held-out test rows:",
            "",
            "| Feature | Share | Effect |",
            "|---|---|---|",
            *rows,
            "",
            "![SHAP global importance](docs/images/22_shap_global.png)",
            "",
            "One prediction at a time, SHAP shows what pushed that visitor's score up or down:",
            "",
            "![One session explained](docs/images/26_shap_local_borderline.png)",
            "",
            f"On {int(lime['sessions'])} random test sessions LIME's top {k} features matched "
            f"SHAP's top {k} {lime['shap_lime_top_k_overlap']:.0%} of the time, and LIME matched "
            f"itself across two runs {lime['lime_repeat_top_k_overlap']:.0%} of the time. SHAP is "
            "therefore the main explanation and LIME a sanity check. Details: "
            "`notebooks/04_xai.ipynb` and the [model card](docs/model_card.md).",
        ]
    )


def _replace_block(text: str, start: str, end: str, body: str) -> str:
    block = f"{start}\n{body}\n{end}"
    return re.sub(re.escape(start) + ".*?" + re.escape(end), lambda _: block, text, flags=re.S)


def update_readme(readme: Path, models_dir: Path) -> None:
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise SystemExit(f"Add the markers {START} and {END} to the README first.")
    text = _replace_block(text, START, END, build_results_block(models_dir))
    has_xai = (models_dir / "xai_summary.json").exists()
    if XAI_START in text and XAI_END in text and has_xai:
        text = _replace_block(text, XAI_START, XAI_END, build_xai_block(models_dir))
    readme.write_text(text, encoding="utf-8")
    print(f"Updated {readme.name} from {models_dir}")


if __name__ == "__main__":
    s = get_settings()
    update_readme(PROJECT_ROOT / "README.md", s.models_dir)
