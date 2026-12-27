"""Run the explainability step and write its results to disk (PRD 4.6).

    python -m src.explain.run

Writes:
  models/shap_importance.csv   global SHAP importance of every feature
  models/xai_summary.json      the numbers the README and the model card quote
  docs/model_card.md           the model card, built from the saved reports

SHAP and LIME are computed on a random sample of the 20% hold-out rows (never seen in
training), with a small random sample of the training rows as the background for LIME.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config.settings import PROJECT_ROOT, Settings, get_settings
from src.data.loader import load_sessions
from src.explain import shap_explainer as se
from src.explain.lime_explainer import agreement_with_shap, make_lime_explainer
from src.explain.model_card import build_model_card
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

SUMMARY_FILE = "xai_summary.json"
IMPORTANCE_FILE = "shap_importance.csv"
TOP_FEATURES = 10
SHAP_ROWS = 800  # explain a random sample of the test rows: plenty for stable averages, and fast


def split_like_training(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The exact train/test split that `src.models.train` used (same seed, stratified)."""
    df = load_sessions()
    return train_test_split(
        df,
        test_size=settings.test_size,
        stratify=df[settings.target],
        random_state=settings.random_seed,
    )


def feature_direction(raw: pd.Series, shap_column: pd.Series) -> str:
    """Does a higher feature value push the buy score up, down, or neither?"""
    if raw.nunique() < 2:
        return "no effect"
    if shap_column.nunique() < 2:
        return "no single direction"
    rho = raw.corr(shap_column, method="spearman")
    if not np.isfinite(rho) or abs(rho) < 0.1:
        return "no single direction"
    return "higher value raises the buy score" if rho > 0 else "higher value lowers the buy score"


def build_summary(
    settings: Settings | None = None, lime_sessions: int = 30, lime_samples: int = 5000
) -> tuple[dict, pd.DataFrame]:
    """Compute SHAP and LIME results for the deployed model."""
    s = settings or get_settings()
    bundle = se.load_bundle(s)
    train, test = split_like_training(s)
    test = test.sample(min(len(test), SHAP_ROWS), random_state=s.random_seed).reset_index(drop=True)
    X_test_t = se.transform(bundle, test)
    background = se.transform(bundle, train.sample(500, random_state=s.random_seed))

    explainer = se.make_explainer(bundle, background)
    values, base = se.shap_values(explainer, X_test_t)
    error = float(np.abs(base + values.sum(axis=1) - se.raw_score(bundle, X_test_t)).max())
    grouped = se.group_shap(values, bundle)
    importance = se.global_importance(values, bundle, grouped=True)

    engineer = bundle.preprocessor.named_steps.get("engineer")
    raw = engineer.transform(test[bundle.input_columns]) if engineer else test
    top = []
    for row in importance.head(TOP_FEATURES).itertuples():
        numeric = row.feature in raw.columns and pd.api.types.is_numeric_dtype(raw[row.feature])
        direction = (
            feature_direction(raw[row.feature].reset_index(drop=True), grouped[row.feature])
            if numeric
            else "categorical (see notebook 04)"
        )
        top.append(
            {
                "feature": row.feature,
                "mean_abs_shap": float(row.mean_abs_shap),
                "share": float(row.share),
                "direction": direction,
            }
        )

    logger.info("Running LIME on %d sessions (this takes about a minute) ...", lime_sessions)
    lime = make_lime_explainer(bundle, background, s.random_seed)
    rows = list(np.random.default_rng(s.random_seed).choice(len(test), lime_sessions, False))
    agreement = agreement_with_shap(lime, bundle, X_test_t, grouped, rows, 3, lime_samples)

    summary = {
        "variant": bundle.variant,
        "model": bundle.display_name,
        "n_test_rows": len(test),
        "base_value": base,
        "shap_additivity_max_error": error,
        "top_features": top,
        "top3_share": float(importance["share"].head(3).sum()),
        "lime": agreement,
    }
    return summary, importance


def main() -> dict:
    s = get_settings()
    summary, importance = build_summary(s)
    s.models_dir.mkdir(parents=True, exist_ok=True)
    importance.to_csv(s.models_dir / IMPORTANCE_FILE, index=False)
    (s.models_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    card = build_model_card(s.models_dir)
    target = Path(PROJECT_ROOT) / "docs" / "model_card.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(card, encoding="utf-8")
    logger.info(
        "Top features: %s | SHAP additivity error %.1e | LIME agrees with SHAP on %.0f%% of top-3",
        ", ".join(f["feature"] for f in summary["top_features"][:3]),
        summary["shap_additivity_max_error"],
        100 * summary["lime"]["shap_lime_top_k_overlap"],
    )
    logger.info("Wrote %s, %s and %s", IMPORTANCE_FILE, SUMMARY_FILE, target.name)
    return summary


if __name__ == "__main__":
    main()
