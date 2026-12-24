"""Step 3: the thin end-to-end slice (PRD section 8, Week 1).

raw CSV -> preprocessing + simple model -> saved artifact -> metrics.
The model is deliberately simple; Step 4 replaces it with the six real models.

Run from the project root:
    python -m src.models.train_baseline
"""

from __future__ import annotations

import json

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config.settings import get_settings
from src.data.loader import load_sessions
from src.preprocessing.pipeline import build_preprocessor
from src.utils.logging_utils import get_logger
from src.utils.metrics import compute_metrics

logger = get_logger(__name__)

ARTIFACT_NAME = "baseline_pipeline.joblib"
METRICS_NAME = "baseline_metrics.json"


def build_baseline_pipeline() -> Pipeline:
    """Preprocessing + class-weighted Logistic Regression in ONE pipeline."""
    settings = get_settings()
    return Pipeline(
        [
            ("preprocess", build_preprocessor(settings)),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=settings.random_seed,
                ),
            ),
        ]
    )


def main() -> dict:
    """Train the baseline, evaluate on a held-out test set and save everything."""
    settings = get_settings()
    df = load_sessions()

    X = df[settings.feature_columns]
    y = df[settings.target]

    # stratify=y keeps the ~16% buyer share equal in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=settings.test_size,
        stratify=y,
        random_state=settings.random_seed,
    )
    logger.info("Train rows: %d | Test rows: %d", len(X_train), len(X_test))

    pipe = build_baseline_pipeline()
    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test.to_numpy(), proba, settings.threshold)
    logger.info(
        "PR-AUC=%.3f | Recall=%.3f | Precision=%.3f | ROC-AUC=%.3f | Accuracy=%.3f",
        metrics["pr_auc"],
        metrics["recall"],
        metrics["precision"],
        metrics["roc_auc"],
        metrics["accuracy"],
    )
    logger.info(
        "Buyer share in test set: %.3f (a 'never buys' model gets no buyers)", y_test.mean()
    )
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, settings.models_dir / ARTIFACT_NAME)
    with (settings.models_dir / METRICS_NAME).open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Saved model to %s", settings.models_dir / ARTIFACT_NAME)
    return metrics


if __name__ == "__main__":
    main()
