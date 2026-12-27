"""Step 5: train the six models, compare them with stratified cross-validation, pick a
winner per variant, choose its threshold from business value and save everything.

Run from the project root:
    python -m src.models.train

What it does (PRD sections 4.4 and 4.5):
  1. Split once: 80% training, 20% hold-out test. The test rows stay untouched until the end.
  2. For each variant (with PageValues / without PageValues) and each of the six models,
     run 5-fold stratified cross-validation on the training rows. Preprocessing sits inside
     the pipeline, so it is fitted on the training folds only (no leakage).
  3. Pick the model with the best mean PR-AUC. Choose its threshold from the out-of-fold
     predictions (business profit), never from the test rows.
  4. Refit on all training rows, score the hold-out test ONCE and save the pipeline,
     a JSON report, the comparison table and the out-of-fold predictions.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from src.config.settings import VARIANTS, Settings, get_settings
from src.data.loader import load_sessions
from src.models.evaluate import best_threshold, profit_at_threshold, profit_curve
from src.models.model_zoo import MODEL_NAMES, get_model, get_models, positive_class_weight
from src.preprocessing.pipeline import build_feature_preprocessor
from src.utils.logging_utils import get_logger
from src.utils.metrics import compute_metrics

logger = get_logger(__name__)

COMPARISON_FILE = "model_comparison.csv"


def library_versions() -> dict[str, str]:
    """Installed versions, read from package metadata (this never loads a native library)."""
    versions = {}
    for package in ["scikit-learn", "xgboost", "lightgbm", "catboost"]:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


@dataclass
class CVResult:
    """Everything cross-validation tells us about one pipeline."""

    oof_proba: np.ndarray  # out-of-fold probability for every training row
    pr_auc_folds: np.ndarray
    roc_auc_folds: np.ndarray
    seconds: float

    @property
    def pr_auc_mean(self) -> float:
        return float(self.pr_auc_folds.mean())

    @property
    def pr_auc_std(self) -> float:
        return float(self.pr_auc_folds.std())

    @property
    def roc_auc_mean(self) -> float:
        return float(self.roc_auc_folds.mean())


def cross_validate_model(
    pipeline: BaseEstimator, X: pd.DataFrame, y: pd.Series, n_splits: int, seed: int
) -> CVResult:
    """Stratified K-fold CV. A fresh copy of the pipeline is fitted inside every fold.

    Works for any scikit-learn style pipeline, including imbalanced-learn ones (SMOTE),
    which is why the imbalance experiment in notebook 03 reuses it.
    """
    y_arr = np.asarray(y)
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y_arr), dtype=float)
    pr_scores: list[float] = []
    roc_scores: list[float] = []
    started = time.perf_counter()
    for train_idx, valid_idx in folds.split(X, y_arr):
        model = clone(pipeline)
        model.fit(X.iloc[train_idx], y_arr[train_idx])
        proba = model.predict_proba(X.iloc[valid_idx])[:, 1]
        oof[valid_idx] = proba
        pr_scores.append(average_precision_score(y_arr[valid_idx], proba))
        roc_scores.append(roc_auc_score(y_arr[valid_idx], proba))
    return CVResult(oof, np.array(pr_scores), np.array(roc_scores), time.perf_counter() - started)


def make_pipeline(cfg: Settings, estimator: BaseEstimator) -> Pipeline:
    """Feature engineering + encoding + model as ONE pipeline (this is what gets saved)."""
    return Pipeline([("pre", build_feature_preprocessor(cfg)), ("model", estimator)])


def compare_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    settings: Settings,
    variants: tuple[str, ...] = VARIANTS,
    model_names: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[tuple[str, str], CVResult]]:
    """Cross-validate every model of every variant. Returns a table and the raw CV results."""
    weight = positive_class_weight(y_train.to_numpy())
    available = get_models(settings.random_seed, scale_pos_weight=weight)
    names = model_names or list(available)
    missing = [n for n in names if n not in available]
    if missing:
        raise ImportError(f"These models cannot be loaded on this machine: {missing}")
    biz = settings.business
    rows: list[dict] = []
    results: dict[tuple[str, str], CVResult] = {}

    for variant in variants:
        cfg = settings.for_variant(variant)
        X_variant = X_train[cfg.feature_columns]
        models = get_models(settings.random_seed, scale_pos_weight=weight)
        for name in names:
            cv = cross_validate_model(
                make_pipeline(cfg, models[name]),
                X_variant,
                y_train,
                settings.cv.n_splits,
                settings.random_seed,
            )
            results[(variant, name)] = cv
            curve = profit_curve(y_train, cv.oof_proba, biz.value_per_buyer, biz.cost_per_contact)
            best = curve.loc[curve["profit"].idxmax()]
            rows.append(
                {
                    "variant": variant,
                    "model": name,
                    "pr_auc_mean": cv.pr_auc_mean,
                    "pr_auc_std": cv.pr_auc_std,
                    "roc_auc_mean": cv.roc_auc_mean,
                    "threshold": best["threshold"],
                    "recall": best["recall"],
                    "precision": best["precision"],
                    "profit_per_1000": best["profit_per_1000"],
                    "seconds": cv.seconds,
                }
            )
            logger.info(
                "%-15s %-12s PR-AUC=%.3f +/- %.3f | ROC-AUC=%.3f | %.1fs",
                variant,
                name,
                cv.pr_auc_mean,
                cv.pr_auc_std,
                cv.roc_auc_mean,
                cv.seconds,
            )
    table = pd.DataFrame(rows).sort_values(["variant", "pr_auc_mean"], ascending=[True, False])
    return table.reset_index(drop=True), results


def fit_and_report(
    variant: str,
    model_name: str,
    cv: CVResult,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    settings: Settings,
) -> dict:
    """Refit the winner on all training rows, score the test rows once and save everything."""
    cfg = settings.for_variant(variant)
    biz = settings.business

    # Threshold is chosen on out-of-fold predictions of the TRAINING rows only.
    threshold, oof_profit = best_threshold(
        y_train, cv.oof_proba, biz.value_per_buyer, biz.cost_per_contact
    )

    estimator = get_model(
        model_name, settings.random_seed, positive_class_weight(y_train.to_numpy())
    )
    pipeline = make_pipeline(cfg, estimator)
    pipeline.fit(X_train[cfg.feature_columns], y_train)

    proba = pipeline.predict_proba(X_test[cfg.feature_columns])[:, 1]
    y_test_arr = y_test.to_numpy()
    at_threshold = compute_metrics(y_test_arr, proba, threshold)
    at_half = compute_metrics(y_test_arr, proba, 0.5)
    test_profit = profit_at_threshold(
        y_test_arr, proba, threshold, biz.value_per_buyer, biz.cost_per_contact
    )

    settings.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, settings.model_path(variant), compress=3)  # compressed: ~3x smaller
    pd.DataFrame({"y_true": np.asarray(y_train), "proba": cv.oof_proba}).to_csv(
        settings.models_dir / f"{variant}_oof.csv", index=False
    )

    report = {
        "variant": variant,
        "model": model_name,
        "uses_page_values": "PageValues" in cfg.feature_columns,
        "threshold": threshold,
        "business": {
            "value_per_buyer": biz.value_per_buyer,
            "cost_per_contact": biz.cost_per_contact,
        },
        "cv": {
            "n_splits": settings.cv.n_splits,
            "pr_auc_mean": cv.pr_auc_mean,
            "pr_auc_std": cv.pr_auc_std,
            "roc_auc_mean": cv.roc_auc_mean,
            "profit_per_1000_oof": oof_profit,
        },
        "holdout_at_threshold": at_threshold,
        "holdout_at_0.5": at_half,
        "holdout_profit_per_1000": test_profit / len(y_test_arr) * 1000,
        "n_train": len(y_train),
        "n_test": len(y_test),
        "random_seed": settings.random_seed,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "library_versions": library_versions(),
    }
    with (settings.models_dir / f"{variant}_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info(
        "%s | winner=%s | threshold=%.2f | holdout PR-AUC=%.3f recall=%.3f precision=%.3f",
        variant,
        model_name,
        threshold,
        at_threshold["pr_auc"],
        at_threshold["recall"],
        at_threshold["precision"],
    )
    return report


def choose_model(table: pd.DataFrame, variant: str, preferred: str = "auto") -> str:
    """The model to save for a variant: the best mean PR-AUC, or the one named in the config."""
    rows = table[table["variant"] == variant]
    if preferred == "auto":
        return str(rows.iloc[0]["model"])  # the table is sorted by PR-AUC, best first
    if preferred not in set(rows["model"]):
        raise ValueError(
            f"deployment.model is {preferred!r} but it was not trained. "
            f"Trained: {list(rows['model'])}"
        )
    return preferred


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Train and compare the six models.")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=None)
    args = parser.parse_args(argv)

    settings = get_settings()
    df = load_sessions()
    raw_columns = settings.for_variant("with_pagevalues").feature_columns
    X_train, X_test, y_train, y_test = train_test_split(
        df[raw_columns],
        df[settings.target],
        test_size=settings.test_size,
        stratify=df[settings.target],
        random_state=settings.random_seed,
    )
    logger.info(
        "Train rows: %d | Test rows: %d (test rows are used once, at the end)",
        len(X_train),
        len(X_test),
    )

    table, results = compare_models(X_train, y_train, settings, tuple(args.variants), args.models)
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(settings.models_dir / COMPARISON_FILE, index=False)

    for variant in args.variants:
        winner = choose_model(table, variant, settings.deployment.model)
        fit_and_report(
            variant, winner, results[(variant, winner)], X_train, y_train, X_test, y_test, settings
        )
    logger.info("Saved comparison table and models to %s", settings.models_dir)
    return table


if __name__ == "__main__":
    main()
