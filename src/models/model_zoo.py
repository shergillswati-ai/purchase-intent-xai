"""The six models required by the PRD (section 4.4), built from one place.

All of them handle the class imbalance (only ~15.7% buyers) in the way their library
supports. `balanced=False` switches that off, which the imbalance experiment in
notebook 03 uses to show how much the weighting really helps.

The boosting libraries are imported lazily. On some machines Windows security
(Application Control / Smart App Control) refuses to load a library's native file and the
import fails. Instead of crashing the whole project, that one model is skipped with a
warning and the others still work.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

MODEL_NAMES = ["LogReg", "DecisionTree", "RandomForest", "XGBoost", "LightGBM", "CatBoost"]


def positive_class_weight(y: np.ndarray) -> float:
    """negatives / positives, e.g. about 5.4 when 15.7% of the sessions are buyers."""
    y = np.asarray(y)
    positives = float((y == 1).sum())
    if positives == 0:
        raise ValueError("The target has no positive (buyer) sessions.")
    return float((y == 0).sum()) / positives


def _logreg(seed: int, weight: float, balanced: bool) -> BaseEstimator:
    return LogisticRegression(
        class_weight="balanced" if balanced else None, max_iter=2000, random_state=seed
    )


def _decision_tree(seed: int, weight: float, balanced: bool) -> BaseEstimator:
    return DecisionTreeClassifier(
        max_depth=6,
        min_samples_leaf=20,
        class_weight="balanced" if balanced else None,
        random_state=seed,
    )


def _random_forest(seed: int, weight: float, balanced: bool) -> BaseEstimator:
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=3,
        class_weight="balanced_subsample" if balanced else None,
        n_jobs=-1,
        random_state=seed,
    )


def _import(module: str, name: str):
    """Import `name` from `module`; ANY failure to load the library becomes an ImportError.

    Most libraries raise ImportError when Windows blocks one of their DLLs, but XGBoost raises
    its own `XGBoostError`. Turning both into ImportError lets the rest of the project treat a
    blocked library the same way: skip it with a warning instead of crashing.
    """
    try:
        return getattr(importlib.import_module(module), name)
    except ImportError:
        raise
    except Exception as exc:
        lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
        raise ImportError(f"{module} could not be loaded: {lines[-1] if lines else exc}") from exc


def _xgboost(seed: int, weight: float, balanced: bool) -> BaseEstimator:
    XGBClassifier = _import("xgboost", "XGBClassifier")  # noqa: N806

    return XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=weight if balanced else 1.0,
        eval_metric="aucpr",
        n_jobs=-1,
        random_state=seed,
    )


def _lightgbm(seed: int, weight: float, balanced: bool) -> BaseEstimator:
    LGBMClassifier = _import("lightgbm", "LGBMClassifier")  # noqa: N806

    return LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        class_weight="balanced" if balanced else None,
        n_jobs=-1,
        random_state=seed,
        verbose=-1,
    )


def _catboost(seed: int, weight: float, balanced: bool) -> BaseEstimator:
    CatBoostClassifier = _import("catboost", "CatBoostClassifier")  # noqa: N806

    return CatBoostClassifier(
        iterations=300,
        learning_rate=0.05,
        depth=6,
        auto_class_weights="Balanced" if balanced else None,
        random_seed=seed,
        thread_count=-1,
        verbose=0,
        allow_writing_files=False,
    )


_FACTORIES: dict[str, Callable[[int, float, bool], BaseEstimator]] = {
    "LogReg": _logreg,
    "DecisionTree": _decision_tree,
    "RandomForest": _random_forest,
    "XGBoost": _xgboost,
    "LightGBM": _lightgbm,
    "CatBoost": _catboost,
}


def get_models(
    seed: int = 42,
    scale_pos_weight: float = 1.0,
    balanced: bool = True,
    skip_unavailable: bool = True,
) -> dict[str, BaseEstimator]:
    """Return the unfitted classifiers that can run on this machine.

    Args:
        seed: random seed, so every run gives the same numbers.
        scale_pos_weight: used by XGBoost (get it from `positive_class_weight(y_train)`).
        balanced: when False no imbalance weighting is applied to any model.
        skip_unavailable: skip (with a warning) a model whose library cannot be imported.
            Set to False to get the ImportError instead.
    """
    models: dict[str, BaseEstimator] = {}
    for name in MODEL_NAMES:
        try:
            models[name] = _FACTORIES[name](seed, scale_pos_weight, balanced)
        except ImportError as exc:
            if not skip_unavailable:
                raise
            logger.warning(
                "Model %s is not available on this machine and is skipped: %s", name, exc
            )
    return models


def get_model(
    name: str, seed: int = 42, scale_pos_weight: float = 1.0, balanced: bool = True
) -> BaseEstimator:
    """Return one model, with a clear error if it is unknown or cannot be imported."""
    if name not in _FACTORIES:
        raise ValueError(f"Unknown model {name!r}. Choose one of {MODEL_NAMES}.")
    try:
        return _FACTORIES[name](seed, scale_pos_weight, balanced)
    except ImportError as exc:
        raise ImportError(
            f"{name} cannot be loaded on this machine ({exc}). "
            "Pick another model or run this step somewhere that allows the library."
        ) from exc
