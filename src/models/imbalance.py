"""Three ways to handle the 84% / 16% class imbalance (PRD 4.4), for an honest comparison.

  none          do nothing: the model sees the raw 84% / 16% split
  class_weight  tell the model that a missed buyer costs more (the project default)
  smote         create synthetic buyers in the TRAINING part of every fold

SMOTE lives inside the pipeline, so it only ever touches the training folds. Applying it
before cross-validation would leak synthetic copies of validation rows into training.
"""

from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline

from src.config.settings import Settings
from src.models.model_zoo import get_model, positive_class_weight
from src.preprocessing.pipeline import build_feature_preprocessor

STRATEGIES = ("none", "class_weight", "smote")


def build_strategy_pipeline(
    strategy: str, cfg: Settings, model_name: str, y_train
) -> BaseEstimator:
    """Pipeline = feature engineering + encoding (+ SMOTE) + model, for one strategy."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}. Choose one of {STRATEGIES}.")
    weight = positive_class_weight(y_train)
    model = get_model(
        model_name, cfg.random_seed, scale_pos_weight=weight, balanced=strategy == "class_weight"
    )
    pre = build_feature_preprocessor(cfg)
    # imbalanced-learn does not accept a Pipeline as an intermediate step, so we unpack it.
    steps: list[tuple[str, object]] = (
        list(pre.steps) if isinstance(pre, Pipeline) else [("pre", pre)]
    )
    if strategy == "smote":
        steps.append(("smote", SMOTE(random_state=cfg.random_seed)))
    steps.append(("model", model))
    return ImbPipeline(steps)
