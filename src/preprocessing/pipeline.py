"""Reusable preprocessing (PRD 4.2).

One ColumnTransformer that handles every column type separately:
  * skewed numeric  -> log1p then StandardScaler
  * other numeric   -> StandardScaler
  * categorical     -> OneHotEncoder(handle_unknown="ignore")  (incl. int-coded IDs!)
  * boolean         -> cast to 0/1

It is placed INSIDE a sklearn Pipeline together with the model, so during
cross-validation it is fitted on training folds only (no data leakage), and the
API can later reuse the exact same fitted object (no train/serve skew).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config.settings import Settings, get_settings


def _to_float(x: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Cast booleans (True/False) to 0.0/1.0."""
    return np.asarray(x, dtype=float)


def _to_str(x: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Turn category IDs (1, 2, 3...) into text so they are treated as categories."""
    return np.asarray(x).astype(str)


def build_preprocessor(settings: Settings | None = None) -> ColumnTransformer:
    """Build the (unfitted) preprocessing ColumnTransformer."""
    s = settings or get_settings()
    cols = s.columns
    drop = set(s.drop_columns)

    def keep(names: list[str]) -> list[str]:
        return [c for c in names if c not in drop]

    skewed = Pipeline(
        [
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("to_str", FunctionTransformer(_to_str, feature_names_out="one-to-one")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    boolean = FunctionTransformer(_to_float, feature_names_out="one-to-one")

    return ColumnTransformer(
        transformers=[
            ("skewed_num", skewed, keep(cols.skewed_numeric)),
            ("other_num", StandardScaler(), keep(cols.other_numeric)),
            ("categorical", categorical, keep(cols.categorical)),
            ("boolean", boolean, keep(cols.boolean)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
