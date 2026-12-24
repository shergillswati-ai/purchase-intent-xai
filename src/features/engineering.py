"""Feature engineering (PRD 4.3): turn raw session columns into behaviour signals.

`FeatureEngineer` is a scikit-learn transformer, so it sits INSIDE the Pipeline.
That means training, cross-validation, the API and the dashboard all build the
engineered columns in exactly the same way (no train/serve skew).

New columns and the idea behind each one:
  total_pages          pages viewed in the whole session (all three page types)
  total_duration       seconds spent in the whole session
  product_page_share   share of pages that were product pages (shopping focus)
  avg_time_per_page    average seconds per page (reading vs. skimming)
  pages_per_minute     browsing speed (a fast clicker vs. a careful reader)
  bounce_exit_gap      ExitRates - BounceRates (leaving after real browsing)
  is_peak_season       1 for the festive months (default Nov, Dec; see EDA chart 3)
  is_returning         1 for a returning visitor (converts more, see EDA chart 2)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PAGE_COLUMNS = ["Administrative", "Informational", "ProductRelated"]
DURATION_COLUMNS = [
    "Administrative_Duration",
    "Informational_Duration",
    "ProductRelated_Duration",
]
REQUIRED_COLUMNS = [
    *PAGE_COLUMNS,
    *DURATION_COLUMNS,
    "BounceRates",
    "ExitRates",
    "Month",
    "VisitorType",
]
ENGINEERED_COLUMNS = [
    "total_pages",
    "total_duration",
    "product_page_share",
    "avg_time_per_page",
    "pages_per_minute",
    "bounce_exit_gap",
    "is_peak_season",
    "is_returning",
]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add behaviour features to the raw sessions DataFrame.

    It learns nothing from the data (stateless), so it can never leak information.

    Args:
        peak_months: month names counted as peak shopping season.
    """

    def __init__(self, peak_months: Sequence[str] = ("Nov", "Dec")) -> None:
        self.peak_months = peak_months

    def fit(self, X: pd.DataFrame, y: object = None) -> FeatureEngineer:
        self._check_columns(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of `X` with the engineered columns appended."""
        self._check_columns(X)
        out = X.copy()

        pages = X[PAGE_COLUMNS].sum(axis=1)
        seconds = X[DURATION_COLUMNS].sum(axis=1)
        has_pages = pages > 0
        has_time = seconds > 0

        out["total_pages"] = pages
        out["total_duration"] = seconds
        # Divisions are guarded: a session with no pages / no time gets 0, never NaN or inf.
        out["product_page_share"] = (X["ProductRelated"] / pages.where(has_pages)).fillna(0.0)
        out["avg_time_per_page"] = (seconds / pages.where(has_pages)).fillna(0.0)
        out["pages_per_minute"] = (pages / (seconds / 60.0).where(has_time)).fillna(0.0)
        out["bounce_exit_gap"] = X["ExitRates"] - X["BounceRates"]
        out["is_peak_season"] = X["Month"].isin(list(self.peak_months))
        out["is_returning"] = X["VisitorType"] == "Returning_Visitor"
        return out

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        names = list(input_features) if input_features is not None else list(self.feature_names_in_)
        return np.asarray(names + ENGINEERED_COLUMNS, dtype=object)

    @staticmethod
    def _check_columns(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureEngineer needs a pandas DataFrame with named columns.")
        missing = [c for c in REQUIRED_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f"FeatureEngineer is missing input columns: {missing}")
