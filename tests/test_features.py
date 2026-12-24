"""Tests for feature engineering and the preprocessing that uses it."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from src.config.settings import get_settings
from src.data.loader import load_sessions
from src.features.engineering import ENGINEERED_COLUMNS, FeatureEngineer
from src.preprocessing.pipeline import build_feature_preprocessor


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return load_sessions()


def _session(**overrides) -> pd.DataFrame:
    """One hand-made session so every expected value can be checked by hand."""
    row = {
        "Administrative": 2,
        "Administrative_Duration": 60.0,
        "Informational": 1,
        "Informational_Duration": 30.0,
        "ProductRelated": 7,
        "ProductRelated_Duration": 210.0,
        "BounceRates": 0.01,
        "ExitRates": 0.04,
        "PageValues": 5.0,
        "SpecialDay": 0.0,
        "Month": "Nov",
        "OperatingSystems": 1,
        "Browser": 1,
        "Region": 1,
        "TrafficType": 1,
        "VisitorType": "Returning_Visitor",
        "Weekend": False,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_engineered_values_are_correct() -> None:
    out = FeatureEngineer().fit_transform(_session())
    assert out.loc[0, "total_pages"] == 10
    assert out.loc[0, "total_duration"] == 300.0
    assert out.loc[0, "product_page_share"] == pytest.approx(0.7)
    assert out.loc[0, "avg_time_per_page"] == pytest.approx(30.0)
    assert out.loc[0, "pages_per_minute"] == pytest.approx(2.0)
    assert out.loc[0, "bounce_exit_gap"] == pytest.approx(0.03)
    assert bool(out.loc[0, "is_peak_season"]) is True
    assert bool(out.loc[0, "is_returning"]) is True


def test_empty_session_gives_zero_not_nan_or_inf() -> None:
    empty = _session(
        Administrative=0,
        Informational=0,
        ProductRelated=0,
        Administrative_Duration=0.0,
        Informational_Duration=0.0,
        ProductRelated_Duration=0.0,
    )
    out = FeatureEngineer().fit_transform(empty)
    numeric = out[ENGINEERED_COLUMNS].astype(float).to_numpy()
    assert np.isfinite(numeric).all()
    assert out.loc[0, "pages_per_minute"] == 0.0


def test_no_nan_or_inf_on_real_data(df: pd.DataFrame) -> None:
    out = FeatureEngineer().fit_transform(df)
    assert np.isfinite(out[ENGINEERED_COLUMNS].astype(float).to_numpy()).all()
    assert len(out) == len(df)


def test_missing_column_raises_clear_error(df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="missing input columns"):
        FeatureEngineer().fit(df.drop(columns=["Month"]))


def test_input_dataframe_is_not_modified(df: pd.DataFrame) -> None:
    before = df.copy()
    FeatureEngineer().fit_transform(df)
    pd.testing.assert_frame_equal(df, before)


def test_full_preprocessor_keeps_engineered_features(df: pd.DataFrame) -> None:
    s = get_settings()
    pre = build_feature_preprocessor(s).fit(df[s.feature_columns])
    names = list(pre.get_feature_names_out())
    for col in ENGINEERED_COLUMNS:
        assert col in names
    assert any(n.startswith("Region_") for n in names)  # ID columns still one-hot
    out = pre.transform(df[s.feature_columns])
    assert out.shape == (len(df), len(names))
    assert np.isfinite(np.asarray(out)).all()


def test_pipeline_handles_unseen_category_and_works_in_cv(df: pd.DataFrame) -> None:
    s = get_settings()
    X, y = df[s.feature_columns], df[s.target]
    pipe = Pipeline(
        [
            ("pre", build_feature_preprocessor(s)),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ]
    )
    cv = StratifiedKFold(3, shuffle=True, random_state=s.random_seed)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="average_precision")
    assert scores.min() > 0.5

    pipe.fit(X, y)
    row = X.iloc[[0]].copy()
    row["Browser"] = 999
    row["Month"] = "Jan"  # a month never seen in training
    assert 0.0 <= pipe.predict_proba(row)[0, 1] <= 1.0
