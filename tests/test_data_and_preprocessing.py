"""Tests for loading, validation, preprocessing and the baseline slice."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.config.settings import get_settings
from src.data.loader import DataValidationError, load_sessions
from src.models.train_baseline import build_baseline_pipeline
from src.preprocessing.pipeline import build_preprocessor


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return load_sessions()


def test_loader_reads_expected_shape(df: pd.DataFrame) -> None:
    assert df.shape == (12000, 18)
    assert 0.15 < df["Converted"].mean() < 0.17


def test_loader_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_sessions("does_not_exist.csv")


def test_loader_missing_column_raises(df: pd.DataFrame, tmp_path) -> None:
    bad = df.drop(columns=["PageValues"])
    path = tmp_path / "bad.csv"
    bad.to_csv(path, index=False)
    with pytest.raises(DataValidationError):
        load_sessions(path)


def test_id_columns_are_one_hot_not_scaled(df: pd.DataFrame) -> None:
    s = get_settings()
    pre = build_preprocessor(s).fit(df[s.feature_columns])
    names = list(pre.get_feature_names_out())
    # ID columns must appear as one-hot columns (e.g. Region_3), never as a single number
    assert "Region" not in names
    assert any(n.startswith("Region_") for n in names)
    assert any(n.startswith("Browser_") for n in names)


def test_unseen_category_is_ignored(df: pd.DataFrame) -> None:
    s = get_settings()
    pipe = build_baseline_pipeline().fit(df[s.feature_columns], df[s.target])
    row = df[s.feature_columns].iloc[[0]].copy()
    row["Browser"] = 999  # never seen in training
    proba = pipe.predict_proba(row)[0, 1]
    assert 0.0 <= proba <= 1.0


def test_split_is_reproducible_and_stratified(df: pd.DataFrame) -> None:
    s = get_settings()
    X, y = df[s.feature_columns], df[s.target]
    kwargs = dict(test_size=s.test_size, stratify=y, random_state=s.random_seed)
    a = train_test_split(X, y, **kwargs)
    b = train_test_split(X, y, **kwargs)
    assert a[1].index.equals(b[1].index)
    assert abs(a[3].mean() - y.mean()) < 0.005


def test_pipeline_outputs_valid_probabilities(df: pd.DataFrame) -> None:
    s = get_settings()
    pipe = build_baseline_pipeline().fit(df[s.feature_columns], df[s.target])
    proba = pipe.predict_proba(df[s.feature_columns])[:, 1]
    assert proba.shape == (len(df),)
    assert np.all((proba >= 0) & (proba <= 1))
