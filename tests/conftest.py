"""Shared test fixtures."""

from __future__ import annotations

import pytest

from src.config.settings import get_settings
from src.data.loader import load_sessions
from src.models.model_zoo import get_model, positive_class_weight
from src.models.train import make_pipeline

VARIANT = "no_pagevalues"


@pytest.fixture(scope="session")
def api_scorer():
    """A small fitted Random Forest pipeline wrapped as the API's `Scorer` (threshold 0.2)."""
    from src.api.service import Scorer

    s = get_settings()
    cfg = s.for_variant(VARIANT)
    df = load_sessions().sample(1500, random_state=3).reset_index(drop=True).iloc[:1000]
    try:
        model = get_model("RandomForest", 0, positive_class_weight(df[s.target].to_numpy()))
    except ImportError:
        pytest.skip("Random Forest cannot be built on this machine")
    pipeline = make_pipeline(cfg, model).fit(df[cfg.feature_columns], df[s.target])
    return Scorer.from_pipeline(pipeline, s, VARIANT, threshold=0.2, report={})
