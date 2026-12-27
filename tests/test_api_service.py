"""Tests for the API's scoring logic and request schemas (no web server needed)."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from src.api.schemas import EXAMPLE_SESSION, BatchIn, SessionIn
from src.api.service import MissingFieldError, Scorer
from src.config.settings import get_settings
from src.data.loader import load_sessions


def _session(**changes) -> dict:
    return SessionIn(**{**EXAMPLE_SESSION, **changes}).model_dump()


# ---- schemas -----------------------------------------------------------------------------
def test_example_session_is_valid() -> None:
    assert SessionIn(**EXAMPLE_SESSION).Month == "Nov"


def test_every_real_session_in_the_dataset_passes_validation() -> None:
    """The input rules must not be stricter than the real data."""
    df = load_sessions().drop(columns=[get_settings().target])
    for row in df.to_dict("records"):
        SessionIn(**row)


@pytest.mark.parametrize(
    "bad",
    [
        {"ExitRates": 1.5},  # a rate cannot be above 1
        {"BounceRates": -0.1},
        {"ProductRelated": -3},
        {"Month": "Smarch"},  # not a month the model knows
        {"VisitorType": "Robot"},
        {"Region": 0},
        {"Weekend": "maybe"},
        {"SomethingElse": 1},  # extra fields are refused, so typos do not pass silently
    ],
)
def test_bad_sessions_are_rejected(bad) -> None:
    with pytest.raises(ValidationError):
        SessionIn(**{**EXAMPLE_SESSION, **bad})


def test_missing_field_is_rejected() -> None:
    incomplete = {k: v for k, v in EXAMPLE_SESSION.items() if k != "Month"}
    with pytest.raises(ValidationError):
        SessionIn(**incomplete)


def test_batch_limits() -> None:
    with pytest.raises(ValidationError):
        BatchIn(sessions=[])
    with pytest.raises(ValidationError):
        BatchIn(sessions=[EXAMPLE_SESSION] * 501)
    assert len(BatchIn(sessions=[EXAMPLE_SESSION] * 3).sessions) == 3


# ---- scoring -----------------------------------------------------------------------------
def test_score_returns_probability_decision_and_reasons(api_scorer: Scorer) -> None:
    result = api_scorer.score([_session()], top_k=5)[0]
    assert 0.0 <= result["purchase_probability"] <= 1.0
    assert result["threshold"] == 0.2
    assert result["flagged"] == (result["purchase_probability"] >= 0.2)
    assert isinstance(result["decision"], str) and result["decision"]
    assert len(result["reasons"]) == 5


def test_probability_matches_the_pipeline(api_scorer: Scorer) -> None:
    sessions = [_session(), _session(ProductRelated=2, ExitRates=0.15, Month="Feb")]
    scored = api_scorer.score(sessions, explain=False)
    expected = api_scorer.predict_proba(api_scorer.to_frame(sessions))
    assert np.allclose([r["purchase_probability"] for r in scored], expected, atol=1e-4)


def test_explain_false_skips_the_reasons(api_scorer: Scorer) -> None:
    assert api_scorer.score([_session()], explain=False)[0]["reasons"] is None


def test_batch_scores_equal_single_scores_in_the_same_order(api_scorer: Scorer) -> None:
    sessions = [_session(), _session(ProductRelated=3), _session(Month="Dec", Weekend=True)]
    together = api_scorer.score(sessions, explain=False)
    alone = [api_scorer.score([s], explain=False)[0] for s in sessions]
    assert [r["purchase_probability"] for r in together] == pytest.approx(
        [r["purchase_probability"] for r in alone], abs=1e-6
    )


def test_reasons_use_original_feature_names_and_real_values(api_scorer: Scorer) -> None:
    reasons = api_scorer.score([_session()], top_k=20)[0]["reasons"]
    names = [r["feature"] for r in reasons]
    assert not any(n.startswith("Month_") for n in names)
    assert len(names) == len(set(names))
    by_name = {r["feature"]: r for r in reasons}
    # engineered feature: 2 admin + 0 info + 25 product pages
    if "total_pages" in by_name:  # engineered feature: 2 admin + 0 info + 25 product pages
        assert by_name["total_pages"]["value"] == 27
    for r in reasons:
        assert r["effect"] == ("raises" if r["shap_value"] > 0 else "lowers")
        assert r["feature"] in r["text"]


def test_reasons_are_sorted_by_size_of_effect(api_scorer: Scorer) -> None:
    reasons = api_scorer.score([_session()], top_k=8)[0]["reasons"]
    sizes = [abs(r["shap_value"]) for r in reasons]
    assert sizes == sorted(sizes, reverse=True)


def test_page_values_is_ignored_by_the_deployed_model(api_scorer: Scorer) -> None:
    without = api_scorer.score([_session()], explain=False)[0]["purchase_probability"]
    with_pv = api_scorer.score([_session(PageValues=80.0)], explain=False)[0]
    assert with_pv["purchase_probability"] == without


def test_missing_column_gives_a_clear_error(api_scorer: Scorer) -> None:
    record = _session()
    del record["Month"]
    with pytest.raises(MissingFieldError, match="Month"):
        api_scorer.score([record])


@pytest.mark.parametrize("bad_k", [0, -1, 21])
def test_top_k_must_be_in_range(api_scorer: Scorer, bad_k: int) -> None:
    with pytest.raises(ValueError, match="top_k"):
        api_scorer.score([_session()], top_k=bad_k)


def test_info_describes_the_model(api_scorer: Scorer) -> None:
    info = api_scorer.info()
    assert info["model"] == "Random Forest"
    assert info["variant"] == "no_pagevalues"
    assert info["uses_page_values"] is False
    assert "PageValues" not in info["input_columns"]
    assert info["threshold"] == 0.2


def test_the_real_saved_model_loads_and_scores() -> None:
    """Uses the files in models/ (created by `python -m src.models.train`)."""
    s = get_settings()
    if not s.deployed_model_path.exists():
        pytest.skip("models/ is empty: run `python -m src.models.train` first")
    try:
        scorer = Scorer.load(s)
    except ImportError:
        pytest.skip("the deployed model's library cannot be loaded on this machine")
    result = scorer.score([_session()])[0]
    assert 0.0 <= result["purchase_probability"] <= 1.0
    assert result["threshold"] == scorer.info()["threshold"] > 0
