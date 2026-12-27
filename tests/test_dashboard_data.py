"""Tests for the dashboard's numbers and charts (no Streamlit needed)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from dashboard import charts, data
from src.api.schemas import SessionIn
from src.config.settings import get_settings
from src.data.loader import load_sessions

TARGET = get_settings().target


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return load_sessions()


def test_overview_stats_match_the_data(df) -> None:
    stats = data.overview_stats(df, TARGET)
    assert stats["sessions"] == len(df)
    assert stats["buyers"] == int(df[TARGET].sum())
    assert stats["conversion_rate"] == pytest.approx(df[TARGET].mean())
    assert stats["no_purchase_accuracy"] == pytest.approx(1 - df[TARGET].mean())


def test_pagevalues_fact_says_zero_pagevalues_never_buy(df) -> None:
    fact = data.pagevalues_fact(df, TARGET)
    assert fact["zero_buyers"] == 0
    assert fact["zero_sessions"] == int((df["PageValues"] == 0).sum())


def test_funnel_never_grows_and_ends_with_the_buyers(df) -> None:
    stages = data.funnel_stages(df, TARGET)
    assert list(stages["stage"]) == ["All sessions", "Looked at product pages", "Bought"]
    assert stages["sessions"].is_monotonic_decreasing
    hidden = data.buyers_without_product_pages(df, TARGET)
    assert stages["sessions"].iloc[-1] + hidden == int(df[TARGET].sum())


def test_depth_bands_cover_every_session_once(df) -> None:
    bands = data.depth_bands(df, TARGET)
    assert bands["sessions"].sum() == len(df)
    assert bands["buyers"].sum() == int(df[TARGET].sum())
    assert bands["conversion_rate"].between(0, 1).all()


@pytest.mark.parametrize("label", list(data.COHORTS))
def test_every_cohort_split_is_consistent(df, label) -> None:
    column = data.COHORTS[label]
    table = data.cohort_table(df, TARGET, column, min_sessions=1, top=1000)
    assert table["sessions"].sum() == len(df)
    assert table["conversion_rate"].between(0, 1).all()
    assert (table["buyers"] <= table["sessions"]).all()


def test_months_come_in_calendar_order_and_small_groups_are_hidden(df) -> None:
    months = data.cohort_table(df, TARGET, "Month", min_sessions=1)
    order = [m for m in data.MONTH_ORDER if m in set(months["Month"])]
    assert list(months["Month"]) == order
    big = data.cohort_table(df, TARGET, "TrafficType", min_sessions=500)
    assert (big["sessions"] >= 500).all()


def test_comparison_table_lists_models_and_the_skipped_ones(tmp_path) -> None:
    rows = []
    for variant, scores in {"with_pagevalues": [0.8, 0.84], "no_pagevalues": [0.5, 0.52]}.items():
        for model, score in zip(["LogReg", "RandomForest"], scores, strict=True):
            rows.append(
                {"variant": variant, "model": model, "pr_auc_mean": score, "pr_auc_std": 0.02}
            )
    pd.DataFrame(rows).to_csv(tmp_path / "model_comparison.csv", index=False)
    table, skipped = data.comparison_table(tmp_path)
    assert list(table["Model"]) == ["Random Forest", "Logistic Regression"]  # best first
    assert table["Without PageValues"].iloc[0] == pytest.approx(0.52)
    assert "XGBoost" in skipped and "CatBoost" in skipped and "Random Forest" not in skipped


def test_missing_files_give_empty_results_not_errors(tmp_path) -> None:
    table, skipped = data.comparison_table(tmp_path)
    assert table.empty and skipped == []
    assert data.available_variants(tmp_path) == []
    assert data.load_importance(tmp_path) is None
    assert data.read_json(tmp_path / "nothing.json") is None
    assert data.profit_table(
        tmp_path, "no_pagevalues", {"value_per_buyer": 25, "cost_per_contact": 2}
    ).empty


def test_profit_table_is_built_from_the_oof_predictions(tmp_path) -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    proba = np.clip(y * 0.4 + rng.random(500) * 0.6, 0, 1)
    pd.DataFrame({"y_true": y, "proba": proba}).to_csv(
        tmp_path / "no_pagevalues_oof.csv", index=False
    )
    table = data.profit_table(
        tmp_path, "no_pagevalues", {"value_per_buyer": 25.0, "cost_per_contact": 2.0}
    )
    assert {"threshold", "profit_per_1000", "recall", "precision"} <= set(table.columns)
    assert len(table) > 50


def test_available_variants_reads_the_reports(tmp_path) -> None:
    (tmp_path / "no_pagevalues_report.json").write_text(json.dumps({"model": "x"}))
    assert data.available_variants(tmp_path) == ["no_pagevalues"]


@pytest.mark.parametrize("name", list(data.PRESETS))
def test_every_preset_is_a_valid_session(name) -> None:
    assert set(data.PRESETS[name]) == set(data.FIELD_NAMES)
    SessionIn(**data.PRESETS[name])


# ---- live scoring helpers (use the small fitted model from conftest) -----------------------
def test_score_form_scores_a_valid_session(api_scorer) -> None:
    result = data.score_form(api_scorer, data.PRESETS["Engaged returning visitor"], top_k=6)
    assert 0 <= result["purchase_probability"] <= 1
    assert len(result["reasons"]) == 6


def test_engaged_visitors_score_higher_than_quick_leavers(api_scorer) -> None:
    engaged = data.score_form(api_scorer, data.PRESETS["Engaged returning visitor"])
    leaver = data.score_form(api_scorer, data.PRESETS["Quick leaver"])
    assert engaged["purchase_probability"] > leaver["purchase_probability"]


def test_score_form_turns_bad_input_into_a_readable_error(api_scorer) -> None:
    bad = {**data.PRESETS["Quick leaver"], "ExitRates": 3.0}
    with pytest.raises(ValueError, match="ExitRates"):
        data.score_form(api_scorer, bad)


def test_reasons_frame_has_one_row_per_reason(api_scorer) -> None:
    result = data.score_form(api_scorer, data.PRESETS["Window shopper"], top_k=4)
    frame = data.reasons_frame(result["reasons"])
    assert list(frame.columns) == ["Feature", "Value", "Effect", "Push on score"]
    assert len(frame) == 4


# ---- charts --------------------------------------------------------------------------------
def test_every_chart_builds_a_figure(df, api_scorer) -> None:
    stages = data.funnel_stages(df, TARGET)
    months = data.cohort_table(df, TARGET, "Month", min_sessions=1)
    cohort = data.cohort_table(df, TARGET, "VisitorType")
    table = pd.DataFrame(
        {
            "Model": ["A", "B"],
            "With PageValues": [0.8, 0.82],
            "Without PageValues": [0.5, 0.52],
            "Spread (without)": [0.02, 0.02],
        }
    )
    importance = pd.DataFrame({"feature": ["a", "b"], "share": [0.6, 0.4]})
    profit = pd.DataFrame({"threshold": [0.1, 0.2], "profit_per_1000": [100.0, 120.0]})
    result = data.score_form(api_scorer, data.PRESETS["Window shopper"])
    reasons = data.reasons_frame(result["reasons"])
    figures = [
        charts.funnel_chart(stages),
        charts.depth_chart(data.depth_bands(df, TARGET)),
        charts.cohort_chart(cohort, "VisitorType", "Visitor type"),
        charts.monthly_chart(months),
        charts.comparison_chart(table),
        charts.importance_chart(importance),
        charts.confusion_chart([[10, 2], [1, 7]]),
        charts.profit_chart(profit, 0.15),
        charts.reasons_chart(reasons, "probability"),
        charts.gauge_chart(0.3, 0.12),
    ]
    assert all(isinstance(f, go.Figure) for f in figures)
    assert all(len(f.data) >= 1 for f in figures)
