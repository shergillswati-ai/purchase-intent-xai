"""Tests for the SHAP / LIME explainers and the model card."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.config.settings import get_settings
from src.data.loader import load_sessions
from src.explain import shap_explainer as se
from src.explain.lime_explainer import lime_weights, make_lime_explainer, top_overlap
from src.explain.model_card import build_model_card
from src.explain.run import feature_direction
from src.models.model_zoo import get_model, positive_class_weight
from src.models.train import make_pipeline

VARIANT = "no_pagevalues"


def _fit_bundle(model_name: str):
    """Train a small pipeline on 900 sessions and wrap it for the explainers."""
    s = get_settings()
    cfg = s.for_variant(VARIANT)
    df = load_sessions().sample(1500, random_state=3).reset_index(drop=True)
    train, test = df.iloc[:900], df.iloc[900:1100]
    try:
        model = get_model(model_name, 0, positive_class_weight(train[s.target].to_numpy()))
    except ImportError:
        pytest.skip(f"{model_name} cannot be loaded on this machine")
    pipeline = make_pipeline(cfg, model).fit(train[cfg.feature_columns], train[s.target])
    bundle = se.bundle_from_pipeline(pipeline, s, VARIANT)
    return bundle, train, test


@pytest.fixture(scope="module", params=["LogReg", "RandomForest", "XGBoost"])
def explained(request):
    bundle, train, test = _fit_bundle(request.param)
    X_t = se.transform(bundle, test)
    background = se.transform(bundle, train.head(200))
    explainer = se.make_explainer(bundle, background)
    values, base = se.shap_values(explainer, X_t)
    return bundle, X_t, background, values, base


def test_original_feature_maps_one_hot_names_back() -> None:
    cats = ["Month", "VisitorType", "Region"]
    assert se.original_feature("Month_May", cats) == "Month"
    assert se.original_feature("VisitorType_New_Visitor", cats) == "VisitorType"
    assert se.original_feature("ProductRelated", cats) == "ProductRelated"
    assert se.original_feature("Administrative_Duration", cats) == "Administrative_Duration"


def test_shap_values_add_up_to_the_model_score(explained) -> None:
    bundle, X_t, _, values, base = explained
    assert values.shape == X_t.shape
    expected = se.raw_score(bundle, X_t)
    assert np.abs(base + values.sum(axis=1) - expected).max() < 1e-3


def test_grouping_keeps_the_total_and_uses_original_names(explained) -> None:
    bundle, _, _, values, _ = explained
    grouped = se.group_shap(values, bundle)
    assert np.allclose(grouped.sum(axis=1), values.sum(axis=1), atol=1e-6)
    assert "Month" in grouped.columns and not any(c.startswith("Month_") for c in grouped.columns)
    assert grouped.shape[1] < values.shape[1]


def test_global_importance_is_sorted_and_shares_sum_to_one(explained) -> None:
    bundle, _, _, values, _ = explained
    table = se.global_importance(values, bundle)
    assert table["mean_abs_shap"].is_monotonic_decreasing
    assert table["share"].sum() == pytest.approx(1.0)
    assert list(table.columns) == ["feature", "mean_abs_shap", "share"]


def test_explain_row_adds_up(explained) -> None:
    bundle, X_t, _, values, base = explained
    out = se.explain_row(values, base, bundle, row=0, top=5)
    assert len(out) == 6 and out["feature"].iloc[-1] == "all other features"
    assert out.attrs["base_value"] + out["shap"].sum() == pytest.approx(out.attrs["raw_score"])
    assert out.attrs["raw_score"] == pytest.approx(se.raw_score(bundle, X_t)[0], abs=1e-3)
    assert 0 <= se.to_probability(out.attrs["raw_score"], bundle) <= 1


def test_lime_returns_grouped_finite_weights(explained) -> None:
    bundle, X_t, background, _, _ = explained
    explainer = make_lime_explainer(bundle, background, seed=0)
    weights = lime_weights(explainer, bundle, X_t.iloc[0].to_numpy(), 8, num_samples=300, seed=1)
    assert 1 <= len(weights) <= 8
    assert np.isfinite(weights["weight"]).all()
    assert weights["feature"].is_unique
    assert not any(f.startswith("Month_") for f in weights["feature"])


def test_top_overlap_counts_shared_features() -> None:
    a = pd.Series({"x": 3.0, "y": -2.0, "z": 1.0, "w": 0.1})
    b = pd.Series({"x": 0.5, "w": 0.4, "y": -0.3, "z": 0.0})
    assert top_overlap(a, b, k=2) == pytest.approx(0.5)  # {x, y} vs {x, w}
    assert top_overlap(a, a, k=3) == 1.0


def test_feature_direction() -> None:
    raw = pd.Series(np.arange(100.0))
    assert "raises" in feature_direction(raw, raw * 0.1)
    assert "lowers" in feature_direction(raw, -raw)
    assert feature_direction(raw, pd.Series(np.zeros(100))) == "no single direction"
    assert feature_direction(pd.Series(np.ones(100)), raw) == "no effect"


def test_model_card_is_built_from_the_files(tmp_path) -> None:
    cm = [[900, 1100], [30, 370]]
    held = {
        "pr_auc": 0.55,
        "recall": 0.92,
        "precision": 0.25,
        "accuracy": 0.54,
        "confusion_matrix": cm,
    }
    report = {
        "model": "XGBoost",
        "variant": VARIANT,
        "uses_page_values": False,
        "threshold": 0.21,
        "business": {"value_per_buyer": 25.0, "cost_per_contact": 2.0},
        "cv": {"pr_auc_mean": 0.52, "pr_auc_std": 0.02, "roc_auc_mean": 0.82},
        "holdout_at_threshold": held,
        "holdout_at_0.5": {"recall": 0.7, "precision": 0.4},
        "holdout_profit_per_1000": 2400.0,
        "n_train": 9600,
        "n_test": 2400,
        "random_seed": 42,
        "trained_at_utc": "2026-12-26T10:00:00+00:00",
        "library_versions": {"scikit-learn": "1.9.1", "xgboost": "3.5.0", "lightgbm": "4.7.0"},
    }
    summary = {
        "variant": VARIANT,
        "model": "XGBClassifier",
        "n_test_rows": 800,
        "shap_additivity_max_error": 1e-6,
        "top_features": [
            {
                "feature": "ProductRelated",
                "share": 0.24,
                "direction": "higher value raises the buy score",
            }
        ],
        "lime": {
            "k": 3.0,
            "sessions": 30.0,
            "shap_lime_top_k_overlap": 0.5,
            "lime_repeat_top_k_overlap": 0.6,
        },
    }
    (tmp_path / f"{VARIANT}_report.json").write_text(json.dumps(report))
    (tmp_path / "xai_summary.json").write_text(json.dumps(summary))
    card = build_model_card(tmp_path)
    assert card.startswith("# Model card: XGBoost (no pagevalues)")
    assert "| ProductRelated | 24.0% | higher value raises the buy score |" in card
    assert "does **not** use `PageValues`" in card
    assert "about 25.0% of flagged sessions" not in card  # 370 / 1470 = 25.2%
    assert "25.2%" in card


def test_a_saved_model_whose_library_is_blocked_gives_a_clear_import_error(
    monkeypatch, tmp_path
) -> None:
    """If Windows blocks a DLL while the model is unpickled, callers get one clear ImportError."""
    settings = get_settings().model_copy(deep=True)
    settings.paths.models_dir = str(tmp_path)
    (tmp_path / f"{VARIANT}_model.joblib").write_bytes(b"not a real model")

    def broken(path):
        raise RuntimeError("first line\nError message(s): ['[WinError 4551] blocked']")

    monkeypatch.setattr(se.joblib, "load", broken)
    with pytest.raises(ImportError, match="WinError 4551"):
        se.load_bundle(settings, VARIANT)
