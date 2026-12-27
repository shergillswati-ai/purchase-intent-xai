"""Tests for the model zoo, the business threshold and the training helpers."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.config.settings import get_settings
from src.data.loader import load_sessions
from src.models import model_zoo
from src.models.evaluate import best_threshold, profit_at_threshold, profit_curve
from src.models.model_zoo import MODEL_NAMES, get_model, get_models, positive_class_weight
from src.models.train import choose_model, cross_validate_model, fit_and_report, make_pipeline


@pytest.fixture(scope="module")
def sample() -> tuple[pd.DataFrame, pd.Series]:
    """A stratified 1,000-row sample keeps these tests fast."""
    s = get_settings()
    df = load_sessions()
    part = df.groupby(s.target, group_keys=False).sample(frac=1000 / len(df), random_state=1)
    part = part.sample(frac=1.0, random_state=2)  # shuffle: the groupby output is sorted by class
    cols = s.for_variant("with_pagevalues").feature_columns
    return part[cols].reset_index(drop=True), part[s.target].reset_index(drop=True)


def test_positive_class_weight() -> None:
    y = np.array([0] * 84 + [1] * 16)
    assert positive_class_weight(y) == pytest.approx(5.25)
    with pytest.raises(ValueError):
        positive_class_weight(np.zeros(10))


def test_model_zoo_balancing_switch() -> None:
    models = get_models(seed=7, scale_pos_weight=5.0)
    assert set(models) <= set(MODEL_NAMES)
    assert {"LogReg", "DecisionTree", "RandomForest"} <= set(models)  # pure scikit-learn
    plain = get_models(seed=7, scale_pos_weight=5.0, balanced=False)
    assert plain["LogReg"].class_weight is None
    if "XGBoost" in models:
        assert models["XGBoost"].scale_pos_weight == 5.0
        assert plain["XGBoost"].scale_pos_weight == 1.0


def test_all_six_models_load_when_the_libraries_are_allowed() -> None:
    models = get_models()
    if len(models) < len(MODEL_NAMES):
        pytest.skip(
            "Some libraries are blocked on this machine (e.g. Windows Application Control)."
        )
    assert list(models) == MODEL_NAMES


def test_a_blocked_library_skips_only_that_model(monkeypatch) -> None:
    def blocked(seed, weight, balanced):
        raise ImportError("DLL load failed: blocked by policy")

    monkeypatch.setitem(model_zoo._FACTORIES, "CatBoost", blocked)
    assert "CatBoost" not in get_models()  # skipped, the others still work
    assert "LogReg" in get_models()
    with pytest.raises(ImportError):
        get_models(skip_unavailable=False)
    with pytest.raises(ImportError, match="cannot be loaded"):
        get_model("CatBoost")
    with pytest.raises(ValueError, match="Unknown model"):
        get_model("MagicForest")


def test_choose_model_auto_and_named() -> None:
    table = pd.DataFrame(
        {
            "variant": ["no_pagevalues", "no_pagevalues", "with_pagevalues"],
            "model": ["CatBoost", "XGBoost", "XGBoost"],
        }
    )
    assert choose_model(table, "no_pagevalues") == "CatBoost"  # table is sorted best first
    assert choose_model(table, "no_pagevalues", "XGBoost") == "XGBoost"
    with pytest.raises(ValueError, match="was not trained"):
        choose_model(table, "with_pagevalues", "CatBoost")


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_trains_and_gives_valid_probabilities(name: str, sample) -> None:
    X, y = sample
    s = get_settings()
    models = get_models(s.random_seed, positive_class_weight(y.to_numpy()))
    if name not in models:
        pytest.skip(f"{name} is not available on this machine")
    pipe = make_pipeline(s, models[name])
    pipe.fit(X, y)
    proba = pipe.predict_proba(X)[:, 1]
    assert proba.shape == (len(X),)
    assert np.all((proba >= 0) & (proba <= 1))


def test_profit_and_threshold_by_hand() -> None:
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.6, 0.4, 0.1])
    # Flag the first two: 2 buyers * 10 - 2 contacts * 1 = 18
    assert profit_at_threshold(y, p, 0.5, value_per_buyer=10, cost_per_contact=1) == 18
    # Flag everyone: 2 * 10 - 4 * 1 = 16
    assert profit_at_threshold(y, p, 0.05, value_per_buyer=10, cost_per_contact=1) == 16
    threshold, per_1000 = best_threshold(y, p, 10, 1)
    assert 0.41 <= threshold <= 0.6
    assert per_1000 == pytest.approx(4500)
    curve = profit_curve(y, p, 10, 1)
    assert {"threshold", "profit", "recall", "precision", "flagged_share"} <= set(curve.columns)


def test_cheap_contacts_give_a_lower_threshold_than_expensive_ones() -> None:
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.2, 2000)
    p = np.clip(y * 0.35 + rng.normal(0.3, 0.15, 2000), 0, 1)
    cheap, _ = best_threshold(y, p, value_per_buyer=25, cost_per_contact=1)
    costly, _ = best_threshold(y, p, value_per_buyer=25, cost_per_contact=10)
    assert cheap < costly


def test_cross_validation_gives_one_prediction_per_row(sample) -> None:
    X, y = sample
    s = get_settings()
    pipe = make_pipeline(s, LogisticRegression(class_weight="balanced", max_iter=1000))
    cv = cross_validate_model(pipe, X, y, n_splits=3, seed=s.random_seed)
    assert cv.oof_proba.shape == (len(y),)
    assert np.isfinite(cv.oof_proba).all()
    assert len(cv.pr_auc_folds) == 3
    assert cv.pr_auc_mean > y.mean()  # clearly better than guessing


def test_variants_decide_whether_pagevalues_is_used() -> None:
    s = get_settings()
    assert "PageValues" in s.for_variant("with_pagevalues").feature_columns
    assert "PageValues" not in s.for_variant("no_pagevalues").feature_columns
    assert "PageValues" not in s.drop_columns  # the original settings are not modified
    with pytest.raises(ValueError):
        s.for_variant("nonsense")  # type: ignore[arg-type]
    assert s.deployed_model_path.name.endswith("_model.joblib")


def test_fit_and_report_saves_model_and_report(sample, tmp_path) -> None:
    X, y = sample
    s = get_settings().model_copy(deep=True)
    s.paths.models_dir = str(tmp_path)  # an absolute path wins over PROJECT_ROOT
    half = len(X) // 2
    cv = cross_validate_model(
        make_pipeline(s.for_variant("no_pagevalues"), LogisticRegression(max_iter=1000)),
        X.iloc[:half][s.for_variant("no_pagevalues").feature_columns],
        y.iloc[:half],
        n_splits=3,
        seed=s.random_seed,
    )
    report = fit_and_report(
        "no_pagevalues", "LogReg", cv, X.iloc[:half], y.iloc[:half], X.iloc[half:], y.iloc[half:], s
    )
    assert 0.0 < report["threshold"] < 1.0
    assert report["uses_page_values"] is False
    assert (tmp_path / "no_pagevalues_model.joblib").exists()
    assert json.loads((tmp_path / "no_pagevalues_report.json").read_text())["model"] == "LogReg"
    saved = joblib.load(tmp_path / "no_pagevalues_model.joblib")
    assert saved.predict_proba(X.iloc[half:])[:, 1].shape == (len(X) - half,)


def test_imbalance_strategies_build_and_fit(sample) -> None:
    from src.models.imbalance import STRATEGIES, build_strategy_pipeline

    X, y = sample
    cfg = get_settings().for_variant("no_pagevalues")
    X = X[cfg.feature_columns]
    for strategy in STRATEGIES:
        pipe = build_strategy_pipeline(strategy, cfg, "LogReg", y.to_numpy())
        pipe.fit(X, y)
        proba = pipe.predict_proba(X)[:, 1]
        assert np.all((proba >= 0) & (proba <= 1))
        assert ("smote" in dict(pipe.steps)) == (strategy == "smote")
    with pytest.raises(ValueError):
        build_strategy_pipeline("magic", cfg, "LogReg", y.to_numpy())


def test_readme_results_block_is_built_from_the_models_folder(tmp_path):
    """The README table is generated from model_comparison.csv, never typed by hand."""
    import json

    import pandas as pd

    from src.models.readme_results import build_results_block, update_readme

    rows, reports = [], {}
    for variant, base in [("with_pagevalues", 0.84), ("no_pagevalues", 0.52)]:
        for i, name in enumerate(["XGBoost", "LogReg"]):
            rows.append(
                {
                    "variant": variant,
                    "model": name,
                    "pr_auc_mean": base - 0.01 * i,
                    "pr_auc_std": 0.01,
                }
            )
        cm = [[900, 1100], [30, 370]]
        holdout = {"pr_auc": base, "recall": 0.9, "precision": 0.3, "confusion_matrix": cm}
        reports[variant] = {
            "model": "XGBoost",
            "threshold": 0.2,
            "cv": {"pr_auc_mean": base},
            "holdout_at_threshold": holdout,
        }
        oof = pd.DataFrame({"y_true": [0, 0, 1, 1] * 25, "proba": [0.1, 0.3, 0.6, 0.9] * 25})
        oof.to_csv(tmp_path / f"{variant}_oof.csv", index=False)
        (tmp_path / f"{variant}_report.json").write_text(json.dumps(reports[variant]))
    pd.DataFrame(rows).to_csv(tmp_path / "model_comparison.csv", index=False)

    block = build_results_block(tmp_path)
    assert "| XGBoost | **0.840** | **0.520** |" in block
    assert "| Logistic Regression | 0.830 | 0.510 |" in block
    assert "CatBoost could not be loaded" in block

    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- RESULTS:START -->\nSTALE-NUMBERS\n<!-- RESULTS:END -->\nend\n")
    update_readme(readme, tmp_path)
    text = readme.read_text()
    assert "STALE-NUMBERS" not in text
    assert text.startswith("intro") and text.rstrip().endswith("end")


def test_readme_xai_block_is_built_from_the_summary(tmp_path):
    from src.models.readme_results import build_xai_block

    summary = {
        "model": "XGBClassifier",
        "n_test_rows": 800,
        "top_features": [
            {"feature": "ProductRelated", "share": 0.24, "direction": "higher value raises"}
        ],
        "lime": {
            "k": 3.0,
            "sessions": 30.0,
            "shap_lime_top_k_overlap": 0.5,
            "lime_repeat_top_k_overlap": 0.6,
        },
    }
    (tmp_path / "xai_summary.json").write_text(json.dumps(summary))
    block = build_xai_block(tmp_path)
    assert "| ProductRelated | 24.0% | higher value raises |" in block
    assert "matched SHAP's top 3 50% of the time" in block


def test_a_library_that_raises_its_own_error_is_treated_as_blocked(monkeypatch) -> None:
    """XGBoost raises XGBoostError (not ImportError) when Windows blocks xgboost.dll."""

    def broken(name):
        raise RuntimeError("first line\nError message(s): ['[WinError 4551] blocked']")

    monkeypatch.setattr(model_zoo.importlib, "import_module", broken)
    models = get_models()
    assert "XGBoost" not in models and "LightGBM" not in models
    assert "RandomForest" in models  # pure scikit-learn, never blocked
    with pytest.raises(ImportError, match="WinError 4551"):
        get_model("XGBoost")
