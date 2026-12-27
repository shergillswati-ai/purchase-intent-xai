"""MLflow logging. The collecting logic needs no MLflow; the real logging runs only if installed."""

from __future__ import annotations

import pytest

from src.config.settings import get_settings
from src.tracking import mlflow_log

MODELS = get_settings().models_dir


def test_collect_runs_reads_every_trained_variant() -> None:
    records = mlflow_log.collect_runs(MODELS)
    assert {r.variant for r in records} == {"with_pagevalues", "no_pagevalues"}
    deployed = next(r for r in records if r.variant == "no_pagevalues")
    assert deployed.params["uses_page_values"] is False
    assert 0 < deployed.params["threshold"] < 1
    assert 0 < deployed.metrics["cv_pr_auc_mean"] < 1
    assert 0 < deployed.metrics["holdout_recall"] <= 1


def test_metrics_are_plain_numbers_only() -> None:
    for record in mlflow_log.collect_runs(MODELS):
        assert all(isinstance(v, float) for v in record.metrics.values())
        assert not any("confusion" in key for key in record.metrics)


def test_every_logged_file_exists() -> None:
    for record in mlflow_log.collect_runs(MODELS):
        assert record.files and all(path.exists() for path in record.files)


def test_missing_reports_are_skipped(tmp_path) -> None:
    assert mlflow_log.collect_runs(tmp_path) == []
    with pytest.raises(FileNotFoundError):
        mlflow_log.log_to_mlflow(tmp_path)


def test_comparison_metrics_has_one_entry_per_model() -> None:
    metrics = mlflow_log.comparison_metrics(MODELS, "no_pagevalues")
    assert metrics and all(k.startswith("cv_pr_auc_") for k in metrics)
    assert mlflow_log.comparison_metrics(MODELS.parent / "nowhere", "no_pagevalues") == {}


def test_real_mlflow_run_is_written(tmp_path) -> None:
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    assert mlflow_log.log_to_mlflow(MODELS, uri) == 2
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=[mlflow_log.EXPERIMENT])
    assert len(runs) == 2
    assert "metrics.cv_pr_auc_mean" in runs.columns
