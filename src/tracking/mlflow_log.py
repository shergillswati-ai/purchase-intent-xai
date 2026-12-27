"""Record the saved training results in MLflow so every run can be compared later.

Run from the project root (after `python -m src.models.train`):
    python -m src.tracking.mlflow_log
    mlflow ui --backend-store-uri sqlite:///mlflow.db      # then open http://127.0.0.1:5000

This does NOT retrain anything. It only reads the files in `models/` (the JSON reports and the
comparison table) and writes them to a local MLflow store (`mlflow.db` + `mlartifacts/`).
Each variant (with / without PageValues) becomes one run with its parameters, metrics and files.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.config.settings import VARIANTS, get_settings
from src.utils.logging_utils import get_logger

log = get_logger(__name__)

EXPERIMENT = "purchase-intent-xai"
TRACKING_URI = "sqlite:///mlflow.db"


@dataclass
class RunRecord:
    """Everything that will be logged for one variant, collected without MLflow."""

    variant: str
    params: dict[str, str | float | int | bool] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    files: list[Path] = field(default_factory=list)


def _flat_numbers(prefix: str, block: dict) -> dict[str, float]:
    """{'pr_auc': 0.5} -> {'<prefix>_pr_auc': 0.5}. Numbers only (no confusion matrix)."""
    return {
        f"{prefix}_{key}": float(value)
        for key, value in block.items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    }


def collect_runs(models_dir: Path) -> list[RunRecord]:
    """Read the saved reports into plain records. Variants that were not trained are skipped."""
    records = []
    for variant in VARIANTS:
        report_path = models_dir / f"{variant}_report.json"
        if not report_path.exists():
            log.warning("No report for %s, skipping it.", variant)
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        record = RunRecord(variant=variant)
        record.params = {
            "model": report["model"],
            "uses_page_values": report["uses_page_values"],
            "threshold": report["threshold"],
            "cv_folds": report["cv"]["n_splits"],
            **{f"business_{k}": v for k, v in report["business"].items()},
        }
        record.metrics = {
            **_flat_numbers("cv", report["cv"]),
            **_flat_numbers("holdout", report["holdout_at_threshold"]),
        }
        record.files = [
            path
            for path in (
                report_path,
                models_dir / "model_comparison.csv",
                models_dir / f"{variant}_model.joblib",
            )
            if path.exists()
        ]
        records.append(record)
    return records


def comparison_metrics(models_dir: Path, variant: str) -> dict[str, float]:
    """PR-AUC of every model tried in this variant, e.g. {'pr_auc_CatBoost': 0.525}."""
    path = models_dir / "model_comparison.csv"
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    table = table[table["variant"] == variant]
    return {f"cv_pr_auc_{row.model}": float(row.pr_auc_mean) for row in table.itertuples()}


def log_to_mlflow(models_dir: Path, tracking_uri: str = TRACKING_URI) -> int:
    """Write one MLflow run per variant. Returns the number of runs written."""
    records = collect_runs(models_dir)
    if not records:
        raise FileNotFoundError(f"No *_report.json found in {models_dir}. Train first.")
    import mlflow  # imported here so the rest of the project never needs MLflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    for record in records:
        with mlflow.start_run(run_name=record.variant):
            mlflow.set_tag("variant", record.variant)
            mlflow.log_params(record.params)
            mlflow.log_metrics({**record.metrics, **comparison_metrics(models_dir, record.variant)})
            for path in record.files:
                mlflow.log_artifact(str(path))
        log.info("Logged %s (%s)", record.variant, record.params["model"])
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tracking-uri", default=TRACKING_URI)
    args = parser.parse_args()
    settings = get_settings()
    count = log_to_mlflow(settings.models_dir, args.tracking_uri)
    print(f"Logged {count} runs to {args.tracking_uri}. View them with:")
    print("    mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()
