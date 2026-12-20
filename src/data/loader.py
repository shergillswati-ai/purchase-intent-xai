"""Data-access layer: load the sessions CSV and validate it (PRD 4.1).

Every notebook, the API and the dashboard must load data through
`load_sessions()` so they all see exactly the same thing.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pandas.api.types import is_numeric_dtype

from src.config.settings import Settings, get_settings
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class DataValidationError(ValueError):
    """Raised when the CSV does not look like what the project expects."""


def validate_sessions(df: pd.DataFrame, settings: Settings) -> None:
    """Check expected columns, numeric dtypes and a binary target.

    Raises:
        DataValidationError: with a clear message describing the problem.
    """
    expected = set(settings.feature_columns) | {settings.target}
    missing = sorted(expected - set(df.columns))
    if missing:
        raise DataValidationError(f"CSV is missing expected columns: {missing}")

    numeric_cols = settings.columns.skewed_numeric + settings.columns.other_numeric
    not_numeric = [c for c in numeric_cols if not is_numeric_dtype(df[c])]
    if not_numeric:
        raise DataValidationError(f"Columns should be numeric but are not: {not_numeric}")

    if not set(df[settings.target].dropna().unique()) <= {0, 1}:
        raise DataValidationError(f"Target '{settings.target}' must contain only 0/1.")

    if df.empty:
        raise DataValidationError("CSV has no rows.")


def load_sessions(path: str | Path | None = None) -> pd.DataFrame:
    """Load the e-commerce sessions CSV and validate it.

    Args:
        path: optional override for the CSV path (default comes from config.yaml).

    Raises:
        FileNotFoundError: if the CSV does not exist.
        DataValidationError: if the CSV content is not as expected.
    """
    settings = get_settings()
    csv_path = Path(path) if path else settings.data_path
    if not csv_path.exists():
        logger.error("Data file not found: %s", csv_path)
        raise FileNotFoundError(
            f"Data file not found: {csv_path}. Put ecommerce_sessions.csv in dataset/."
        )
    try:
        df = pd.read_csv(csv_path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise DataValidationError(f"Could not read CSV {csv_path}: {exc}") from exc

    validate_sessions(df, settings)
    logger.info("Loaded %d rows x %d columns from %s", *df.shape, csv_path.name)
    return df
