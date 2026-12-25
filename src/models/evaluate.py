"""Choosing the decision threshold from business value (PRD 4.5), not from 0.5.

The idea: every session we flag costs `cost_per_contact` (a discount, an agent's time).
Every flagged session that really is a buyer earns `value_per_buyer`. So

    profit = true_buyers_flagged * value_per_buyer - all_flagged * cost_per_contact

and the best threshold is the one with the highest profit. With cheap contacts and
valuable buyers the best threshold is LOW (flag generously), which is the opposite of
what plain 0.5 would do.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_GRID = np.round(np.arange(0.02, 0.981, 0.01), 2)


def profit_at_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    value_per_buyer: float,
    cost_per_contact: float,
) -> float:
    """Total profit if we flag every session with probability >= threshold."""
    y_true = np.asarray(y_true)
    flagged = np.asarray(y_proba) >= threshold
    true_buyers_flagged = int(np.sum(flagged & (y_true == 1)))
    return float(true_buyers_flagged * value_per_buyer - int(flagged.sum()) * cost_per_contact)


def profit_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    value_per_buyer: float,
    cost_per_contact: float,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Profit, recall, precision and flagged share for every threshold in the grid."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    grid = DEFAULT_GRID if thresholds is None else np.asarray(thresholds)
    buyers = int((y_true == 1).sum())
    rows = []
    for t in grid:
        flagged = y_proba >= t
        n_flagged = int(flagged.sum())
        hits = int(np.sum(flagged & (y_true == 1)))
        rows.append(
            {
                "threshold": float(t),
                "profit": hits * value_per_buyer - n_flagged * cost_per_contact,
                "profit_per_1000": (hits * value_per_buyer - n_flagged * cost_per_contact)
                / len(y_true)
                * 1000,
                "recall": hits / buyers if buyers else 0.0,
                "precision": hits / n_flagged if n_flagged else 0.0,
                "flagged_share": n_flagged / len(y_true),
            }
        )
    return pd.DataFrame(rows)


def best_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    value_per_buyer: float,
    cost_per_contact: float,
    thresholds: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return (best_threshold, profit_per_1000_sessions) on the given predictions."""
    curve = profit_curve(y_true, y_proba, value_per_buyer, cost_per_contact, thresholds)
    best = curve.loc[curve["profit"].idxmax()]
    return float(best["threshold"]), float(best["profit_per_1000"])
