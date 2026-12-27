"""Scoring logic of the API, written WITHOUT FastAPI so it can be tested on its own.

`Scorer` loads the deployed model once, then turns raw sessions into a purchase probability, a
yes/no decision at the business threshold, and the top reasons (SHAP) behind each score.
`main.py` is only a thin web layer on top of this class.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.config.settings import Settings, Variant, get_settings
from src.explain import shap_explainer as se

DEFAULT_TOP_K = 5
MAX_TOP_K = 20


class MissingFieldError(ValueError):
    """A field needed by the deployed model was not sent (for example PageValues)."""


def _plain(value: Any) -> Any:
    """numpy numbers -> normal Python values (so they can be written as JSON)."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return round(value, 4)
    return value


class Scorer:
    """The deployed pipeline + its threshold + a SHAP explainer, all loaded once."""

    def __init__(
        self,
        bundle: se.Bundle,
        threshold: float,
        explainer: Any,
        report: dict | None = None,
    ) -> None:
        self.bundle = bundle
        self.threshold = float(threshold)
        self.explainer = explainer
        self.report = report or {}
        steps = getattr(bundle.preprocessor, "named_steps", {})
        self._engineer = steps.get("engineer")

    # ---- loading -----------------------------------------------------------------------
    @classmethod
    def load(cls, settings: Settings | None = None) -> Scorer:
        """Load the deployed model named in config.yaml (this is what the API does at startup)."""
        s = settings or get_settings()
        bundle = se.load_bundle(s)
        report_path = s.models_dir / f"{bundle.variant}_report.json"
        if not report_path.exists():
            raise FileNotFoundError(f"{report_path} not found. Run `python -m src.models.train`.")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        return cls.from_pipeline(
            bundle.pipeline, s, bundle.variant, float(report["threshold"]), report
        )

    @classmethod
    def from_pipeline(
        cls,
        pipeline,
        settings: Settings,
        variant: Variant,
        threshold: float,
        report: dict | None = None,
        background: pd.DataFrame | None = None,
    ) -> Scorer:
        """Build a Scorer from an already fitted pipeline (used by the tests)."""
        bundle = se.bundle_from_pipeline(pipeline, settings, variant)
        if background is None and bundle.model_name not in se.TREE_MODELS:
            from src.data.loader import load_sessions  # only linear models need a background

            sample = load_sessions().sample(200, random_state=settings.random_seed)
            background = se.transform(bundle, sample)
        explainer = se.make_explainer(bundle, background)
        return cls(bundle, threshold, explainer, report)

    # ---- scoring -----------------------------------------------------------------------
    def to_frame(self, sessions: list[dict]) -> pd.DataFrame:
        """List of session dicts -> DataFrame with exactly the columns the model expects."""
        frame = pd.DataFrame(sessions)
        for column in self.bundle.input_columns:
            if column not in frame.columns or frame[column].isna().any():
                raise MissingFieldError(
                    f"'{column}' is required by the deployed {self.bundle.display_name} model "
                    f"({self.bundle.variant})."
                )
        return frame[self.bundle.input_columns]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.bundle.pipeline.predict_proba(X)[:, 1]

    def score(
        self, sessions: list[dict], top_k: int = DEFAULT_TOP_K, explain: bool = True
    ) -> list[dict]:
        """Score sessions. One dict per session, in the same order as the input."""
        if not 1 <= top_k <= MAX_TOP_K:
            raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}.")
        X = self.to_frame(sessions)
        proba = self.predict_proba(X)

        reasons: list[list[dict]] | list[None]
        if explain:
            reasons = self._reasons(X, top_k)
        else:
            reasons = [None] * len(X)

        results = []
        for p, why in zip(proba, reasons, strict=True):
            flagged = bool(p >= self.threshold)
            results.append(
                {
                    "purchase_probability": round(float(p), 4),
                    "threshold": self.threshold,
                    "flagged": flagged,
                    "decision": (
                        "Likely buyer: worth acting on (offer, live chat)."
                        if flagged
                        else "Unlikely to buy now: no action."
                    ),
                    "reasons": why,
                }
            )
        return results

    def _reasons(self, X: pd.DataFrame, top_k: int) -> list[list[dict]]:
        X_t = se.transform(self.bundle, X)
        values, _ = se.shap_values(self.explainer, X_t)
        grouped = se.group_shap(values, self.bundle)
        shown = self._engineer.transform(X) if self._engineer is not None else X

        out = []
        for i in range(len(X)):
            contribution = grouped.iloc[i]
            order = contribution.abs().sort_values(ascending=False).index[:top_k]
            row = []
            for feature in order:
                shap_value = float(contribution[feature])
                effect = "raises" if shap_value > 0 else "lowers"
                value = _plain(shown.iloc[i][feature]) if feature in shown.columns else None
                row.append(
                    {
                        "feature": feature,
                        "value": value,
                        "shap_value": round(shap_value, 4),
                        "effect": effect,
                        "text": f"{feature} = {value} {effect} the buy score",
                    }
                )
            out.append(row)
        return out

    # ---- information -------------------------------------------------------------------
    @property
    def explanation_unit(self) -> str:
        return self.bundle.score_unit

    def info(self) -> dict:
        """Facts about the deployed model, for the /model-info endpoint."""
        r = self.report
        holdout = r.get("holdout_at_threshold", {})
        return {
            "model": self.bundle.display_name,
            "variant": self.bundle.variant,
            "uses_page_values": "PageValues" in self.bundle.input_columns,
            "threshold": self.threshold,
            "business": {k: float(v) for k, v in r.get("business", {}).items()},
            "cv_pr_auc": r.get("cv", {}).get("pr_auc_mean"),
            "holdout": {
                k: float(holdout[k]) for k in ("pr_auc", "recall", "precision") if k in holdout
            },
            "input_columns": list(self.bundle.input_columns),
            "trained_at_utc": r.get("trained_at_utc"),
        }
