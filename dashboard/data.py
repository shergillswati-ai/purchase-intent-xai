"""Data preparation for the dashboard (PRD 4.8), written WITHOUT Streamlit.

Keeping the numbers separate from the screens means they can be unit-tested, and the
dashboard itself only has to draw them. Nothing here trains a model: everything is read from
the files that `python -m src.models.train` and `python -m src.explain.run` already wrote.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from src.api.schemas import SessionIn
from src.api.service import Scorer
from src.models.evaluate import profit_curve
from src.models.model_zoo import MODEL_NAMES

MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
PRETTY = {
    "LogReg": "Logistic Regression",
    "DecisionTree": "Decision Tree",
    "RandomForest": "Random Forest",
    "XGBoost": "XGBoost",
    "LightGBM": "LightGBM",
    "CatBoost": "CatBoost",
}
DEPTH_BANDS = [(-1, 0, "0"), (0, 5, "1-5"), (5, 15, "6-15"), (15, 40, "16-40"), (40, 10**6, "41+")]
COHORTS = {
    "Visitor type": "VisitorType",
    "Month": "Month",
    "Weekend": "Weekend",
    "Traffic type": "TrafficType",
    "Region": "Region",
    "Browser": "Browser",
    "Operating system": "OperatingSystems",
}

# Three typical sessions for the live-scoring page (all valid for the API schema).
_BASE = {
    "Administrative": 0,
    "Administrative_Duration": 0.0,
    "Informational": 0,
    "Informational_Duration": 0.0,
    "SpecialDay": 0.0,
    "Month": "Nov",
    "OperatingSystems": 2,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 2,
    "Weekend": False,
}
PRESETS: dict[str, dict] = {
    "Window shopper": {
        **_BASE,
        "Administrative": 1,
        "Administrative_Duration": 30.0,
        "ProductRelated": 12,
        "ProductRelated_Duration": 350.0,
        "BounceRates": 0.02,
        "ExitRates": 0.05,
        "VisitorType": "New_Visitor",
    },
    "Quick leaver": {
        **_BASE,
        "ProductRelated": 1,
        "ProductRelated_Duration": 8.0,
        "BounceRates": 0.2,
        "ExitRates": 0.2,
        "Month": "Feb",
        "VisitorType": "New_Visitor",
    },
    "Engaged returning visitor": {
        **_BASE,
        "Administrative": 3,
        "Administrative_Duration": 90.0,
        "Informational": 1,
        "Informational_Duration": 40.0,
        "ProductRelated": 55,
        "ProductRelated_Duration": 2400.0,
        "BounceRates": 0.004,
        "ExitRates": 0.02,
        "VisitorType": "Returning_Visitor",
    },
}
FIELD_NAMES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "SpecialDay",
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]


# ---- the sessions dataset ------------------------------------------------------------------
def overview_stats(df: pd.DataFrame, target: str) -> dict:
    """Headline numbers of the dataset."""
    buyers = int(df[target].sum())
    return {
        "sessions": len(df),
        "buyers": buyers,
        "conversion_rate": buyers / len(df),
        "returning_share": float((df["VisitorType"] == "Returning_Visitor").mean()),
        "no_purchase_accuracy": 1 - buyers / len(df),
    }


def pagevalues_fact(df: pd.DataFrame, target: str) -> dict:
    """The PageValues finding: sessions with PageValues = 0 never buy."""
    zero = df[df["PageValues"] == 0]
    return {
        "zero_sessions": len(zero),
        "zero_buyers": int(zero[target].sum()),
        "share_of_all": len(zero) / len(df),
    }


def funnel_stages(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """All sessions -> looked at products -> bought (buyers who looked at products)."""
    looked = df[df["ProductRelated"] > 0]
    bought = int(looked[target].sum())
    stages = pd.DataFrame(
        {
            "stage": ["All sessions", "Looked at product pages", "Bought"],
            "sessions": [len(df), len(looked), bought],
        }
    )
    stages["share_of_all"] = stages["sessions"] / len(df)
    stages["from_previous"] = stages["sessions"] / stages["sessions"].shift(1)
    return stages


def buyers_without_product_pages(df: pd.DataFrame, target: str) -> int:
    """Buyers that never viewed a product page (they are not in the funnel's last stage)."""
    return int(df[df["ProductRelated"] == 0][target].sum())


def depth_bands(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Conversion rate by how many product pages the visitor looked at."""
    rows = []
    for low, high, label in DEPTH_BANDS:
        part = df[(df["ProductRelated"] > low) & (df["ProductRelated"] <= high)]
        rows.append(
            {
                "product pages": label,
                "sessions": len(part),
                "buyers": int(part[target].sum()),
                "conversion_rate": float(part[target].mean()) if len(part) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def cohort_table(
    df: pd.DataFrame, target: str, by: str, min_sessions: int = 30, top: int = 15
) -> pd.DataFrame:
    """Sessions, buyers and conversion rate for every value of one column."""
    grouped = df.groupby(by, observed=True)[target].agg(sessions="size", buyers="sum")
    grouped["conversion_rate"] = grouped["buyers"] / grouped["sessions"]
    grouped = grouped[grouped["sessions"] >= min_sessions]
    if by == "Month":
        grouped = grouped.reindex([m for m in MONTH_ORDER if m in grouped.index])
    else:
        grouped = grouped.sort_values("sessions", ascending=False).head(top)
        if by in {"TrafficType", "Region", "Browser", "OperatingSystems"}:
            grouped = grouped.sort_index()
    out = grouped.reset_index()
    out[by] = out[by].astype(str)
    out["buyers"] = out["buyers"].astype(int)
    return out


# ---- saved model files ---------------------------------------------------------------------
def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_report(models_dir: Path, variant: str) -> dict | None:
    return read_json(models_dir / f"{variant}_report.json")


def available_variants(models_dir: Path) -> list[str]:
    return [v for v in ("no_pagevalues", "with_pagevalues") if load_report(models_dir, v)]


def comparison_table(models_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """PR-AUC of every trained model with and without PageValues, plus the skipped models."""
    path = models_dir / "model_comparison.csv"
    if not path.exists():
        return pd.DataFrame(), []
    raw = pd.read_csv(path)
    score = raw.pivot(index="model", columns="variant", values="pr_auc_mean")
    spread = raw.pivot(index="model", columns="variant", values="pr_auc_std")
    table = pd.DataFrame(
        {
            "Model": [PRETTY.get(m, m) for m in score.index],
            "With PageValues": score.get("with_pagevalues"),
            "Without PageValues": score.get("no_pagevalues"),
            "Spread (without)": spread.get("no_pagevalues"),
        }
    )
    table = table.sort_values("Without PageValues", ascending=False).reset_index(drop=True)
    skipped = [PRETTY.get(m, m) for m in MODEL_NAMES if m not in set(raw["model"])]
    return table, skipped


def profit_table(models_dir: Path, variant: str, business: dict) -> pd.DataFrame:
    """Profit, recall and precision for every threshold, from the out-of-fold predictions."""
    path = models_dir / f"{variant}_oof.csv"
    if not path.exists():
        return pd.DataFrame()
    oof = pd.read_csv(path)
    return profit_curve(
        oof["y_true"].to_numpy(),
        oof["proba"].to_numpy(),
        business["value_per_buyer"],
        business["cost_per_contact"],
    )


def load_importance(models_dir: Path) -> pd.DataFrame | None:
    path = models_dir / "shap_importance.csv"
    return pd.read_csv(path) if path.exists() else None


# ---- live scoring --------------------------------------------------------------------------
def score_form(scorer: Scorer, record: dict, top_k: int = 8) -> dict:
    """Validate one session typed into the form and score it. Raises ValueError with a message."""
    try:
        session = SessionIn(**record)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        raise ValueError(problems) from exc
    return scorer.score([session.model_dump()], top_k=top_k, explain=True)[0]


def reasons_frame(reasons: list[dict]) -> pd.DataFrame:
    """The reasons of one prediction as a small table for display."""
    return pd.DataFrame(
        {
            "Feature": [r["feature"] for r in reasons],
            "Value": [str(r["value"]) for r in reasons],
            "Effect": [r["effect"] for r in reasons],
            "Push on score": [r["shap_value"] for r in reasons],
        }
    )
