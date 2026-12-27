"""SHAP explanations for the deployed model (PRD 4.6).

SHAP answers "how much did each feature push THIS prediction up or down?". Values are in
log-odds (the model's raw score; random forests use probability): positive pushes towards
"will buy", negative towards "will not buy". For one session

    base value + sum of all SHAP values = the model's raw score for that session.

The model is trained on one-hot columns such as `Month_May`. A manager does not think in
"Month_May", so `group_shap` adds the one-hot columns of the same original feature back
together (SHAP values are additive, so this is exact).
"""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config.settings import Settings, Variant, get_settings
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

TREE_MODELS = {"XGBClassifier", "LGBMClassifier", "CatBoostClassifier", "RandomForestClassifier"}
LINEAR_MODELS = {"LogisticRegression"}
DISPLAY_NAMES = {
    "XGBClassifier": "XGBoost",
    "LGBMClassifier": "LightGBM",
    "CatBoostClassifier": "CatBoost",
    "RandomForestClassifier": "Random Forest",
    "LogisticRegression": "Logistic Regression",
    "DecisionTreeClassifier": "Decision Tree",
}


@dataclass
class Bundle:
    """The saved pipeline split into the parts the explainers need."""

    pipeline: Pipeline
    preprocessor: Pipeline
    model: object
    feature_names: list[str]
    categorical: list[str]
    variant: str
    model_name: str
    input_columns: list[str]

    @property
    def group_of(self) -> dict[str, str]:
        return {name: original_feature(name, self.categorical) for name in self.feature_names}

    @property
    def display_name(self) -> str:
        return DISPLAY_NAMES.get(self.model_name, self.model_name)

    @property
    def score_is_probability(self) -> bool:
        """Random forests are explained on the probability scale, the others in log-odds."""
        return self.model_name == "RandomForestClassifier"

    @property
    def score_unit(self) -> str:
        return "probability" if self.score_is_probability else "log-odds"


def original_feature(name: str, categorical: list[str]) -> str:
    """`Month_May` -> `Month`; any non one-hot name stays as it is."""
    for column in categorical:
        if name.startswith(f"{column}_"):
            return column
    return name


def load_bundle(settings: Settings | None = None, variant: Variant | None = None) -> Bundle:
    """Load the saved pipeline of a variant (default: the deployed one) and split it up."""
    s = settings or get_settings()
    chosen = variant or s.deployment.variant
    path = s.model_path(chosen)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.models.train` first.")
    try:
        pipeline = joblib.load(path)
    except ImportError:
        raise
    except Exception as exc:  # e.g. XGBoostError when Windows blocks xgboost.dll
        lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
        raise ImportError(
            f"{path.name} needs a library that cannot be loaded on this machine: "
            f"{lines[-1] if lines else exc}. Train a model that works here "
            "(set deployment.model in config.yaml) with `python -m src.models.train`."
        ) from exc
    return bundle_from_pipeline(pipeline, s, chosen)


def bundle_from_pipeline(pipeline: Pipeline, settings: Settings, variant: Variant) -> Bundle:
    """Split a fitted pipeline (feature engineering + encoding + model) into explainer parts."""
    preprocessor = pipeline.named_steps["pre"]
    names = [str(n) for n in preprocessor.get_feature_names_out()]
    cfg = settings.for_variant(variant)
    return Bundle(
        pipeline=pipeline,
        preprocessor=preprocessor,
        model=pipeline.named_steps["model"],
        feature_names=names,
        categorical=list(cfg.columns.categorical),
        variant=variant,
        model_name=type(pipeline.named_steps["model"]).__name__,
        input_columns=cfg.feature_columns,
    )


def transform(bundle: Bundle, X: pd.DataFrame) -> pd.DataFrame:
    """Raw session columns -> the numeric matrix the model really sees."""
    values = bundle.preprocessor.transform(X[bundle.input_columns])
    return pd.DataFrame(np.asarray(values, dtype=float), columns=bundle.feature_names)


def raw_score(bundle: Bundle, X_t: pd.DataFrame) -> np.ndarray:
    """The score SHAP values add up to, for already transformed rows (see `score_unit`)."""
    proba = np.clip(bundle.model.predict_proba(X_t.to_numpy())[:, 1], 1e-9, 1 - 1e-9)
    return proba if bundle.score_is_probability else np.log(proba / (1 - proba))


def make_explainer(bundle: Bundle, background: pd.DataFrame):
    """The fastest SHAP explainer that is exact for this kind of model."""
    import shap  # imported here so the rest of the project works without it

    if bundle.model_name in TREE_MODELS:
        return shap.TreeExplainer(bundle.model)
    if bundle.model_name in LINEAR_MODELS:
        return shap.LinearExplainer(bundle.model, background.to_numpy())
    logger.warning("No fast SHAP explainer for %s, using the slow generic one.", bundle.model_name)
    return shap.Explainer(lambda x: bundle.model.predict_proba(x)[:, 1], background.to_numpy())


def shap_values(explainer, X_t: pd.DataFrame) -> tuple[np.ndarray, float]:
    """(values of shape rows x features for the 'buy' class, base value)."""
    out = explainer.shap_values(X_t.to_numpy())
    if isinstance(out, list):  # old scikit-learn style: one array per class
        out = out[1]
    values = np.asarray(out)
    if values.ndim == 3:  # rows x features x classes
        values = values[:, :, 1]
    base = np.asarray(explainer.expected_value).ravel()
    return values, float(base[-1])


def group_shap(values: np.ndarray, bundle: Bundle) -> pd.DataFrame:
    """Add the one-hot columns of each original feature back together."""
    frame = pd.DataFrame(values, columns=bundle.feature_names)
    return frame.T.groupby(bundle.group_of).sum().T


def global_importance(values: np.ndarray, bundle: Bundle, grouped: bool = True) -> pd.DataFrame:
    """Mean absolute SHAP value per feature, biggest first."""
    frame = (
        group_shap(values, bundle)
        if grouped
        else pd.DataFrame(values, columns=bundle.feature_names)
    )
    out = frame.abs().mean().sort_values(ascending=False).rename("mean_abs_shap").reset_index()
    out.columns = ["feature", "mean_abs_shap"]
    out["share"] = out["mean_abs_shap"] / out["mean_abs_shap"].sum()
    return out


def explain_row(
    values: np.ndarray, base: float, bundle: Bundle, row: int, top: int = 8
) -> pd.DataFrame:
    """Top contributions for one row (grouped), the rest summed into 'all other features'."""
    contribution = group_shap(values[[row]], bundle).iloc[0]
    order = contribution.abs().sort_values(ascending=False).index
    shown = contribution[order[:top]]
    rest = float(contribution[order[top:]].sum())
    out = pd.DataFrame({"feature": shown.index, "shap": shown.to_numpy()})
    if len(order) > top:
        out.loc[len(out)] = ["all other features", rest]
    out.attrs["base_value"] = base
    out.attrs["raw_score"] = base + float(contribution.sum())
    return out


def to_probability(score: float, bundle: Bundle | None = None) -> float:
    """Model score -> probability (log-odds are converted, probabilities pass through)."""
    if bundle is not None and bundle.score_is_probability:
        return float(score)
    return float(1 / (1 + np.exp(-score)))
