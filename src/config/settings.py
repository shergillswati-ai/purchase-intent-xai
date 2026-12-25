"""Typed settings loader: reads config.yaml once and validates it."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


class PathsConfig(BaseModel):
    data: str
    data_dictionary: str
    models_dir: str


class ColumnsConfig(BaseModel):
    skewed_numeric: list[str]
    other_numeric: list[str]
    categorical: list[str]
    boolean: list[str]


class FeaturesConfig(BaseModel):
    """Engineered features (created by `FeatureEngineer`)."""

    enabled: bool = False
    peak_months: list[str] = Field(default_factory=lambda: ["Nov", "Dec"])
    skewed_numeric: list[str] = Field(default_factory=list)
    other_numeric: list[str] = Field(default_factory=list)
    boolean: list[str] = Field(default_factory=list)


VARIANTS = ("with_pagevalues", "no_pagevalues")
Variant = Literal["with_pagevalues", "no_pagevalues"]


class CVConfig(BaseModel):
    n_splits: int = Field(5, ge=2, le=10)


class BusinessConfig(BaseModel):
    """Money assumptions used to pick the decision threshold."""

    value_per_buyer: float = Field(25.0, gt=0.0)
    cost_per_contact: float = Field(2.0, ge=0.0)


class DeploymentConfig(BaseModel):
    variant: Variant = "no_pagevalues"
    # "auto" = the model with the best cross-validated PR-AUC; or force one by name.
    model: Literal[
        "auto", "LogReg", "DecisionTree", "RandomForest", "XGBoost", "LightGBM", "CatBoost"
    ] = "auto"


class Settings(BaseModel):
    """All project settings, validated by pydantic."""

    paths: PathsConfig
    random_seed: int = 42
    test_size: float = Field(0.2, gt=0.0, lt=1.0)
    target: str
    threshold: float = Field(0.5, ge=0.0, le=1.0)
    columns: ColumnsConfig
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    cv: CVConfig = Field(default_factory=CVConfig)
    business: BusinessConfig = Field(default_factory=BusinessConfig)
    deployment: DeploymentConfig = Field(default_factory=DeploymentConfig)
    drop_columns: list[str] = Field(default_factory=list)

    @property
    def data_path(self) -> Path:
        return PROJECT_ROOT / self.paths.data

    @property
    def models_dir(self) -> Path:
        return PROJECT_ROOT / self.paths.models_dir

    def for_variant(self, variant: Variant) -> Settings:
        """Copy of the settings for one model variant (with or without PageValues)."""
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}. Choose one of {VARIANTS}.")
        copy = self.model_copy(deep=True)
        dropped = [c for c in self.drop_columns if c != "PageValues"]
        copy.drop_columns = dropped + (["PageValues"] if variant == "no_pagevalues" else [])
        return copy

    def model_path(self, variant: Variant) -> Path:
        """Where the fitted pipeline of a variant is saved."""
        return self.models_dir / f"{variant}_model.joblib"

    @property
    def deployed_model_path(self) -> Path:
        return self.model_path(self.deployment.variant)

    @property
    def feature_columns(self) -> list[str]:
        """All input columns the model uses (after dropping `drop_columns`)."""
        cols = self.columns
        all_cols = cols.skewed_numeric + cols.other_numeric + cols.categorical + cols.boolean
        return [c for c in all_cols if c not in self.drop_columns]


@lru_cache(maxsize=1)
def get_settings(config_path: Path | None = None) -> Settings:
    """Load and cache the settings. Raises a clear error if the file is missing."""
    path = Path(config_path) if config_path else CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Settings(**raw)
