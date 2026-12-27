"""Request and response shapes of the API (PRD 4.7).

These are plain pydantic models. FastAPI uses them to check every incoming request, to build
the example in the `/docs` page, and to shape every response. A bad request (a rate above 1,
a made-up month, a missing field) is refused with a clear 422 message BEFORE it reaches the model.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Only categories the model has seen in training are accepted. An unknown month would be
# silently scored as "no month at all", which is a wrong answer, so it is refused instead.
Month = Literal["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VisitorType = Literal["Returning_Visitor", "New_Visitor", "Other"]

MAX_BATCH = 500

EXAMPLE_SESSION = {
    "Administrative": 2,
    "Administrative_Duration": 40.0,
    "Informational": 0,
    "Informational_Duration": 0.0,
    "ProductRelated": 25,
    "ProductRelated_Duration": 900.0,
    "BounceRates": 0.01,
    "ExitRates": 0.03,
    "SpecialDay": 0.0,
    "Month": "Nov",
    "OperatingSystems": 2,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 2,
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}


class SessionIn(BaseModel):
    """One shopping session, exactly as the website would report it."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE_SESSION]})

    Administrative: int = Field(ge=0, le=1000, description="Account/admin pages viewed")
    Administrative_Duration: float = Field(ge=0, description="Seconds on admin pages")
    Informational: int = Field(ge=0, le=1000, description="Info pages viewed")
    Informational_Duration: float = Field(ge=0, description="Seconds on info pages")
    ProductRelated: int = Field(ge=0, le=10000, description="Product pages viewed")
    ProductRelated_Duration: float = Field(ge=0, description="Seconds on product pages")
    BounceRates: float = Field(ge=0, le=1, description="Bounce rate of the visited pages (0-1)")
    ExitRates: float = Field(ge=0, le=1, description="Exit rate of the visited pages (0-1)")
    PageValues: float | None = Field(
        default=None,
        ge=0,
        description="Only needed for the with_pagevalues model. Ignored by the default model.",
    )
    SpecialDay: float = Field(ge=0, le=1, description="Closeness to a special day (0-1)")
    Month: Month
    OperatingSystems: int = Field(ge=1, description="Operating system ID")
    Browser: int = Field(ge=1, description="Browser ID")
    Region: int = Field(ge=1, description="Region ID")
    TrafficType: int = Field(ge=1, description="Traffic source ID")
    VisitorType: VisitorType
    Weekend: bool


class BatchIn(BaseModel):
    """Many sessions in one request."""

    model_config = ConfigDict(extra="forbid")

    sessions: list[SessionIn] = Field(min_length=1, max_length=MAX_BATCH)


class Reason(BaseModel):
    """One feature and how it moved this session's score."""

    feature: str
    value: float | int | bool | str | None = Field(description="The session's value")
    shap_value: float = Field(description="Push on the model score (see explanation_unit)")
    effect: Literal["raises", "lowers"]
    text: str


class Prediction(BaseModel):
    purchase_probability: float = Field(ge=0, le=1)
    threshold: float = Field(description="Sessions at or above this probability are flagged")
    flagged: bool = Field(description="True = likely buyer, worth acting on")
    decision: str
    reasons: list[Reason] | None = Field(default=None, description="Top reasons (SHAP)")


class PredictResponse(Prediction):
    model: str
    variant: str
    explanation_unit: str


class BatchResponse(BaseModel):
    model: str
    variant: str
    explanation_unit: str
    count: int
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    model: str
    variant: str
    threshold: float


class ModelInfoResponse(BaseModel):
    model: str
    variant: str
    uses_page_values: bool
    threshold: float
    business: dict[str, float]
    cv_pr_auc: float | None
    holdout: dict[str, float]
    input_columns: list[str]
    trained_at_utc: str | None
