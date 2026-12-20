"""Load the saved baseline and score one example session.

Run from the project root (after train_baseline):
    python -m src.models.predict_baseline
"""

from __future__ import annotations

import joblib
import pandas as pd

from src.config.settings import get_settings
from src.models.train_baseline import ARTIFACT_NAME
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

EXAMPLE_SESSION: dict[str, object] = {
    "Administrative": 1,
    "Administrative_Duration": 14.65,
    "Informational": 0,
    "Informational_Duration": 0.0,
    "ProductRelated": 19,
    "ProductRelated_Duration": 283.88,
    "BounceRates": 0.008,
    "ExitRates": 0.042,
    "PageValues": 68.5,
    "SpecialDay": 0.0,
    "Month": "June",
    "OperatingSystems": 1,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 1,
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}


def predict_session(session: dict[str, object]) -> float:
    """Return the purchase probability of one session using the saved pipeline."""
    settings = get_settings()
    path = settings.models_dir / ARTIFACT_NAME
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.models.train_baseline` first."
        )
    pipe = joblib.load(path)
    row = pd.DataFrame([session])[settings.feature_columns]
    return float(pipe.predict_proba(row)[0, 1])


if __name__ == "__main__":
    p = predict_session(EXAMPLE_SESSION)
    logger.info("Purchase probability for the example session: %.1f%%", p * 100)
