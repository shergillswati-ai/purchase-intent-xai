"""FastAPI web service for the purchase-intent model (PRD 4.7).

Run it with:  uvicorn src.api.main:app --reload
Then open http://127.0.0.1:8000/docs for the automatic test page.

The model is loaded ONCE when the server starts, not on every request, so a prediction takes
a few milliseconds. All the real work is in `src/api/service.py`.
"""

from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request

from src.api.schemas import (
    BatchIn,
    BatchResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictResponse,
    SessionIn,
)
from src.api.service import DEFAULT_TOP_K, MAX_TOP_K, MissingFieldError, Scorer
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

DESCRIPTION = (
    "Scores a shopping session with the probability that it ends in a purchase, flags it at "
    "the business threshold, and explains the score with SHAP. "
    "Use `/predict` for one session and `/predict/batch` for many."
)


def create_app(scorer: Scorer | None = None) -> FastAPI:
    """Build the app. Tests pass a ready `scorer`; the real server loads the deployed model."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if scorer is None:
            logger.info("Loading the deployed model ...")
            app.state.scorer = Scorer.load()
        else:
            app.state.scorer = scorer
        info = app.state.scorer.info()
        logger.info("Ready: %s (%s)", info["model"], info["variant"])
        yield

    app = FastAPI(
        title="Purchase Intent API",
        version="1.0.0",
        description=DESCRIPTION,
        lifespan=lifespan,
    )

    def get_scorer(request: Request) -> Scorer:
        return request.app.state.scorer

    ScorerDep = Annotated[Scorer, Depends(get_scorer)]

    @app.get("/health", response_model=HealthResponse, tags=["service"])
    def health(scorer: ScorerDep) -> dict:
        """Is the service up and the model loaded?"""
        info = scorer.info()
        return {
            "status": "ok",
            "model_loaded": True,
            "model": info["model"],
            "variant": info["variant"],
            "threshold": info["threshold"],
        }

    @app.get("/model-info", response_model=ModelInfoResponse, tags=["service"])
    def model_info(scorer: ScorerDep) -> dict:
        """Which model is deployed, its threshold and how well it did on held-out data."""
        return scorer.info()

    @app.post("/predict", response_model=PredictResponse, tags=["prediction"])
    def predict(
        session: SessionIn,
        scorer: ScorerDep,
        explain: Annotated[bool, Query(description="Include the top SHAP reasons")] = True,
        top_k: Annotated[
            int, Query(ge=1, le=MAX_TOP_K, description="How many reasons")
        ] = DEFAULT_TOP_K,
    ) -> dict:
        """Purchase probability, decision and top reasons for ONE session."""
        try:
            result = scorer.score([session.model_dump()], top_k=top_k, explain=explain)[0]
        except MissingFieldError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return {
            **result,
            "model": scorer.info()["model"],
            "variant": scorer.bundle.variant,
            "explanation_unit": scorer.explanation_unit,
        }

    @app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"])
    def predict_batch(
        batch: BatchIn,
        scorer: ScorerDep,
        explain: Annotated[bool, Query(description="Include SHAP reasons (slower)")] = False,
        top_k: Annotated[
            int, Query(ge=1, le=MAX_TOP_K, description="How many reasons")
        ] = DEFAULT_TOP_K,
    ) -> dict:
        """Score many sessions at once. Results come back in the same order."""
        try:
            results = scorer.score(
                [s.model_dump() for s in batch.sessions], top_k=top_k, explain=explain
            )
        except MissingFieldError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return {
            "model": scorer.info()["model"],
            "variant": scorer.bundle.variant,
            "explanation_unit": scorer.explanation_unit,
            "count": len(results),
            "predictions": results,
        }

    return app


app = create_app()
