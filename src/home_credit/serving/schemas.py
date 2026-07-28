"""Request and response contracts for the prediction API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Decision = Literal["approve", "review", "decline"]


class PredictionRequest(BaseModel):
    """Score one applicant by id.

    The ~625 modelling features are aggregates over the applicant's credit
    history, so they are looked up from the feature store rather than sent in
    the payload.
    """

    sk_id_curr: int = Field(..., description="Applicant identifier (SK_ID_CURR)", examples=[100001])
    explain: bool | None = Field(
        None, description="Return the top contributing features. Defaults to the server setting."
    )


class BatchPredictionRequest(BaseModel):
    sk_id_curr: list[int] = Field(
        ..., min_length=1, description="Applicant identifiers", examples=[[100001, 100005]]
    )
    explain: bool | None = None


class FeatureContribution(BaseModel):
    """One feature's SHAP contribution to this applicant's score."""

    feature: str
    value: float | str | None
    contribution: float = Field(
        ..., description="Signed SHAP value; positive pushes the score toward default."
    )


class PredictionResponse(BaseModel):
    sk_id_curr: int
    probability: float = Field(..., ge=0, le=1, description="Calibrated probability of default")
    score: float = Field(..., description="Raw fold-averaged model score, for ranking")
    decision: Decision
    decline_threshold: float
    review_threshold: float
    model_version: str
    top_features: list[FeatureContribution] | None = None


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    count: int


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    model_loaded: bool
    feature_store_loaded: bool
    model_version: str | None = None
    feature_rows: int | None = None
    detail: str | None = None


class ErrorResponse(BaseModel):
    detail: str
