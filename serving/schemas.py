"""
serving/schemas.py
------------------
Pydantic request / response schemas for the model serving API.

PURPOSE:
    Defines strongly-typed, self-documenting data contracts for every API
    endpoint. Pydantic v2 performs automatic validation, coercion, and
    generates OpenAPI / JSON Schema docs at /docs and /redoc.

WHAT TO IMPLEMENT HERE:
    1. PredictionRequest  — input feature schema (one or batch)
    2. PredictionResponse — probability + label + metadata
    3. HealthResponse     — liveness / readiness probe payload
    4. FeedbackRequest    — ground-truth label upload (for online learning)
    5. Custom validators  — domain-specific range / enum checks
    6. Config class       — JSON serialisation settings

DEPENDENCIES:
    pydantic>=2.0
"""

from __future__ import annotations

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Input schemas — churn prediction model
# ---------------------------------------------------------------------------

class PredictionRequest(BaseModel):
    """
    Single-record churn prediction request.

    Field names exactly match the columns the RandomForestClassifier was
    trained on in training/train.py (FEATURE_COLUMNS list).
    """

    tenure_months: int = Field(
        ...,
        ge=1,
        le=72,
        description="How long the customer has been active (months).",
        examples=[12],
    )
    monthly_charges: float = Field(
        ...,
        ge=0.0,
        le=500.0,
        description="Current monthly bill in USD.",
        examples=[89.50],
    )
    total_charges: float = Field(
        ...,
        ge=0.0,
        description="Cumulative charges to date in USD.",
        examples=[1074.0],
    )
    num_products: int = Field(
        ...,
        ge=1,
        le=10,
        description="Number of products/services the customer subscribes to.",
        examples=[2],
    )
    support_calls: int = Field(
        ...,
        ge=0,
        le=50,
        description="Number of support contacts in the last 12 months.",
        examples=[7],
    )
    late_payments: int = Field(
        ...,
        ge=0,
        le=20,
        description="Number of late payments in the last 12 months.",
        examples=[4],
    )

    # Optional tracing metadata — not passed to the model
    request_id: Optional[str] = Field(
        default=None,
        description="Caller-provided idempotency / trace ID.",
        examples=["req-001"],
    )

    @field_validator("monthly_charges", "total_charges")
    @classmethod
    def check_finite(cls, v: float) -> float:
        if v != v or v == float("inf"):
            raise ValueError("Value must be a finite number.")
        return v

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "tenure_months": 12,
                    "monthly_charges": 89.50,
                    "total_charges": 1074.0,
                    "num_products": 2,
                    "support_calls": 7,
                    "late_payments": 4,
                    "request_id": "req-001",
                }
            ]
        }
    }


class BatchPredictionRequest(BaseModel):
    """
    Batch prediction request — wraps a list of individual records.

    Limit batch size to avoid memory spikes in the serving container.
    """
    records: list[PredictionRequest] = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="List of prediction request records (max 1000).",
    )


# ---------------------------------------------------------------------------
# Output schemas
# ---------------------------------------------------------------------------

class PredictionResponse(BaseModel):
    """Single prediction result."""

    request_id: Optional[str] = Field(
        default=None,
        description="Echoed back from the request for correlation.",
    )
    label: int = Field(
        ...,
        description="Hard classification result at the configured threshold (0 or 1).",
    )
    probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model's estimated probability of the positive class.",
    )
    model_version: str = Field(
        ...,
        description="Version tag of the model that produced this prediction.",
    )
    latency_ms: Optional[float] = Field(
        default=None,
        description="Server-side inference latency in milliseconds.",
    )


class BatchPredictionResponse(BaseModel):
    """Batch prediction result."""
    predictions: list[PredictionResponse]
    total_latency_ms: Optional[float] = None


# ---------------------------------------------------------------------------
# Health / readiness schemas
# ---------------------------------------------------------------------------

class ModelStatus(str, Enum):
    LOADED = "loaded"
    LOADING = "loading"
    FAILED = "failed"


class HealthResponse(BaseModel):
    """
    Response for GET /health (liveness) and GET /ready (readiness).

    Kubernetes probes use these endpoints:
        livenessProbe:  GET /health  — is the process alive?
        readinessProbe: GET /ready   — is the model loaded and ready?
    """
    status: str = Field(..., examples=["ok"])
    model_status: ModelStatus
    model_version: str
    uptime_seconds: float


# ---------------------------------------------------------------------------
# Feedback / ground-truth upload schema
# ---------------------------------------------------------------------------

class FeedbackRequest(BaseModel):
    """
    Ground-truth label feedback for a previous prediction.

    Used to:
      - Build labelled datasets for retraining
      - Compute online accuracy metrics
      - Detect systematic prediction errors

    TODO: Persist feedback records to a database or data lake so the
    retraining pipeline can use them automatically.
    """
    request_id: str = Field(
        ...,
        description="The request_id from the original PredictionResponse.",
    )
    true_label: int = Field(
        ...,
        ge=0,
        le=1,
        description="Actual observed outcome (0 or 1).",
    )
    feedback_source: Optional[str] = Field(
        default=None,
        description="Who / what provided this label (e.g., 'human_review', 'downstream_event').",
    )


class FeedbackResponse(BaseModel):
    accepted: bool
    message: str
