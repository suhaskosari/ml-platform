"""
serving/main.py
---------------
FastAPI model serving application.

PURPOSE:
    Exposes the trained ML model as a REST API with:
      - Single and batch prediction endpoints
      - Prometheus metrics instrumentation
      - Structured JSON logging for log aggregation (ELK / Loki)
      - Health and readiness probes for Kubernetes
      - Ground-truth feedback ingestion endpoint
      - OpenAPI docs auto-generated at /docs

WHAT TO IMPLEMENT / EXTEND:
    1. Model loading from MLflow model registry or S3
    2. Feature preprocessing (ensure parity with training pipeline)
    3. Prometheus metrics: request counter, latency histogram, prediction dist.
    4. Auth middleware (API key header or JWT Bearer token)
    5. Rate limiting (slowapi or nginx upstream config)
    6. Request/response logging to a database for drift monitoring
    7. A/B testing header routing (model version selection per request)
    8. Graceful shutdown with SIGTERM handler

RUN LOCALLY:
    uvicorn serving.main:app --host 0.0.0.0 --port 8000 --reload

DEPENDENCIES:
    fastapi, uvicorn[standard], pydantic>=2, joblib, prometheus-client,
    structlog (or python-json-logger)
"""

import os
import time
import json
import logging
import joblib
import numpy as np
import pandas as pd
from contextlib import asynccontextmanager
from pathlib import Path
from datetime import datetime

from fastapi import FastAPI, HTTPException, Request, Header
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST,
)
from starlette.responses import Response

from serving.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelStatus,
    FeedbackRequest,
    FeedbackResponse,
)

# ---------------------------------------------------------------------------
# Logging — emit structured JSON for log aggregation pipelines
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='{"time": "%(asctime)s", "level": "%(levelname)s", "msg": "%(message)s"}',
)
logger = logging.getLogger("ml-serving")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
MODEL_VERSION = os.getenv("MODEL_VERSION", "latest")
DECISION_THRESHOLD = float(os.getenv("DECISION_THRESHOLD", "0.5"))
API_KEY = os.getenv("API_KEY", "")  # empty = no auth (dev mode)

# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------
REQUEST_COUNT = Counter(
    "ml_api_requests_total",
    "Total prediction requests",
    ["endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "ml_api_request_latency_seconds",
    "Prediction request latency",
    ["endpoint"],
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5],
)
PREDICTION_DISTRIBUTION = Counter(
    "ml_predictions_total",
    "Predictions by class label",
    ["label"],
)
MODEL_LOAD_STATUS = Gauge(
    "ml_model_loaded",
    "1 if model is loaded, 0 otherwise",
)

# ---------------------------------------------------------------------------
# Application state (loaded at startup)
# ---------------------------------------------------------------------------
app_state: dict = {
    "model": None,
    "model_version": None,
    "model_status": ModelStatus.LOADING,
    "start_time": None,
    "prediction_log": [],  # in-memory log — replace with DB / message queue
}


def load_model_artifact(version: str) -> tuple:
    """
    Load model from local disk or MLflow model registry.

    Supports two artifact layouts:
      Flat:      models/churn_model.pkl          (saved by training/train.py)
      Versioned: models/<version>/model.joblib   (saved by legacy train pipeline)

    TODO: Replace with MLflow registry lookup:
        import mlflow
        uri = f"models:/churn-model@champion"
        return mlflow.sklearn.load_model(uri), "champion"
    """
    if version == "latest":
        # 1. Try versioned subdirectory layout first
        candidates = sorted(
            MODEL_DIR.glob("*/model.joblib"),
            key=lambda p: p.stat().st_mtime,
        )
        if candidates:
            model_path = candidates[-1]
            resolved_version = model_path.parent.name
        else:
            # 2. Fall back to flat churn_model.pkl (written by training/train.py)
            flat_path = MODEL_DIR / "churn_model.pkl"
            if flat_path.exists():
                model_path = flat_path
                resolved_version = "churn_model"
            else:
                raise FileNotFoundError(
                    f"No model artifacts found in {MODEL_DIR}. "
                    "Run: python training/train.py"
                )
    else:
        model_path = MODEL_DIR / version / "model.joblib"
        resolved_version = version

    model = joblib.load(model_path)
    logger.info(f"Model loaded from {model_path} (version={resolved_version})")
    return model, resolved_version


# ---------------------------------------------------------------------------
# Lifespan — runs on startup / shutdown
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model on startup; clean up on shutdown."""
    app_state["start_time"] = time.time()
    try:
        model, version = load_model_artifact(MODEL_VERSION)
        app_state["model"] = model
        app_state["model_version"] = version
        app_state["model_status"] = ModelStatus.LOADED
        MODEL_LOAD_STATUS.set(1)
        logger.info(f"Startup complete — model version: {version}")
    except Exception as exc:
        app_state["model_status"] = ModelStatus.FAILED
        MODEL_LOAD_STATUS.set(0)
        logger.error(f"Model loading failed: {exc}")
        # Don't re-raise — let the app start so /health can report the failure

    yield  # ← application runs here

    logger.info("Shutdown: releasing model resources")
    app_state["model"] = None
    MODEL_LOAD_STATUS.set(0)


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="ML Platform Serving API",
    description="Production ML model inference service with observability.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — tighten allow_origins in production to your frontend domains
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Middleware — per-request timing and auth
# ---------------------------------------------------------------------------
@app.middleware("http")
async def timing_and_auth_middleware(request: Request, call_next):
    # API key check (skip if API_KEY env var is not set)
    if API_KEY and request.url.path not in ("/health", "/ready", "/metrics"):
        provided_key = request.headers.get("X-API-Key", "")
        if provided_key != API_KEY:
            return JSONResponse(status_code=401, content={"detail": "Invalid API key"})

    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def run_inference(features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Run model inference and return (probabilities, labels).

    This is the single place where the model is called — keeps prediction
    logic easy to mock in tests and easy to swap out.
    """
    model = app_state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    probs = model.predict_proba(features)[:, 1]
    labels = (probs >= DECISION_THRESHOLD).astype(int)
    return probs, labels


def request_to_dataframe(req: PredictionRequest) -> pd.DataFrame:
    """Convert a single PredictionRequest to a 1-row DataFrame.

    Column names must match FEATURE_COLUMNS in training/train.py exactly.
    """
    return pd.DataFrame([{
        "tenure_months": req.tenure_months,
        "monthly_charges": req.monthly_charges,
        "total_charges": req.total_charges,
        "num_products": req.num_products,
        "support_calls": req.support_calls,
        "late_payments": req.late_payments,
    }])


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health():
    """
    Liveness probe — always returns 200 if the process is alive.
    Kubernetes restarts the pod if this fails.
    """
    return HealthResponse(
        status="ok",
        model_status=app_state["model_status"],
        model_version=app_state["model_version"] or "unknown",
        uptime_seconds=time.time() - (app_state["start_time"] or time.time()),
    )


@app.get("/ready", tags=["ops"])
async def readiness():
    """
    Readiness probe — returns 200 only when the model is fully loaded.
    Kubernetes stops routing traffic to the pod until this passes.
    """
    if app_state["model_status"] != ModelStatus.LOADED:
        raise HTTPException(status_code=503, detail="Model not ready")
    return {"status": "ready"}


@app.get("/metrics", tags=["ops"])
async def prometheus_metrics():
    """Expose Prometheus metrics for scraping by a Prometheus server."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
async def predict(body: PredictionRequest):
    """
    Single-record prediction endpoint.

    Accepts one feature record, returns predicted label + probability.
    """
    endpoint = "predict"
    start = time.perf_counter()

    try:
        features = request_to_dataframe(body)
        probs, labels = run_inference(features)

        latency_ms = (time.perf_counter() - start) * 1000
        label = int(labels[0])
        probability = float(probs[0])

        # Prometheus instrumentation
        REQUEST_COUNT.labels(endpoint=endpoint, status="success").inc()
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(latency_ms / 1000)
        PREDICTION_DISTRIBUTION.labels(label=str(label)).inc()

        # Log prediction for drift monitoring
        # TODO: push to Kafka / Kinesis / database instead of in-memory list
        app_state["prediction_log"].append({
            "request_id": body.request_id,
            "timestamp": datetime.utcnow().isoformat(),
            "features": features.iloc[0].to_dict(),
            "label": label,
            "probability": probability,
        })

        return PredictionResponse(
            request_id=body.request_id,
            label=label,
            probability=probability,
            model_version=app_state["model_version"],
            latency_ms=latency_ms,
        )

    except HTTPException:
        REQUEST_COUNT.labels(endpoint=endpoint, status="error").inc()
        raise
    except Exception as exc:
        REQUEST_COUNT.labels(endpoint=endpoint, status="error").inc()
        logger.error(f"Prediction error: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal inference error")


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["inference"])
async def predict_batch(body: BatchPredictionRequest):
    """
    Batch prediction endpoint — more efficient for bulk scoring.
    """
    start = time.perf_counter()

    features = pd.concat(
        [request_to_dataframe(r) for r in body.records],
        ignore_index=True,
    )
    probs, labels = run_inference(features)

    predictions = [
        PredictionResponse(
            request_id=req.request_id,
            label=int(lbl),
            probability=float(prob),
            model_version=app_state["model_version"],
        )
        for req, lbl, prob in zip(body.records, labels, probs)
    ]

    total_latency = (time.perf_counter() - start) * 1000
    REQUEST_LATENCY.labels(endpoint="predict_batch").observe(total_latency / 1000)

    return BatchPredictionResponse(predictions=predictions, total_latency_ms=total_latency)


@app.post("/feedback", response_model=FeedbackResponse, tags=["feedback"])
async def feedback(body: FeedbackRequest):
    """
    Accept ground-truth label feedback for a previous prediction.

    TODO: Persist to PostgreSQL / BigQuery / S3 for retraining pipelines.
    TODO: Update online accuracy metrics and publish to Prometheus.
    """
    logger.info(
        f"Feedback received: request_id={body.request_id} "
        f"true_label={body.true_label} source={body.feedback_source}"
    )
    # Placeholder — add real persistence here
    return FeedbackResponse(accepted=True, message="Feedback recorded.")


@app.get("/model/info", tags=["model"])
async def model_info():
    """Return metadata about the currently loaded model."""
    version = app_state["model_version"]
    if version:
        metadata_path = MODEL_DIR / version / "metadata.json"
        if metadata_path.exists():
            return json.loads(metadata_path.read_text())
    return {"model_version": version, "status": app_state["model_status"]}
