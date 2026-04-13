# Production ML Platform with Full Observability

End-to-end machine learning platform for churn prediction, featuring automated drift detection,
file-based alerting, model retraining triggers, and a full Prometheus + Grafana observability stack —
all runnable locally with a single `docker compose up`.

---

## Architecture

```
                        ┌───────────────────────────────────────────────────────────────┐
                        │                   ML Platform Stack                         │
                        └───────────────────────────────────────────────────────────────┘

  ┌──────────────┐      ┌──────────────┐      ┌──────────────┐      ┌──────────────┐
  │   Training   │      │    MLflow    │      │   FastAPI    │      │  Prometheus  │
  │              │─────>│   Registry   │─────>│  :8000       │─────>│  :9090       │
  │ train.py     │      │  :5000       │      │  /predict    │      │  (scrapes    │
  │ RandomForest │      │  Experiment  │      │  /health     │      │  /metrics)   │
  │ + MLflow log │      │  Tracking    │      │  /metrics    │      └──────┬───────┘
  └──────────────┘      └──────────────┘      └──────┬───────┘             │
                                                      │                     │
                                               Prediction logs       ┌──────v───────┐
                                                      │              │    Grafana   │
                                                      v              │  :3000       │
                                             ┌──────────────┐        │  Dashboards  │
                                             │  Monitoring  │        │  Drift/API/  │
                                             │  Scheduler   │        │  Model perf  │
                                             │  (APScheduler│        └──────────────┘
                                             │   hourly)    │
                                             └──────┬───────┘
                                                    │
                              ┌─────────────────────┼─────────────────────┐
                              │                     │                     │
                              v                     v                     v
                     ┌──────────────┐      ┌──────────────┐      ┌──────────────┐
                     │    Drift     │      │    Alert     │      │  Auto-Retrain│
                     │  Detector    │      │   Manager    │      │   Trigger    │
                     │  KS test     │      │  logs/       │      │  retraining/ │
                     │  PSI scores  │      │  alerts.log  │      │  trigger.py  │
                     └──────────────┘      └──────────────┘      └──────┬───────┘
                                                                         │
                                                                         v
                                                                ┌──────────────┐
                                                                │ GitHub Actions│
                                                                │ .github/     │
                                                                │ workflows/   │
                                                                │ CI + retrain │
                                                                └──────────────┘
```

---

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Model Training** | Python 3.11, scikit-learn, pandas | RandomForest churn classifier |
| **Experiment Tracking** | MLflow 2.x | Param/metric logging, model registry |
| **Model Serving** | FastAPI, Uvicorn, Pydantic v2 | REST API with schema validation |
| **Drift Detection** | KS test + PSI (scipy, numpy) | Feature and prediction drift monitoring |
| **Alerting** | Python file-based logger | Structured alert log with severity routing |
| **Scheduling** | APScheduler | Embedded cron without external orchestrator |
| **Metrics** | prometheus_client | Request rate, latency, prediction counters |
| **Observability** | Prometheus + Grafana | Time-series metrics and dashboards |
| **Containerisation** | Docker, Docker Compose | Five-service local stack |
| **CI/CD** | GitHub Actions | Automated training, testing, deployment |

---

## Why This Is Production-Grade

- **Drift detection on a schedule** — APScheduler runs KS tests and PSI scoring every hour against a
  reference dataset; the monitoring container is independent of the serving API so a serving outage
  does not silence monitoring.

- **Structured alert pipeline** — `alert_manager.py` evaluates named rules (thresholds on PSI, AUC,
  latency, error rate) and writes severity-routed, timestamped alerts to `logs/alerts.log`. Slack and
  PagerDuty channels are wired and activate when environment variables are set.

- **Auto-retraining trigger** — `retraining/trigger.py` detects when PSI or model AUC crosses the
  configured threshold and fires a retraining job (local subprocess or GitHub Actions workflow
  dispatch), preventing silent model degradation.

- **Reproducible experiments** — Every training run logs hyperparameters, metrics, the model artifact,
  and its input schema to MLflow. The `champion` alias in the Model Registry makes rollback a
  one-liner.

- **Non-root, multi-stage Docker images** — Both `Dockerfile.api` and `Dockerfile.monitoring` use a
  builder stage to install dependencies and a slim runtime stage running as uid 1001 (`mlapp`),
  minimising image size and attack surface.

- **Healthchecks and graceful failure** — All five Compose services have healthchecks. The API falls
  back to loading `models/churn_model.pkl` if no versioned MLflow artifact is found. The drift
  detector logs a `FileNotFoundError` warning rather than crashing if prediction logs are missing.

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/your-org/ml-platform.git
cd ml-platform

# 2. Generate data and train the model (one-time setup)
pip install -r requirements.txt
python data/generate_data.py
python training/train.py

# 3. Start the full stack
docker compose up --build -d

# 4. Open dashboards
open http://localhost:3000   # Grafana  (admin / admin)
open http://localhost:5000   # MLflow
```

> **Windows:** replace `open` with `start`.

---

## Live Endpoints

| Service | URL | Credentials | Notes |
|---------|-----|-------------|-------|
| **FastAPI (serving)** | http://localhost:8000 | — | `/predict`, `/health`, `/metrics` |
| **FastAPI docs** | http://localhost:8000/docs | — | Interactive Swagger UI |
| **MLflow UI** | http://localhost:5000 | — | Experiments, runs, model registry |
| **Prometheus** | http://localhost:9090 | — | Metric browser, target status |
| **Grafana** | http://localhost:3000 | admin / admin | Pre-imported ML Platform dashboard |

### Sample prediction request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure_months": 3,
    "monthly_charges": 95.0,
    "total_charges": 285.0,
    "num_products": 1,
    "support_calls": 5,
    "late_payments": 3
  }'
```

```json
{
  "label": 1,
  "probability": 0.91,
  "model_version": "churn_model",
  "latency_ms": 38.2
}
```

---

## Project Structure

```
ml-platform/
├── data/
│   └── generate_data.py        # Synthetic churn dataset generator
├── training/
│   └── train.py                # Model training + MLflow logging
├── serving/
│   ├── main.py                 # FastAPI app with prometheus_client metrics
│   └── schemas.py              # Pydantic request/response schemas
├── monitoring/
│   ├── drift_detector.py       # KS test + PSI drift detection
│   ├── alert_manager.py        # Rule evaluation and alert routing
│   └── scheduler.py            # APScheduler jobs (hourly drift, daily freshness)
├── retraining/
│   └── trigger.py              # Auto-retraining on drift/degradation
├── dashboards/
│   └── grafana_dashboard.json  # Pre-built Grafana dashboard (12 panels)
├── prometheus/
│   └── prometheus.yml          # Scrape config (api:8000/metrics, 15s interval)
├── grafana/
│   └── provisioning/
│       └── datasources/
│           └── prometheus.yml  # Auto-provisioned Prometheus datasource
├── .github/
│   └── workflows/              # CI: test, train, deploy
├── Dockerfile.api              # Multi-stage, non-root, python:3.11-slim
├── Dockerfile.monitoring       # Multi-stage, non-root, python:3.11-slim
├── docker-compose.yml          # Five-service stack
└── requirements.txt            # Pinned dependencies
```

---

## Monitoring and Alerting

Drift reports are written to `reports/drift/` as timestamped JSON. Alerts are appended to
`logs/alerts.log`:

```
----------------------------------------------------------------------
[!] 2026-04-13 11:10:24 UTC
Rule:    HighFeatureDrift
Metric:  psi = 0.27  (threshold: 0.20)
Action:  Investigate feature pipeline for recent schema or distribution changes.
----------------------------------------------------------------------
```

Alert severity routing:

| Severity | Channels |
|----------|----------|
| INFO | Application log only |
| WARNING | Log + `logs/alerts.log` |
| CRITICAL | Log + `logs/alerts.log` + PagerDuty (when key set) |

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` | MLflow backend |
| `MODEL_DIR` | `models/` | Directory for model artifacts |
| `DECISION_THRESHOLD` | `0.5` | Churn classification cutoff |
| `DRIFT_CHECK_INTERVAL_MINUTES` | `60` | How often drift detection runs |
| `RETRAIN_PSI_THRESHOLD` | `0.20` | PSI above which retraining fires |
| `RETRAIN_AUC_THRESHOLD` | `0.72` | AUC below which retraining fires |
| `SLACK_WEBHOOK_URL` | — | Enable Slack alerts |
| `PAGERDUTY_ROUTING_KEY` | — | Enable PagerDuty alerts |
| `PUSHGATEWAY_URL` | — | Enable Prometheus PushGateway |
