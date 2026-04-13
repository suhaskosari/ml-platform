"""
monitoring/alert_manager.py
----------------------------
Alert routing and notification manager for the ML platform.

PURPOSE:
    Evaluates drift reports and model performance metrics against configurable
    thresholds, then routes alerts to the appropriate channels. Currently uses
    a file-based alert logger (logs/alerts.log) as the primary notification
    channel. The interface is designed so Slack, PagerDuty, or email can be
    swapped in by replacing write_alert_log() with the desired sender and
    updating SEVERITY_ROUTING.

CHANNEL ROUTING (current):
    INFO     -> file log only
    WARNING  -> file log  (swap AlertChannel.FILE -> AlertChannel.SLACK later)
    CRITICAL -> file log + PagerDuty

SWAPPING IN SLACK LATER:
    1. Set SLACK_WEBHOOK_URL env var
    2. In SEVERITY_ROUTING replace AlertChannel.FILE with AlertChannel.SLACK
    3. send_slack() is already implemented below — just uncomment the call
       in evaluate_and_fire()

DEPENDENCIES:
    requests (PagerDuty), python-dotenv
"""

import os
import json
import logging
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass, asdict
from pathlib import Path
from enum import Enum
from typing import Optional

import requests  # for PagerDuty API calls

logger = logging.getLogger("alert_manager")

# ---------------------------------------------------------------------------
# Configuration — all secrets from environment variables, never hardcoded
# ---------------------------------------------------------------------------
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL", "")
PAGERDUTY_ROUTING_KEY = os.getenv("PAGERDUTY_ROUTING_KEY", "")
PAGERDUTY_API_URL = "https://events.pagerduty.com/v2/enqueue"
ALERT_HISTORY_PATH = Path(os.getenv("ALERT_HISTORY_PATH", "logs/alert_history.jsonl"))
ALERT_LOG_PATH = Path(os.getenv("ALERT_LOG_PATH", "logs/alerts.log"))

# How long to suppress duplicate alerts for the same issue
DEDUP_WINDOW_MINUTES = int(os.getenv("ALERT_DEDUP_WINDOW_MINUTES", "60"))

# Recommended action per rule name — written into the log file
RECOMMENDED_ACTIONS: dict[str, str] = {
    "HighFeatureDrift":       "Investigate feature pipeline for schema or distribution changes. "
                              "Compare recent ingestion batches against the reference window.",
    "SevereFeatureDrift":     "Trigger immediate model retraining. "
                              "Run: python retraining/trigger.py --reason drift --method github_actions",
    "LowModelAUC":            "Review recent labelled feedback. Check for label leakage or upstream "
                              "data quality issues. Consider retraining if degradation persists 24h.",
    "CriticalModelAUC":       "Rollback to previous champion model version immediately. "
                              "Investigate root cause before re-deploying.",
    "HighPredictionLatency":  "Check serving pod CPU/memory. Review batch size for /predict/batch "
                              "calls. Consider horizontal scaling or caching frequent inputs.",
    "HighErrorRate":          "Check API error logs (logs/uvicorn.log). Verify model artifact "
                              "integrity and feature schema matches the deployed model.",
}


# ---------------------------------------------------------------------------
# Alert severity and channel routing
# ---------------------------------------------------------------------------
class AlertSeverity(str, Enum):
    INFO = "info"         # Informational — log only
    WARNING = "warning"   # Degraded performance — Slack notification
    CRITICAL = "critical" # Model failure / severe drift — PagerDuty + Slack


class AlertChannel(str, Enum):
    LOG = "log"           # file-based alert log (logs/alerts.log)
    FILE = "file"         # alias for LOG — used in routing table for clarity
    SLACK = "slack"       # swap FILE -> SLACK when webhook is configured
    PAGERDUTY = "pagerduty"


# Route severity → channels
# To enable Slack: replace AlertChannel.FILE with AlertChannel.SLACK
SEVERITY_ROUTING: dict[AlertSeverity, list[AlertChannel]] = {
    AlertSeverity.INFO:     [AlertChannel.LOG],
    AlertSeverity.WARNING:  [AlertChannel.LOG, AlertChannel.FILE],
    AlertSeverity.CRITICAL: [AlertChannel.LOG, AlertChannel.FILE, AlertChannel.PAGERDUTY],
}


# ---------------------------------------------------------------------------
# Alert rule definitions
# ---------------------------------------------------------------------------
@dataclass
class AlertRule:
    """Defines when an alert fires and at what severity."""
    name: str
    description: str
    metric: str
    threshold: float
    comparison: str      # "greater_than" | "less_than"
    severity: AlertSeverity
    dedup_key: str       # unique key for deduplication


# Define your alert rules here — adjust thresholds to your SLAs
ALERT_RULES: list[AlertRule] = [
    AlertRule(
        name="HighFeatureDrift",
        description="PSI drift score exceeds warning threshold",
        metric="psi",
        threshold=0.10,
        comparison="greater_than",
        severity=AlertSeverity.WARNING,
        dedup_key="feature_drift_warning",
    ),
    AlertRule(
        name="SevereFeatureDrift",
        description="PSI drift score exceeds critical threshold — retraining required",
        metric="psi",
        threshold=0.25,
        comparison="greater_than",
        severity=AlertSeverity.CRITICAL,
        dedup_key="feature_drift_critical",
    ),
    AlertRule(
        name="LowModelAUC",
        description="Model AUC dropped below acceptable threshold",
        metric="roc_auc",
        threshold=0.75,
        comparison="less_than",
        severity=AlertSeverity.WARNING,
        dedup_key="model_auc_warning",
    ),
    AlertRule(
        name="CriticalModelAUC",
        description="Model AUC critically degraded — immediate action required",
        metric="roc_auc",
        threshold=0.65,
        comparison="less_than",
        severity=AlertSeverity.CRITICAL,
        dedup_key="model_auc_critical",
    ),
    AlertRule(
        name="HighPredictionLatency",
        description="P99 prediction latency exceeds SLA (500ms)",
        metric="latency_p99_ms",
        threshold=500.0,
        comparison="greater_than",
        severity=AlertSeverity.WARNING,
        dedup_key="latency_warning",
    ),
    AlertRule(
        name="HighErrorRate",
        description="API error rate exceeds 5%",
        metric="error_rate_pct",
        threshold=5.0,
        comparison="greater_than",
        severity=AlertSeverity.CRITICAL,
        dedup_key="api_error_rate_critical",
    ),
]


# ---------------------------------------------------------------------------
# Fired alert record
# ---------------------------------------------------------------------------
@dataclass
class FiredAlert:
    rule_name: str
    severity: AlertSeverity
    metric: str
    metric_value: float
    threshold: float
    message: str
    fired_at: str
    channels: list[str]
    suppressed: bool = False
    dedup_key: str = ""


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------
def load_recent_alerts(window_minutes: int = DEDUP_WINDOW_MINUTES) -> dict[str, datetime]:
    """
    Return a dict of {dedup_key: last_fired_at} for alerts fired within the window.
    Used to suppress duplicate notifications.
    """
    recent: dict[str, datetime] = {}
    if not ALERT_HISTORY_PATH.exists():
        return recent

    cutoff = datetime.now(timezone.utc) - timedelta(minutes=window_minutes)
    with open(ALERT_HISTORY_PATH) as f:
        for line in f:
            try:
                record = json.loads(line.strip())
                fired_at = datetime.fromisoformat(record["fired_at"]).replace(tzinfo=timezone.utc)
                if fired_at >= cutoff and not record.get("suppressed"):
                    recent[record["dedup_key"]] = fired_at
            except (json.JSONDecodeError, KeyError):
                continue
    return recent


def is_suppressed(dedup_key: str, recent_alerts: dict[str, datetime]) -> bool:
    """Return True if this alert was already fired within the dedup window."""
    return dedup_key in recent_alerts


def persist_alert(alert: FiredAlert) -> None:
    """Append fired alert to the JSONL history file."""
    ALERT_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(ALERT_HISTORY_PATH, "a") as f:
        f.write(json.dumps(asdict(alert)) + "\n")


# ---------------------------------------------------------------------------
# Notification senders
# ---------------------------------------------------------------------------
def write_alert_log(
    alert: "FiredAlert",
    drifted_features: list[str],
    drift_scores: dict[str, float],
) -> bool:
    """
    Write a structured alert entry to logs/alerts.log.

    Each entry is a human-readable block separated by a dashed rule, containing:
      - Timestamp and severity
      - Rule name and metric value vs threshold
      - List of drifted features and their PSI scores
      - Recommended remediation action

    Returns True on success, False on write failure.

    To swap in Slack later:
        Replace this call in evaluate_and_fire() with send_slack(),
        and change AlertChannel.FILE -> AlertChannel.SLACK in SEVERITY_ROUTING.
    """
    ALERT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    severity_icons = {
        AlertSeverity.INFO:     "[INFO    ]",
        AlertSeverity.WARNING:  "[WARNING ]",
        AlertSeverity.CRITICAL: "[CRITICAL]",
    }
    icon = severity_icons.get(alert.severity, "[UNKNOWN ]")

    # Build the drifted features block
    if drifted_features and drift_scores:
        feature_lines = "\n".join(
            f"    - {feat}: PSI={drift_scores.get(feat, 'N/A')}"
            for feat in drifted_features
        )
    elif drifted_features:
        feature_lines = "\n".join(f"    - {feat}" for feat in drifted_features)
    else:
        feature_lines = "    (none — metric threshold breach, not feature drift)"

    action = RECOMMENDED_ACTIONS.get(
        alert.rule_name,
        "Review monitoring dashboard and recent data pipeline logs.",
    )

    entry = (
        f"\n{'─' * 70}\n"
        f"{icon} {alert.fired_at}\n"
        f"Rule      : {alert.rule_name}\n"
        f"Metric    : {alert.metric} = {alert.metric_value:.4f}  "
        f"(threshold = {alert.threshold})\n"
        f"Message   : {alert.message}\n"
        f"Drifted features:\n{feature_lines}\n"
        f"Action    : {action}\n"
    )

    try:
        with open(ALERT_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(entry)
        print(f"[AlertLog] Alert written -> {ALERT_LOG_PATH}  ({alert.severity.upper()}: {alert.rule_name})")
        return True
    except OSError as exc:
        logger.error(f"[AlertLog] Failed to write alert log: {exc}")
        return False


def send_slack(message: str, severity: AlertSeverity) -> bool:
    """
    Send a Slack notification via Incoming Webhook.
    Currently unused — write_alert_log() is the active FILE channel sender.
    Enable by setting SLACK_WEBHOOK_URL and updating SEVERITY_ROUTING.
    """
    if not SLACK_WEBHOOK_URL:
        logger.warning("[Slack] SLACK_WEBHOOK_URL not configured — skipping")
        return False

    colour_map = {
        AlertSeverity.INFO: "#36a64f",
        AlertSeverity.WARNING: "#ffcc00",
        AlertSeverity.CRITICAL: "#ff0000",
    }
    payload = {
        "attachments": [{
            "color": colour_map.get(severity, "#888888"),
            "title": f"ML Platform Alert [{severity.upper()}]",
            "text": message,
            "footer": "ml-platform monitoring",
            "ts": datetime.now(timezone.utc).timestamp(),
        }]
    }
    try:
        resp = requests.post(SLACK_WEBHOOK_URL, json=payload, timeout=10)
        resp.raise_for_status()
        logger.info(f"[Slack] Alert sent: {severity}")
        return True
    except requests.RequestException as exc:
        logger.error(f"[Slack] Failed to send alert: {exc}")
        return False


def send_pagerduty(
    rule_name: str,
    message: str,
    dedup_key: str,
    severity: AlertSeverity,
) -> bool:
    """
    Trigger a PagerDuty incident via Events API v2.

    Set PAGERDUTY_ROUTING_KEY in your .env file.
    Uses dedup_key to group related events into a single incident.

    TODO: Implement resolve_pagerduty() to auto-resolve when drift clears.
    """
    if not PAGERDUTY_ROUTING_KEY:
        logger.warning("[PagerDuty] PAGERDUTY_ROUTING_KEY not configured — skipping")
        return False

    pd_severity_map = {
        AlertSeverity.WARNING: "warning",
        AlertSeverity.CRITICAL: "critical",
        AlertSeverity.INFO: "info",
    }

    payload = {
        "routing_key": PAGERDUTY_ROUTING_KEY,
        "event_action": "trigger",
        "dedup_key": dedup_key,
        "payload": {
            "summary": f"[ML Platform] {rule_name}: {message}",
            "severity": pd_severity_map.get(severity, "warning"),
            "source": "ml-platform-monitoring",
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "custom_details": {"alert_name": rule_name},
        },
    }

    try:
        resp = requests.post(PAGERDUTY_API_URL, json=payload, timeout=10)
        resp.raise_for_status()
        logger.info(f"[PagerDuty] Incident triggered: {rule_name} ({dedup_key})")
        return True
    except requests.RequestException as exc:
        logger.error(f"[PagerDuty] Failed to trigger incident: {exc}")
        return False


# ---------------------------------------------------------------------------
# Alert evaluation and dispatch
# ---------------------------------------------------------------------------
def evaluate_and_fire(
    metrics: dict[str, float],
    drifted_features: Optional[list[str]] = None,
    drift_scores: Optional[dict[str, float]] = None,
) -> list[FiredAlert]:
    """
    Evaluate all alert rules against the provided metrics dict.
    Fire alerts for any rules that breach their threshold.

    Args:
        metrics:          Flat dict of metric_name -> value.
                          e.g., {"psi": 0.32, "roc_auc": 0.71}
        drifted_features: List of feature names that drifted (from DriftReport).
                          Written into the alert log entry.
        drift_scores:     Dict of feature_name -> PSI score for drifted features.
                          Written into the alert log entry.

    Returns:
        List of FiredAlert records (including suppressed ones).
    """
    drifted_features = drifted_features or []
    drift_scores = drift_scores or {}
    recent_alerts = load_recent_alerts()
    fired: list[FiredAlert] = []

    for rule in ALERT_RULES:
        value = metrics.get(rule.metric)
        if value is None:
            continue

        breached = (
            (rule.comparison == "greater_than" and value > rule.threshold)
            or (rule.comparison == "less_than" and value < rule.threshold)
        )
        if not breached:
            continue

        suppressed = is_suppressed(rule.dedup_key, recent_alerts)
        message = (
            f"{rule.description} | "
            f"{rule.metric}={value:.4f} (threshold={rule.threshold})"
        )
        channels = SEVERITY_ROUTING[rule.severity]

        alert = FiredAlert(
            rule_name=rule.name,
            severity=rule.severity,
            metric=rule.metric,
            metric_value=value,
            threshold=rule.threshold,
            message=message,
            fired_at=datetime.now(timezone.utc).isoformat(),
            channels=[c.value for c in channels],
            suppressed=suppressed,
            dedup_key=rule.dedup_key,
        )

        logger.warning(f"ALERT [{rule.severity}] {rule.name}: {message}")
        persist_alert(alert)

        if not suppressed:
            if AlertChannel.FILE in channels or AlertChannel.LOG in channels:
                write_alert_log(alert, drifted_features, drift_scores)
            if AlertChannel.SLACK in channels:
                send_slack(message, rule.severity)  # no-op unless SLACK_WEBHOOK_URL is set
            if AlertChannel.PAGERDUTY in channels:
                send_pagerduty(rule.name, message, rule.dedup_key, rule.severity)
        else:
            logger.info(f"  Suppressed (dedup_key={rule.dedup_key})")

        fired.append(alert)

    if not fired:
        logger.info("No alert thresholds breached.")

    return fired


# ---------------------------------------------------------------------------
# Entry point — triggers a test alert with a mock drift report
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    print("=" * 70)
    print("AlertManager — manual test run")
    print("=" * 70)

    # Mock drift report: two features drifted significantly,
    # model AUC has also degraded below the warning threshold.
    mock_metrics = {
        "psi":             0.31,   # triggers SevereFeatureDrift (CRITICAL, psi > 0.25)
        "roc_auc":         0.71,   # triggers LowModelAUC       (WARNING,  auc < 0.75)
        "latency_p99_ms":  210.0,  # OK — below 500ms threshold
        "error_rate_pct":  2.1,    # OK — below 5% threshold
    }

    mock_drifted_features = ["monthly_charges", "support_calls"]
    mock_drift_scores = {
        "tenure_months":   0.04,   # OK
        "monthly_charges": 0.31,   # drifted — significant
        "total_charges":   0.09,   # OK
        "num_products":    0.01,   # OK
        "support_calls":   0.28,   # drifted — significant
        "late_payments":   0.02,   # OK
    }

    print(f"\nInput metrics : {mock_metrics}")
    print(f"Drifted features: {mock_drifted_features}")
    print(f"PSI scores    : {mock_drift_scores}\n")

    alerts = evaluate_and_fire(
        metrics=mock_metrics,
        drifted_features=mock_drifted_features,
        drift_scores=mock_drift_scores,
    )

    print(f"\n{'=' * 70}")
    print(f"Fired {len(alerts)} alert(s):")
    for a in alerts:
        suppressed_tag = " [SUPPRESSED]" if a.suppressed else ""
        print(f"  [{a.severity.upper()}] {a.rule_name}{suppressed_tag}")
    print(f"\nAlert log -> {ALERT_LOG_PATH}")
