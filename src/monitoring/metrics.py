"""
Prometheus instrumentation for the web dashboard. A dedicated registry
(rather than the global default) keeps this importable/testable
without colliding with other collectors in the same process.
"""
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

REGISTRY = CollectorRegistry()

DRIFT_CHECKS = Counter(
    "drift_checks_total", "Total number of drift checks performed", registry=REGISTRY,
)
DRIFT_DETECTED = Counter(
    "drift_events_total", "Total number of times drift was detected", registry=REGISTRY,
)
RETRAIN_RUNS = Counter(
    "retrain_runs_total", "Total number of retrain runs", ["trigger"], registry=REGISTRY,
)
RETRAIN_FAILURES = Counter(
    "retrain_failures_total", "Total number of failed retrain runs", registry=REGISTRY,
)
BATCH_PREDICTIONS = Counter(
    "batch_predictions_total", "Total number of batch inference rows served", registry=REGISTRY,
)
REALTIME_PREDICTIONS = Counter(
    "realtime_predictions_total", "Total number of real-time inference requests served",
    registry=REGISTRY,
)
EMERGENCY_ALERTS = Counter(
    "emergency_alerts_total", "Total number of threshold-crossing emergencies raised",
    ["mode"], registry=REGISTRY,
)
LAST_PREDICTED_VALUE = Gauge(
    "last_predicted_value", "Most recent predicted value per node/parameter/mode",
    ["node_id", "parameter", "mode"], registry=REGISTRY,
)
INFERENCE_LATENCY_SECONDS = Histogram(
    "inference_latency_seconds", "Inference latency in seconds", ["mode"], registry=REGISTRY,
)
NLP_NOTES_PROCESSED = Counter(
    "nlp_notes_processed_total", "Operational text notes processed by the NLP context extractor",
    ["association"], registry=REGISTRY,
)
CONTEXTUAL_ALERTS = Counter(
    "contextual_alerts_total", "Contextual alerts produced by correlating text with sensor evidence",
    ["priority", "raised_by_text"], registry=REGISTRY,
)
MCB_TRIPS = Counter(
    "mcb_trips_total", "Simulated remote MCB trips (no physical actuator)",
    ["actor"], registry=REGISTRY,
)
MODEL_LAST_TRAINED_TIMESTAMP = Gauge(
    "model_last_trained_timestamp", "Unix timestamp of the last successful retrain",
    registry=REGISTRY,
)


def restore_from_retrain_history(history: list) -> None:
    """Counters live in process memory, so seed them from the persisted
    retrain log after a restart."""
    from datetime import datetime

    last_ok = None
    for e in history:
        RETRAIN_RUNS.labels(trigger=e.get("trigger", "manual")).inc()
        if e.get("success"):
            last_ok = e.get("timestamp")
        else:
            RETRAIN_FAILURES.inc()
    if last_ok:
        MODEL_LAST_TRAINED_TIMESTAMP.set(datetime.fromisoformat(last_ok).timestamp())
