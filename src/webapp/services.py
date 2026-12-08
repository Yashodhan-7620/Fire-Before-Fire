"""
Business logic for the web dashboard: loading the latest trained
forecasters straight from MLflow, and running batch / real-time
inference (prediction + threshold check + SHAP explanation +
recommendation) against them.
"""
import time
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from src.db.models import get_conn
from src.monitoring import explain
from src.nlp import context as nlp_context
from src.pipelines.preprocess import FEATURE_COLS
from src.pipelines.train import (
    EXPERIMENT_NAME,
    FEATURE_INPUT_COLS,
    MLFLOW_TRACKING_URI,
    THRESHOLDS,
)

ROOT = Path(__file__).resolve().parent.parent.parent
FEATURES_PATH = ROOT / "data" / "features.parquet"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

_cache = {"run_id": None, "models": {}, "trained_at": None}


def get_forecasters(force_reload: bool = False):
    """Loads the forecaster_<col> models logged by the most recent run
    in the training experiment (every parameter, not just the single
    one registered to the model registry), with a tiny in-process
    cache keyed by run id."""
    try:
        client = mlflow.tracking.MlflowClient()
        experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
        if experiment is None:
            return None, {}, None
        runs = client.search_runs(
            [experiment.experiment_id], order_by=["start_time DESC"], max_results=1,
        )
        if not runs:
            return None, {}, None
        run = runs[0]
        run_id = run.info.run_id
        if not force_reload and _cache["run_id"] == run_id:
            return run_id, _cache["models"], _cache["trained_at"]

        models = {}
        for col in FEATURE_COLS:
            try:
                models[col] = mlflow.sklearn.load_model(f"runs:/{run_id}/forecaster_{col}")
            except Exception:  # noqa: BLE001 - tolerate partially-logged runs
                continue
        trained_at = run.info.end_time or run.info.start_time
        _cache.update(run_id=run_id, models=models, trained_at=trained_at)
        return run_id, models, trained_at
    except Exception as e:  # noqa: BLE001 - no MLflow data yet is a valid state
        # Logged so a broken tracking store (e.g. schema/version mismatch)
        # isn't mistaken for "no model trained yet".
        print(f"[WEBAPP] could not load forecasters from MLflow: {type(e).__name__}: {e}")
        return None, {}, None


def _predict_row(models: dict, x_row: pd.DataFrame) -> dict:
    """Runs every available forecaster against one feature row and
    returns {col: {predicted, threshold, crossed}}, whether any
    threshold was crossed, and the top SHAP contributions per param."""
    predictions = {}
    contributions_by_param = {}
    emergency = False
    for col, model in models.items():
        pred = float(model.predict(x_row)[0])
        crossed = pred >= THRESHOLDS[col]
        predictions[col] = {
            "predicted": round(pred, 3),
            "threshold": THRESHOLDS[col],
            "crossed": crossed,
        }
        if crossed:
            emergency = True
            try:
                contributions_by_param[col] = explain.explain_row(model, x_row)[:3]
            except Exception:  # noqa: BLE001 - SHAP is best-effort for display
                contributions_by_param[col] = []
    recommendation = explain.build_recommendation(contributions_by_param) if emergency else None
    return {
        "predictions": predictions,
        "emergency": emergency,
        "recommendation": recommendation,
        "contributions": contributions_by_param,
    }


def node_context(node_id: str, predictions: dict | None = None,
                 safety_details: list | None = None) -> dict | None:
    """Operational (NLP) context for a node: correlates its recent telemetry
    alerts and these forecasts with associated operator/maintenance text.
    Best-effort -- inference results are shown even if this fails."""
    try:
        forecast = nlp_context.forecast_from_predictions(predictions or {}, safety_details)
        return nlp_context.correlate(node_id, forecast=forecast, trigger="dashboard")
    except Exception:  # noqa: BLE001 - context enriches, it never blocks inference
        return None


def forecast_for_node(node_id: str) -> dict | None:
    """Live forecast for one node in correlate()'s format (used when a new
    note arrives, so its alert can include the forecast evidence)."""
    result = realtime_inference(node_id)
    if not result or not result.get("predictions"):
        return None
    return nlp_context.forecast_from_predictions(result["predictions"])


def list_nodes() -> list:
    conn = get_conn()
    rows = conn.execute("SELECT DISTINCT node_id FROM readings ORDER BY node_id").fetchall()
    conn.close()
    return [r["node_id"] for r in rows]


def _assess_safety(row: pd.Series, predictions: dict) -> dict:
    """Turns forecasts into a verdict: how close each parameter is to
    its threshold, which one is most concerning, and how long the
    device can be kept running (linear extrapolation of the forecast
    trend, in units of the batch resample period)."""
    import os
    freq = os.environ.get("RESAMPLE_FREQ", "1h")
    try:
        period = pd.Timedelta(freq)
    except ValueError:
        period = pd.Timedelta("1h")
    period_min = period.total_seconds() / 60

    details = []
    for col, p in predictions.items():
        current = float(row.get(f"{col}_mean", 0) or 0)
        thr = p["threshold"]
        pred = p["predicted"]
        slope = pred - current
        ratio = pred / thr if thr else 0.0
        crossed = pred >= thr or current >= thr
        ratio = max(ratio, current / thr if thr else 0.0)
        if crossed:
            minutes = 0.0
        elif slope > 1e-9:
            minutes = max(0.0, (thr - current) / slope * period_min)
        else:
            minutes = None
        details.append({
            "param": col, "current": round(current, 3), "predicted": pred,
            "threshold": thr, "usage_pct": round(ratio * 100, 1),
            "trend": ("crossed" if crossed
                      else "rising" if slope > 1e-9 else "stable/falling"),
            "minutes_to_threshold": None if minutes is None else round(minutes, 1),
        })

    worst = max(details, key=lambda d: d["usage_pct"]) if details else None
    if not worst:
        return {"level": "unknown", "message": "No predictions", "details": []}
    timed = [d["minutes_to_threshold"] for d in details
             if d["minutes_to_threshold"] is not None]
    soonest = min(timed) if timed else None

    if worst["usage_pct"] >= 100:
        level, msg = "unsafe", ("UNSAFE - disconnect the device now. "
                                f"{worst['param']} is forecast above its limit.")
    elif worst["usage_pct"] >= 80 or (soonest is not None and soonest <= 2 * period_min):
        level, msg = "caution", (f"CAUTION - monitor closely. {worst['param']} is at "
                                 f"{worst['usage_pct']}% of its limit.")
    else:
        level = "safe"
        msg = ("SAFE to keep the device on. Highest load is "
               f"{worst['param']} at {worst['usage_pct']}% of its limit.")
    if level != "unsafe":
        if soonest is None:
            msg += " No parameter is trending toward its limit, so it can stay on."
        else:
            msg += f" Estimated time before any limit is reached: ~{soonest:g} min."
    return {"level": level, "message": msg, "concerning": worst["param"],
            "safe_minutes": soonest, "details": details}


def batch_inference() -> list:
    """Predicts the next period's values for every node using the
    latest hourly feature row produced by the committed batch
    pipeline (data/features.parquet)."""
    if not FEATURES_PATH.exists():
        return []
    df = pd.read_parquet(FEATURES_PATH)
    if df.empty:
        return []
    _, models, _ = get_forecasters()
    if not models:
        return []

    latest = df.sort_values("ts").groupby("node_id").tail(1)
    results = []
    for _, row in latest.iterrows():
        x_row = row[FEATURE_INPUT_COLS].fillna(0).to_frame().T.astype(float)
        outcome = _predict_row(models, x_row)
        results.append({
            "node_id": row["node_id"],
            "ts": str(row["ts"]),
            "safety": _assess_safety(row, outcome["predictions"]),
            **outcome,
        })
    return results


def realtime_inference(node_id: str, window: int = 12) -> dict | None:
    """Builds an on-the-fly feature vector from the most recent raw
    readings for one node (mean/std/max over the last `window`
    readings, mirroring how the batch pipeline engineers features),
    then predicts the next value with the same trained forecasters."""
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM readings WHERE node_id = ? ORDER BY id DESC LIMIT ?",
        (node_id, window),
    ).fetchall()
    conn.close()
    if not rows:
        return None

    df = pd.DataFrame([dict(r) for r in rows])
    feature_values = {}
    for col in FEATURE_COLS:
        feature_values[f"{col}_mean"] = df[col].mean()
        feature_values[f"{col}_std"] = df[col].std() if len(df) > 1 else 0.0
        feature_values[f"{col}_max"] = df[col].max()
    x_row = pd.DataFrame([feature_values])[FEATURE_INPUT_COLS].fillna(0).astype(float)

    _, models, _ = get_forecasters()
    if not models:
        return {
            "node_id": node_id, "latest_ts": str(df["ts"].iloc[0]),
            "predictions": {}, "emergency": False, "recommendation": None,
            "contributions": {}, "status": "no_model_trained_yet",
        }

    outcome = _predict_row(models, x_row)
    return {
        "node_id": node_id,
        "latest_ts": str(df["ts"].iloc[0]),
        "samples_used": len(df),
        "status": "ok",
        **outcome,
    }


def dashboard_summary() -> dict:
    conn = get_conn()
    reading_count = conn.execute("SELECT COUNT(*) AS c FROM readings").fetchone()["c"]
    node_count = conn.execute("SELECT COUNT(DISTINCT node_id) AS c FROM readings").fetchone()["c"]
    last_alert = conn.execute(
        "SELECT * FROM alerts ORDER BY id DESC LIMIT 1"
    ).fetchone()
    note_count = conn.execute("SELECT COUNT(*) AS c FROM operational_notes").fetchone()["c"]
    conn.close()
    from src.db.models import fetch_contextual_alerts
    last_ctx = fetch_contextual_alerts(limit=1)

    _, models, trained_at = get_forecasters()
    trained_at_str = (
        time.strftime("%Y-%m-%d %H:%M:%S IST", time.gmtime(trained_at / 1000 + 19800))
        if trained_at else "no model trained yet"
    )
    return {
        "reading_count": reading_count,
        "node_count": node_count,
        "last_alert": dict(last_alert) if last_alert else None,
        "note_count": note_count,
        "last_contextual_alert": last_ctx[0] if last_ctx else None,
        "models_loaded": len(models),
        "last_trained_at": trained_at_str,
    }
