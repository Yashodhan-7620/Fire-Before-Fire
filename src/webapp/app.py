"""
Fire-risk MLOps dashboard.

Single FastAPI app, run with:
    uvicorn src.webapp.app:app --host 0.0.0.0 --port 8080

Navbar pages:
  /            Dashboard overview
  /ingestion   Recent raw readings per node
  /drift       Drift detection report + manual/auto retrain
  /batch       Batch inference (next predicted values per node)
  /realtime    Real-time inference (single node, latest readings)
  /context     Operational context: submit operator/maintenance text, see what
               the NLP extractor found and the prioritized contextual alerts
  /switches    Remote switching (SIMULATED): connected nodes and their
               upstream MCBs, manual or autonomous trip
  /metrics     Prometheus scrape target
  Grafana / Prometheus are separate services (docker-compose.yml) that
  read /metrics; this app only exposes the data, it doesn't render
  dashboards itself.

A background scheduler periodically runs the same drift check the
dashboard button triggers and, when drift is detected, automatically
fires the retrain pipeline -- "after the system has detected data
drift it should train automatically on its own" per the project brief.
The scheduler is disabled under pytest (PYTEST_CURRENT_TEST is always
set by pytest while tests run) so test runs stay fast and deterministic.
"""
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from fastapi import FastAPI, Form, HTTPException, Request  # noqa: E402
from fastapi.responses import RedirectResponse, Response  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from fastapi.templating import Jinja2Templates  # noqa: E402
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest  # noqa: E402

from src.db import models as db  # noqa: E402
from src.db.models import init_db  # noqa: E402
from src.monitoring import drift, retrain  # noqa: E402
from src.monitoring import metrics as m  # noqa: E402
from src.nlp import context as nlp_context  # noqa: E402
from src.nlp import extractor as nlp_extractor  # noqa: E402
from src.webapp import services  # noqa: E402
from src.webapp import switches  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="Fire Risk MLOps Dashboard")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


def _to_ist(value):
    """Formats a UTC timestamp (ISO string or datetime) as IST (UTC+5:30)."""
    from datetime import datetime, timedelta, timezone
    if value is None or value == "":
        return ""
    try:
        dt = value if isinstance(value, datetime) else datetime.fromisoformat(
            str(value).replace("Z", "+00:00"))
    except ValueError:
        return str(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    ist = dt.astimezone(timezone(timedelta(hours=5, minutes=30)))
    return ist.strftime("%Y-%m-%d %H:%M:%S IST")


templates.env.filters["ist"] = _to_ist

NAV_LINKS = [
    ("/", "Dashboard"),
    ("/ingestion", "Ingestion"),
    ("/drift", "Drift Detection"),
    ("/batch", "Batch Inference"),
    ("/realtime", "Real-time Inference"),
    ("/context", "Operational Context"),
    ("/switches", "Remote Switching"),
]
GRAFANA_URL = os.environ.get("GRAFANA_URL", "http://localhost:3000")


def _ctx(request: Request, **extra):
    return {"request": request, "nav_links": NAV_LINKS, "grafana_url": GRAFANA_URL, **extra}


def _render(name: str, context: dict):
    return templates.TemplateResponse(context["request"], name, context)


@app.on_event("startup")
def on_startup():
    init_db()
    switches.init()
    m.restore_from_retrain_history(retrain.get_retrain_history())
    _maybe_start_scheduler()


def _maybe_start_scheduler():
    if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("DISABLE_SCHEDULER") == "1":
        return
    from apscheduler.schedulers.background import BackgroundScheduler

    interval_minutes = int(os.environ.get("DRIFT_CHECK_INTERVAL_MINUTES", "15"))
    scheduler = BackgroundScheduler()
    scheduler.add_job(
        scheduled_drift_and_retrain, "interval", minutes=interval_minutes,
        id="drift_check", replace_existing=True,
    )
    # Autonomous MCB safety check (simulated -- see src/webapp/switches.py).
    scheduler.add_job(
        scheduled_switch_check, "interval",
        seconds=int(os.environ.get("SWITCH_CHECK_INTERVAL_SECONDS", "60")),
        id="switch_check", replace_existing=True,
    )
    scheduler.start()
    app.state.scheduler = scheduler


def scheduled_drift_and_retrain():
    report = drift.check_drift()
    m.DRIFT_CHECKS.inc()
    if report.get("drift_detected"):
        m.DRIFT_DETECTED.inc()
        entry = retrain.run_retrain_pipeline(trigger="auto_drift")
        m.RETRAIN_RUNS.labels(trigger="auto_drift").inc()
        if entry.get("success"):
            m.MODEL_LAST_TRAINED_TIMESTAMP.set(time.time())
        else:
            m.RETRAIN_FAILURES.inc()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics_endpoint():
    return Response(generate_latest(m.REGISTRY), media_type=CONTENT_TYPE_LATEST)


# ---------------------------------------------------------------- Dashboard
def scheduled_switch_check():
    try:
        for _ in switches.evaluate_all():
            m.MCB_TRIPS.labels(actor="system").inc()
    except Exception as e:  # noqa: BLE001 - never take the scheduler down
        print(f"[WEBAPP] autonomous switch check failed: {e}")


@app.get("/")
def dashboard(request: Request):
    summary = services.dashboard_summary()
    return _render(
        "dashboard.html", _ctx(request, summary=summary, title="Dashboard"),
    )


# ---------------------------------------------------------------- Ingestion
@app.get("/ingestion")
def ingestion(request: Request):
    from src.db.models import get_conn

    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM readings ORDER BY id DESC LIMIT 50"
    ).fetchall()
    node_counts = conn.execute(
        "SELECT node_id, COUNT(*) AS n, MIN(ts) AS first_ts, MAX(ts) AS last_ts "
        "FROM readings GROUP BY node_id"
    ).fetchall()
    conn.close()
    return _render(
        "ingestion.html",
        _ctx(request, readings=[dict(r) for r in rows],
             node_counts=[dict(r) for r in node_counts], title="Ingestion"),
    )


# ------------------------------------------------------------ Drift + retrain
@app.get("/drift")
def drift_page(request: Request):
    report = drift.check_drift()
    history = retrain.get_retrain_history()[::-1][:10]
    return _render(
        "drift.html", _ctx(request, report=report, history=history, title="Drift Detection"),
    )


@app.post("/api/drift/check")
def api_drift_check():
    report = drift.check_drift()
    m.DRIFT_CHECKS.inc()
    if report.get("drift_detected"):
        m.DRIFT_DETECTED.inc()
    return report


@app.post("/api/drift/retrain")
def api_retrain(trigger: str = "manual"):
    entry = retrain.run_retrain_pipeline(trigger=trigger)
    m.RETRAIN_RUNS.labels(trigger=trigger).inc()
    if entry.get("success"):
        m.MODEL_LAST_TRAINED_TIMESTAMP.set(time.time())
    else:
        m.RETRAIN_FAILURES.inc()
    return entry


# ---------------------------------------------------------------- Batch
@app.get("/batch")
def batch_page(request: Request):
    with m.INFERENCE_LATENCY_SECONDS.labels(mode="batch").time():
        results = services.batch_inference()
    for row in results:
        m.BATCH_PREDICTIONS.inc()
        if row["emergency"]:
            m.EMERGENCY_ALERTS.labels(mode="batch").inc()
        for col, pred in row["predictions"].items():
            m.LAST_PREDICTED_VALUE.labels(node_id=row["node_id"], parameter=col, mode="batch") \
                .set(pred["predicted"])
    return _render(
        "batch.html", _ctx(request, results=results, title="Batch Inference"),
    )


# ---------------------------------------------------------------- Realtime
@app.get("/realtime")
def realtime_page(request: Request, node_id: str | None = None):
    nodes = services.list_nodes()
    selected = node_id or (nodes[0] if nodes else None)
    result = None
    if selected:
        with m.INFERENCE_LATENCY_SECONDS.labels(mode="realtime").time():
            result = services.realtime_inference(selected)
        if result:
            m.REALTIME_PREDICTIONS.inc()
            if result.get("emergency"):
                m.EMERGENCY_ALERTS.labels(mode="realtime").inc()
            for col, pred in result.get("predictions", {}).items():
                m.LAST_PREDICTED_VALUE.labels(node_id=selected, parameter=col, mode="realtime") \
                    .set(pred["predicted"])
    return _render(
        "realtime.html",
        _ctx(request, nodes=nodes, selected=selected, result=result, title="Real-time Inference"),
    )


# ------------------------------------------------- Operational context (NLP)
class NoteIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    node_id: str | None = None
    source_type: str = "operator_report"
    author: str | None = None
    observed_at: datetime | None = None


def _submit_note(text, node_id, source_type, author, observed_at):
    result = nlp_context.process_note(
        text, node_id=node_id, source_type=source_type, author=author,
        observed_at=observed_at, forecast_provider=services.forecast_for_node,
    )
    m.NLP_NOTES_PROCESSED.labels(association=result["extraction"]["association"]["status"]).inc()
    ctx = result.get("contextual_alert")
    if ctx and ctx.get("id"):
        m.CONTEXTUAL_ALERTS.labels(priority=ctx["priority"],
                                   raised_by_text=str(ctx["raised_by_text"]).lower()).inc()
    return result


def _parse_local_datetime(value: str | None):
    """datetime-local form values have no zone: they are site-local time."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=nlp_extractor.LOCAL_TZ)


@app.get("/context")
def context_page(request: Request, note: int | None = None, node_id: str | None = None):
    notes = db.fetch_notes(limit=30)
    highlighted = next((n for n in notes if n["id"] == note), None)
    nodes = services.list_nodes()
    return _render("context.html", _ctx(
        request, title="Operational Context", notes=notes, highlighted=highlighted,
        contextual_alerts=db.fetch_contextual_alerts(limit=15), nodes=nodes,
        selected_node=node_id, source_types=nlp_extractor.SOURCE_TYPES,
    ))


@app.post("/context")
def context_submit(text: str = Form(...), node_id: str = Form(""),
                   source_type: str = Form("operator_report"), author: str = Form(""),
                   observed_at: str = Form("")):
    try:
        result = _submit_note(text, node_id or None, source_type, author or None,
                              _parse_local_datetime(observed_at))
    except ValueError:
        return RedirectResponse("/context", status_code=303)
    return RedirectResponse(f"/context?note={result['note_id']}", status_code=303)


@app.post("/api/notes")
def api_submit_note(note: NoteIn):
    try:
        return _submit_note(note.text, note.node_id, note.source_type, note.author, note.observed_at)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/api/nlp/extract")
def api_extract(note: NoteIn):
    """Dry run: shows what the extractor finds without storing anything."""
    return nlp_extractor.extract(note.text, known_nodes=services.list_nodes(),
                                 provided_node=note.node_id, source_type=note.source_type,
                                 reference_time=note.observed_at)


# ------------------------------------------- Remote switching (simulated)
@app.get("/switches")
def switches_page(request: Request, msg: str | None = None):
    return _render("switches.html", _ctx(
        request, title="Remote Switching", nodes=switches.overview(),
        events=switches.events(), msg=msg,
    ))


def _switch_action(fn, *args):
    try:
        fn(*args)
        return None
    except switches.SwitchError as e:
        return str(e)


@app.post("/switches/{node_id}/trip")
def switch_trip(node_id: str):
    err = _switch_action(switches.trip, node_id, "operator")
    if not err:
        m.MCB_TRIPS.labels(actor="operator").inc()
    return RedirectResponse(f"/switches?msg={err or f'{node_id}: MCB tripped (simulated)'}",
                            status_code=303)


@app.post("/switches/{node_id}/reset")
def switch_reset(node_id: str):
    err = _switch_action(switches.reset, node_id)
    return RedirectResponse(f"/switches?msg={err or f'{node_id}: MCB reset (simulated)'}",
                            status_code=303)


@app.post("/switches/{node_id}/mode")
def switch_mode(node_id: str, mode: str = Form(...)):
    err = _switch_action(switches.set_mode, node_id, mode)
    return RedirectResponse(f"/switches?msg={err or f'{node_id}: mode set to {mode}'}",
                            status_code=303)


@app.post("/switches/evaluate")
def switch_evaluate():
    tripped = switches.evaluate_all()
    for _ in tripped:
        m.MCB_TRIPS.labels(actor="system").inc()
    msg = ("Autonomous check tripped: " + ", ".join(tripped)) if tripped \
        else "Autonomous check: no node met the danger rule"
    return RedirectResponse(f"/switches?msg={msg}", status_code=303)


@app.get("/api/switches")
def api_switches():
    return {"simulated": True, "nodes": switches.overview(), "events": switches.events()}


@app.get("/api/context/{node_id}")
def api_node_context(node_id: str):
    predictions = (services.realtime_inference(node_id) or {}).get("predictions")
    ctx = services.node_context(node_id, predictions)
    return ctx or {"node_id": node_id, "status": "unavailable"}
