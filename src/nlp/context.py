"""
Alert and audit service: correlates sensor, forecast and NLP evidence
(patent draft section 6.4, FIG. 2 "Correlate sensor, forecast, and NLP
evidence -> Prioritized alert, explanation, and trace record").

Rules that keep this safe:
  * Priority starts from the sensor/forecast evidence alone
    (`sensor_priority`). Text can only RAISE it; it never lowers or
    cancels a sensor-derived alert, and a missing or inconclusive report
    changes nothing.
  * Only text whose asset + time association is `confirmed` affects
    priority. `uncertain` text is shown for operator review only.
  * Text corroborates telemetry when a reported condition maps to a
    sensor parameter that is alerting / forecast to cross in the same
    window (e.g. burning odor <-> temperature_c).
  * Completed maintenance is shown next to the readings that follow it,
    as context; it does not lower priority either.
"""
import os
from datetime import datetime, timedelta, timezone

from src.db import models as db
from src.nlp import extractor

PRIORITIES = ["info", "low", "medium", "high", "critical"]
SENSOR_PARAMS = ["temperature_c", "voltage_v", "current_a", "power_w"]

# How far back from the evaluation time a report still counts as context,
# and how much telemetry history is pulled in as evidence.
CONTEXT_WINDOW_HOURS = float(os.environ.get("NLP_CONTEXT_WINDOW_HOURS", "6"))
TELEMETRY_WINDOW_MINUTES = float(os.environ.get("NLP_TELEMETRY_WINDOW_MINUTES", "30"))


def _p(level: str) -> int:
    return PRIORITIES.index(level)


def _parse(ts: str) -> datetime:
    dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


# --------------------------------------------------------- sensor evidence
def classify_alert(alert: dict) -> dict:
    """Turns an `alerts` row into {param, kind} from its reason text."""
    reason = alert.get("reason", "")
    param = next((p for p in SENSOR_PARAMS if p in reason), None)
    if alert.get("source") == "batch_forecast":
        kind = "forecast"
    elif "crossed threshold" in reason:
        kind = "limit"
    elif "Sudden change" in reason:
        kind = "rate"
    elif "outlier" in reason:
        kind = "outlier"
    else:
        kind = "other"
    return {**alert, "param": param, "kind": kind}


def telemetry_evidence(node_id: str, start: datetime, end: datetime) -> list:
    rows = db.fetch_alerts(node_id, start.isoformat(), end.isoformat())
    return [classify_alert(r) for r in rows]


def sensor_priority(telemetry: list, forecast: dict | None) -> str:
    """Priority from numerical evidence alone -- the floor for the alert."""
    level = "info"
    kinds = {t["kind"] for t in telemetry}
    if kinds & {"rate", "outlier", "other"}:
        level = "medium"
    if kinds & {"limit", "forecast"}:
        level = "high"
    if forecast:
        if any(p.get("crossed") for p in forecast.values()):
            level = PRIORITIES[max(_p(level), _p("high"))]
        elif any(p.get("rising") for p in forecast.values()):
            level = PRIORITIES[max(_p(level), _p("low"))]
    return level


def _sensor_params(telemetry: list, forecast: dict | None) -> set:
    params = {t["param"] for t in telemetry if t["param"]}
    for col, p in (forecast or {}).items():
        if p.get("crossed") or p.get("rising"):
            params.add(col)
    return params


def _telemetry_summary(telemetry: list) -> list:
    groups = {}
    for t in telemetry:
        key = (t["param"] or "unknown", t["kind"])
        g = groups.setdefault(key, {"param": key[0], "kind": key[1], "count": 0,
                                    "latest_ts": t["ts"], "latest_reason": t["reason"]})
        g["count"] += 1
        if t["ts"] > g["latest_ts"]:
            g["latest_ts"], g["latest_reason"] = t["ts"], t["reason"]
    return sorted(groups.values(), key=lambda g: -g["count"])


# ------------------------------------------------------------ text evidence
def relevant_notes(node_id: str, start: datetime, end: datetime) -> list:
    """Notes associated with this node whose event interval overlaps
    [start, end]."""
    out = []
    for note in db.fetch_notes(node_id, limit=200):
        try:
            n_start = _parse(note["event_start"] or note["submitted_ts"])
            n_end = _parse(note["event_end"] or note["submitted_ts"])
        except ValueError:
            continue
        if n_start <= end and n_end >= start:
            out.append(note)
    return out


def correlate(node_id: str, at: datetime | None = None, telemetry: list | None = None,
              forecast: dict | None = None, trigger: str = "realtime",
              telemetry_window: tuple | None = None, persist: bool = False) -> dict:
    """Builds the contextual alert for one node at time `at`.

    forecast: optional {param: {"predicted", "threshold", "crossed", "rising"}}
    telemetry: optional list of `alerts` rows; pulled from the DB if None.
    """
    at = (at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if telemetry is None:
        t_start, t_end = telemetry_window or (at - timedelta(minutes=TELEMETRY_WINDOW_MINUTES), at)
        telemetry = telemetry_evidence(node_id, t_start, t_end)
    else:
        telemetry = [t if "kind" in t else classify_alert(t) for t in telemetry]

    base = sensor_priority(telemetry, forecast)
    params = _sensor_params(telemetry, forecast)
    notes = relevant_notes(node_id, at - timedelta(hours=CONTEXT_WINDOW_HOURS), at + timedelta(hours=1))

    final = base
    text_evidence, uncertain_evidence, maintenance, guidance, lines = [], [], [], [], []
    corroborated_params = set()
    for note in notes:
        ex = note["extraction"]
        status = note["association_status"]
        active = [c for c in ex.get("conditions", []) if c.get("active", not c["negated"])]
        item = {
            "note_id": note["id"], "source_type": note["source_type"],
            "author": note.get("author"), "association_status": status,
            "event_start": note["event_start"], "event_end": note["event_end"],
            "time_basis": ex.get("time", {}).get("basis"),
            "text": note["text"], "summary": note["summary"],
            "conditions": [{"condition": c["condition"], "label": c["label"],
                            "severity": c["severity"], "certainty": c["certainty"],
                            "source_text": c["mentions"][0]["source_text"]} for c in active],
            "ruled_out": [c["label"] for c in ex.get("conditions", []) if c["negated"]],
            "resolved": [c["label"] for c in ex.get("conditions", []) if c.get("resolved")],
            "corroborates": [],
        }
        for a in ex.get("actions", []):
            if a["status"] == "completed":
                maintenance.append({"note_id": note["id"], "label": a["label"],
                                    "source_text": a["source_text"],
                                    "event_end": note["event_end"]})
        if status != "confirmed":
            if active:
                uncertain_evidence.append(item)
            continue

        for c in active:
            overlap = sorted(set(c["params"]) & params)
            # Hedged mentions ("maybe a faint smell") count one level lower.
            sev = c["severity"] - (1 if c["certainty"] < 1 else 0)
            if overlap:
                bump = 2 if sev >= 4 else 1
                candidate = min(_p("critical"), max(_p(base), _p("medium")) + bump)
                item["corroborates"].extend(overlap)
                corroborated_params.update(overlap)
                lines.append(
                    f"{c['label']} in {extractor.SOURCE_TYPES.get(note['source_type'], 'report').lower()} "
                    f"#{note['id']} corroborates {', '.join(overlap)} evidence.")
            else:
                candidate = {5: 4, 4: 3, 3: 2}.get(sev, 1)  # text-only advisory
            if candidate > _p(final):
                final = PRIORITIES[candidate]
            if c["guidance"] not in guidance:
                guidance.append(c["guidance"])
        if active or item["ruled_out"] or item["resolved"]:
            item["corroborates"] = sorted(set(item["corroborates"]))
            text_evidence.append(item)

    # ---- explanation
    summary = _telemetry_summary(telemetry)
    expl = []
    if summary:
        parts = [f"{g['count']}x {g['param']} {g['kind']}" for g in summary[:4]]
        expl.append("Sensor evidence: " + ", ".join(parts) + ".")
    else:
        expl.append("No telemetry alert for this node in the evaluation window.")
    crossed = [f"{c} forecast {p['predicted']} ≥ {p['threshold']}"
               for c, p in (forecast or {}).items() if p.get("crossed")]
    if crossed:
        expl.append("Forecast: " + "; ".join(crossed) + ".")
    expl.extend(lines)
    for item in text_evidence:
        if item["conditions"] and not item["corroborates"]:
            labels = ", ".join(c["label"].lower() for c in item["conditions"])
            expl.append(f"Report #{item['note_id']} ({labels}) "
                        "has no matching sensor evidence yet -- treated as an inspection advisory.")
    if uncertain_evidence:
        expl.append(f"{len(uncertain_evidence)} report(s) with an uncertain asset/time association "
                    "are shown for review but not used for prioritization.")
    for m in maintenance[:3]:
        expl.append(f"Recent maintenance (#{m['note_id']}): {m['label'].lower()} -- readings after it "
                    "may reflect the work done.")
    if _p(final) > _p(base):
        expl.append(f"Priority raised from {base.upper()} (sensor/forecast only) to {final.upper()} "
                    "by operational context.")
    else:
        expl.append(f"Priority {final.upper()} from sensor/forecast evidence; text context never "
                    "lowers a sensor-derived alert.")

    result = {
        "node_id": node_id,
        "evaluated_at": at.isoformat(),
        "trigger": trigger,
        "priority": final,
        "sensor_priority": base,
        "raised_by_text": _p(final) > _p(base),
        "corroborated_params": sorted(corroborated_params),
        "telemetry_evidence": summary,
        "forecast_evidence": forecast or {},
        "text_evidence": text_evidence,
        "uncertain_evidence": uncertain_evidence,
        "recent_maintenance": maintenance,
        "inspection_guidance": guidance,
        "explanation": " ".join(expl),
    }
    if persist:
        result["id"] = db.insert_contextual_alert(
            node_id, trigger, final, base, result["explanation"],
            {k: result[k] for k in ("telemetry_evidence", "forecast_evidence", "text_evidence",
                                    "uncertain_evidence", "recent_maintenance",
                                    "inspection_guidance", "corroborated_params")},
        )
    return result


def forecast_from_predictions(predictions: dict, safety_details: list | None = None) -> dict:
    """Adapts the webapp's prediction dicts into correlate()'s forecast
    format, marking parameters whose forecast is trending toward the limit."""
    rising = {d["param"] for d in (safety_details or [])
              if d.get("trend") == "rising" and d.get("usage_pct", 0) >= 80}
    return {col: {**p, "rising": col in rising} for col, p in (predictions or {}).items()}


# --------------------------------------------------------------- note intake
def process_note(text: str, node_id: str | None = None, source_type: str = "operator_report",
                 author: str | None = None, observed_at: datetime | None = None,
                 forecast_provider=None, notify: bool = True) -> dict:
    """Full NLP path for one piece of operational text: extract -> associate
    -> store (with source text) -> correlate with sensor/forecast evidence
    -> store a traceable contextual alert and notify when it is high
    priority. `forecast_provider(node_id)` may return a forecast dict."""
    text = (text or "").strip()
    if not text:
        raise ValueError("text must not be empty")
    if source_type not in extractor.SOURCE_TYPES:
        source_type = "operator_report"
    node_id = (node_id or "").strip() or None

    known = db.list_node_ids()
    ex = extractor.extract(text, known_nodes=known, provided_node=node_id,
                           source_type=source_type, reference_time=observed_at)
    note_id = db.insert_note(source_type, author, text, ex)

    contextual = None
    node = ex["association"]["node_id"]
    has_condition = any(c["active"] for c in ex["conditions"])
    if node:
        forecast = None
        if forecast_provider is not None:
            try:
                forecast = forecast_provider(node)
            except Exception:  # noqa: BLE001 - forecasts are optional context
                forecast = None
        start, end = _parse(ex["time"]["start"]), _parse(ex["time"]["end"])
        pad = timedelta(minutes=TELEMETRY_WINDOW_MINUTES)
        contextual = correlate(
            node, at=end, forecast=forecast, trigger="note",
            telemetry_window=(start - pad, end + pad),
            persist=has_condition or bool(ex["actions"]),
        )
        if notify and _p(contextual["priority"]) >= _p("high"):
            from src.alerts.notifier import send_alert
            send_alert(f"[{contextual['priority'].upper()}] Contextual alert on {node}: "
                       f"{contextual['explanation']}")
    return {"note_id": note_id, "extraction": ex, "contextual_alert": contextual}
