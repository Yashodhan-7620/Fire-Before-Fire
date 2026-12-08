"""Tests for the NLP operational-context subsystem (src/nlp) and its
integration with ingestion, the dashboard and the real-time monitor.
Every test runs against a throwaway SQLite DB."""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src.db import models as db  # noqa: E402
from src.nlp import context, extractor  # noqa: E402

NODES = ["node-01", "node-02"]
REF = datetime(2026, 11, 14, 9, 0, tzinfo=timezone.utc)  # 14:30 IST


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    db.init_db()
    for node in NODES:
        db.insert_reading(node, 30.0, 9.0, 0.05, 0.5, 0.1)
    return tmp_path


def _conds(result):
    return {c["condition"]: c for c in result["conditions"]}


def _alert_now(node, reason, value, minutes_ago=1):
    conn = db.get_conn()
    conn.execute("INSERT INTO alerts (node_id, ts, source, reason, value) VALUES (?, ?, ?, ?, ?)",
                 (node, (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).isoformat(),
                  "realtime", reason, value))
    conn.commit()
    conn.close()


# ------------------------------------------------------------------ extractor
def test_extracts_condition_with_negation_and_typo():
    r = extractor.extract("Strong burnig smell near node 1 panel, no smoke or sparking seen.",
                          NODES, reference_time=REF)
    c = _conds(r)
    assert not c["burning_odor"]["negated"]
    assert c["smoke"]["negated"] and c["sparking"]["negated"]
    assert {"from": "burnig", "to": "burning"} in r["spelling_corrections"]
    assert "panel" in r["components"]


def test_smell_of_smoke_is_an_odor_not_visible_smoke():
    c = _conds(extractor.extract("There is a smell of smoke in the room", NODES, reference_time=REF))
    assert "burning_odor" in c and "smoke" not in c


def test_hedged_mention_has_lower_certainty_and_risk():
    sure = extractor.extract("Burning smell at node-01 right now", NODES, reference_time=REF)
    hedged = extractor.extract("Maybe a faint burning smell at node-01 right now", NODES,
                               reference_time=REF)
    assert _conds(hedged)["burning_odor"]["certainty"] == 0.5
    assert extractor.RISK_LEVELS.index(hedged["text_risk"]) < extractor.RISK_LEVELS.index(sure["text_risk"])


@pytest.mark.parametrize("text,expected,method", [
    ("node-01 is hot", "node-01", "exact_id"),
    ("NODE 2 is buzzing", "node-02", "normalized_id"),
    ("sensor one socket is hot", "node-01", "numeric_match"),
])
def test_asset_resolution(text, expected, method):
    r = extractor.extract(text, NODES, reference_time=REF)
    assert r["association"]["node_id"] == expected
    assert r["asset"]["method"] == method


def test_unknown_asset_is_unassociated():
    r = extractor.extract("node 7 smells of burning plastic", NODES, reference_time=REF)
    assert r["association"]["status"] == "unassociated"
    assert r["association"]["node_id"] is None


def test_provided_node_conflicting_with_text_is_uncertain():
    r = extractor.extract("node-02 is sparking right now", NODES, provided_node="node-01",
                          reference_time=REF)
    assert r["association"]["status"] == "uncertain"


def test_relative_time_is_resolved_to_interval():
    r = extractor.extract("node-01 overheating 20 minutes ago", NODES, reference_time=REF)
    start = datetime.fromisoformat(r["time"]["start"])
    end = datetime.fromisoformat(r["time"]["end"])
    assert start < REF - timedelta(minutes=20) < end
    assert r["association"]["status"] == "confirmed"


def test_clock_time_in_local_timezone():
    r = extractor.extract("Smoke from node-01 at 2:15 pm", NODES, reference_time=REF)
    # 14:15 IST == 08:45 UTC
    start = datetime.fromisoformat(r["time"]["start"])
    end = datetime.fromisoformat(r["time"]["end"])
    assert start <= datetime(2026, 11, 14, 8, 45, tzinfo=timezone.utc) <= end
    assert r["time"]["basis"] == "clock time"


def test_no_time_in_text_makes_association_uncertain():
    r = extractor.extract("Frayed cable on node-01", NODES, reference_time=REF)
    assert r["time"]["basis"].startswith("assumed")
    assert r["association"]["status"] == "uncertain"


def test_maintenance_action_status():
    r = extractor.extract("Electrician replaced the MCB and tightened the loose terminal on node-02 "
                          "this morning. Need to inspect the panel tomorrow.", NODES, reference_time=REF)
    status = {a["action"]: a["status"] for a in r["actions"]}
    assert status["replacement"] == "completed"
    assert status["tightening"] == "completed"
    assert status["inspection"] == "planned"


def test_condition_fixed_by_completed_maintenance_is_resolved():
    r = extractor.extract("Electrician tightened a loose terminal on node-01 yesterday, "
                          "but there is still a burning smell now.", NODES, reference_time=REF)
    c = _conds(r)
    assert c["loose_connection"]["resolved"] and not c["loose_connection"]["active"]
    assert c["burning_odor"]["active"]


# ---------------------------------------------------------------- correlation
def test_corroborating_text_raises_priority(temp_db):
    _alert_now("node-01", "Statistical outlier in temperature_c: 31.50", 31.5)
    base = context.correlate("node-01")
    assert base["priority"] == "medium" and not base["raised_by_text"]

    context.process_note("Burning smell near node-01 just now", notify=False)
    ctx = context.correlate("node-01")
    assert ctx["sensor_priority"] == "medium"
    assert ctx["priority"] == "high"
    assert ctx["raised_by_text"]
    assert "temperature_c" in ctx["corroborated_params"]


def test_text_never_lowers_or_cancels_sensor_alert(temp_db):
    _alert_now("node-01", "temperature_c=36.000 crossed threshold 33.0", 36.0)
    context.process_note("Checked node-01 just now: no smoke, no burning smell, no sparking.",
                         notify=False)
    ctx = context.correlate("node-01")
    assert ctx["priority"] == ctx["sensor_priority"] == "high"


def test_uncertain_text_is_shown_but_not_used_for_priority(temp_db):
    _alert_now("node-01", "Statistical outlier in temperature_c: 31.50", 31.5)
    context.process_note("Smoke near the node-01 panel", notify=False)  # no time -> uncertain
    ctx = context.correlate("node-01")
    assert ctx["priority"] == "medium"
    assert ctx["uncertain_evidence"] and not ctx["text_evidence"]


def test_text_only_report_creates_advisory_alert(temp_db):
    out = context.process_note("node-02 is sparking right now", notify=False)
    ca = out["contextual_alert"]
    assert ca["sensor_priority"] == "info"
    assert ca["priority"] == "high"
    assert db.fetch_contextual_alerts("node-02")[0]["id"] == ca["id"]


def test_note_is_stored_with_source_text(temp_db):
    out = context.process_note("Breaker on node-02 tripped twice last night", author="tester",
                               notify=False)
    note = db.fetch_notes("node-02")[0]
    assert note["id"] == out["note_id"]
    assert note["text"] == "Breaker on node-02 tripped twice last night"
    assert note["extraction"]["conditions"][0]["condition"] == "repeated_trips"


def test_empty_note_rejected(temp_db):
    with pytest.raises(ValueError):
        context.process_note("   ")


# --------------------------------------------------------------- integration
def test_ingestion_notes_endpoint(temp_db):
    from src.ingestion.api import app as ingestion_app
    client = TestClient(ingestion_app)
    resp = client.post("/notes", json={"text": "node-01 overheating 10 minutes ago",
                                       "source_type": "maintenance_note"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["extraction"]["association"]["node_id"] == "node-01"
    assert client.get("/notes", params={"node_id": "node-01"}).json()[0]["id"] == body["note_id"]


def test_dashboard_context_flow(temp_db):
    from src.webapp.app import app as web_app
    with TestClient(web_app) as client:
        assert client.get("/context").status_code == 200
        resp = client.post("/context", data={"text": "Sparking at node-01 right now", "node_id": ""},
                           follow_redirects=False)
        assert resp.status_code == 303
        page = client.get(resp.headers["location"])
        assert "Sparking / arcing" in page.text
        assert "confirmed" in page.text

        dry = client.post("/api/nlp/extract", json={"text": "no smoke at node-02"}).json()
        assert dry["conditions"][0]["negated"] is True
        assert len(db.fetch_notes()) == 1  # dry run stores nothing

        ctx = client.get("/api/context/node-01").json()
        assert ctx["priority"] in context.PRIORITIES
        assert "nlp_notes_processed_total" in client.get("/metrics").text
        assert client.get("/realtime", params={"node_id": "node-01"}).status_code == 200


def test_stream_monitor_adds_context_once(temp_db):
    from src.realtime import stream_monitor
    stream_monitor._last_context.clear()
    assert stream_monitor.add_operational_context("node-01") is None  # no text -> nothing
    context.process_note("Burning smell at node-01 just now", notify=False)
    _alert_now("node-01", "Sudden change in temperature_c: 30.00 -> 36.00", 36.0, minutes_ago=0)
    before = len(db.fetch_contextual_alerts("node-01"))
    assert stream_monitor.add_operational_context("node-01")["priority"] == "high"
    assert stream_monitor.add_operational_context("node-01") is None  # de-duplicated
    assert len(db.fetch_contextual_alerts("node-01")) == before + 1
