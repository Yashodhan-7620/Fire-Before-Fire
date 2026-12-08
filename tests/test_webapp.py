import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from src.webapp.app import app

# Use the client as a context manager so startup events (init_db) run.
client = TestClient(app)
client.__enter__()


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_dashboard_page_renders():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Dashboard" in resp.text


def test_ingestion_page_renders():
    resp = client.get("/ingestion")
    assert resp.status_code == 200
    assert "Ingestion" in resp.text


def test_drift_page_renders():
    resp = client.get("/drift")
    assert resp.status_code == 200
    assert "Drift Detection" in resp.text


def test_batch_page_renders():
    resp = client.get("/batch")
    assert resp.status_code == 200
    assert "Batch Inference" in resp.text


def test_realtime_page_renders():
    resp = client.get("/realtime")
    assert resp.status_code == 200
    assert "Real-time Inference" in resp.text


def test_drift_check_api():
    resp = client.post("/api/drift/check")
    assert resp.status_code == 200
    assert "status" in resp.json()


def test_metrics_endpoint_exposes_prometheus_format():
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "drift_checks_total" in resp.text


def test_switches_page_renders():
    resp = client.get("/switches")
    assert resp.status_code == 200
    assert "Remote Switching" in resp.text
    assert "Simulation only" in resp.text
    assert "node-01" in resp.text and "node-11" in resp.text


def test_switch_rules():
    from src.webapp import switches

    # node-01's plain bulb sits on a conventional MCB: no remote trip, no autonomous mode.
    resp = client.post("/switches/node-01/trip", follow_redirects=False)
    assert resp.status_code == 303 and "no%20remote-trip" in resp.headers["location"].replace(" ", "%20")
    assert switches._states()["node-01"]["mcb_state"] == "on"

    # Danger rule: crossed + HIGH, or CRITICAL alone; crossed + MEDIUM is not enough.
    assert switches.danger_reason({"usage_pct": 104, "crossed": True, "priority": "high"})
    assert switches.danger_reason({"usage_pct": 50, "crossed": False, "priority": "critical"})
    assert not switches.danger_reason({"usage_pct": 104, "crossed": True, "priority": "medium"})

    # Autonomous mode trips a capable node in danger; only an operator resets it.
    switches.reset("node-05") if switches._states()["node-05"]["mcb_state"] == "off" else None
    switches.set_mode("node-05", "autonomous")
    assert "node-05" in switches.evaluate_all()
    assert switches._states()["node-05"]["mcb_state"] == "off"
    assert "node-05" not in switches.evaluate_all()  # never re-trips / re-energises itself
    switches.reset("node-05")
    assert switches._states()["node-05"]["mcb_state"] == "on"
