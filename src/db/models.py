"""
SQLite schema + thin data-access layer.
Local deployment keeps this simple: SQLite is enough for one/few nodes.
Swap DB_PATH / the connection string for Postgres later without changing
the pipeline code much, since all access goes through this module.
"""
import json
import os
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

# SENSOR_DB_PATH lets tests (or a second deployment) point at a separate DB.
DB_PATH = Path(os.environ.get(
    "SENSOR_DB_PATH",
    Path(__file__).resolve().parent.parent.parent / "data" / "sensor_data.db",
))

SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    node_id TEXT NOT NULL,
    ts TEXT NOT NULL,              -- ISO8601 UTC timestamp
    temperature_c REAL,
    voltage_v REAL,
    current_a REAL,
    power_w REAL,
    kwh REAL
);
CREATE INDEX IF NOT EXISTS idx_readings_ts ON readings(ts);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    node_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    source TEXT NOT NULL,          -- 'realtime' or 'batch_forecast'
    reason TEXT NOT NULL,
    value REAL
);
CREATE INDEX IF NOT EXISTS idx_alerts_node_ts ON alerts(node_id, ts);

-- Operational text (operator reports, maintenance notes, service records,
-- incident descriptions) plus what the NLP context extractor got out of it.
-- The raw text is kept unchanged so every extraction stays reviewable.
CREATE TABLE IF NOT EXISTS operational_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    submitted_ts TEXT NOT NULL,        -- when the text was received (UTC)
    source_type TEXT NOT NULL,         -- operator_report | maintenance_note |
                                       -- service_record | incident_report
    author TEXT,
    text TEXT NOT NULL,
    node_id TEXT,                      -- associated asset (NULL = unassociated)
    asset_confidence REAL,
    association_status TEXT NOT NULL,  -- confirmed | uncertain | unassociated
    event_start TEXT,                  -- associated time interval (UTC)
    event_end TEXT,
    time_confidence REAL,
    text_risk TEXT,                    -- none | low | medium | high | critical
    summary TEXT,
    extraction_json TEXT NOT NULL      -- full extractor output
);
CREATE INDEX IF NOT EXISTS idx_notes_node ON operational_notes(node_id, event_end);

-- Alert-service output: one prioritized, explained alert that ties the
-- telemetry / forecast evidence to the associated operational text.
CREATE TABLE IF NOT EXISTS contextual_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    node_id TEXT NOT NULL,
    trigger TEXT NOT NULL,             -- realtime | note | forecast
    priority TEXT NOT NULL,            -- info | low | medium | high | critical
    sensor_priority TEXT NOT NULL,     -- priority from sensor/forecast evidence alone
    explanation TEXT NOT NULL,
    evidence_json TEXT NOT NULL
);
"""


def get_conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()


def insert_reading(
    node_id: str, temperature_c: float, voltage_v: float,
    current_a: float, power_w: float, kwh: float,
):
    conn = get_conn()
    conn.execute(
        """INSERT INTO readings (node_id, ts, temperature_c, voltage_v, current_a, power_w, kwh)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (node_id, datetime.now(timezone.utc).isoformat(), temperature_c,
         voltage_v, current_a, power_w, kwh),
    )
    conn.commit()
    conn.close()


def insert_alert(node_id: str, source: str, reason: str, value: float):
    conn = get_conn()
    conn.execute(
        """INSERT INTO alerts (node_id, ts, source, reason, value)
           VALUES (?, ?, ?, ?, ?)""",
        (node_id, datetime.now(timezone.utc).isoformat(), source, reason, value),
    )
    conn.commit()
    conn.close()


def insert_note(source_type: str, author: str | None, text: str, extraction: dict) -> int:
    assoc = extraction.get("association", {})
    interval = extraction.get("time", {})
    conn = get_conn()
    cur = conn.execute(
        """INSERT INTO operational_notes
           (submitted_ts, source_type, author, text, node_id, asset_confidence,
            association_status, event_start, event_end, time_confidence,
            text_risk, summary, extraction_json)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (datetime.now(timezone.utc).isoformat(), source_type, author, text,
         assoc.get("node_id"), assoc.get("asset_confidence"),
         assoc.get("status", "unassociated"), interval.get("start"), interval.get("end"),
         interval.get("confidence"), extraction.get("text_risk"), extraction.get("summary"),
         json.dumps(extraction)),
    )
    conn.commit()
    note_id = cur.lastrowid
    conn.close()
    return note_id


def _note_row(row) -> dict:
    d = dict(row)
    d["extraction"] = json.loads(d.pop("extraction_json") or "{}")
    return d


def fetch_notes(node_id: str | None = None, limit: int = 50) -> list:
    conn = get_conn()
    if node_id:
        rows = conn.execute(
            "SELECT * FROM operational_notes WHERE node_id = ? ORDER BY id DESC LIMIT ?",
            (node_id, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM operational_notes ORDER BY id DESC LIMIT ?", (limit,),
        ).fetchall()
    conn.close()
    return [_note_row(r) for r in rows]


def fetch_alerts(node_id: str, since_iso: str, until_iso: str, limit: int = 500) -> list:
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM alerts WHERE node_id = ? AND ts >= ? AND ts <= ? ORDER BY id DESC LIMIT ?",
        (node_id, since_iso, until_iso, limit),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def insert_contextual_alert(node_id: str, trigger: str, priority: str,
                            sensor_priority: str, explanation: str, evidence: dict) -> int:
    conn = get_conn()
    cur = conn.execute(
        """INSERT INTO contextual_alerts
           (ts, node_id, trigger, priority, sensor_priority, explanation, evidence_json)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (datetime.now(timezone.utc).isoformat(), node_id, trigger, priority,
         sensor_priority, explanation, json.dumps(evidence, default=str)),
    )
    conn.commit()
    alert_id = cur.lastrowid
    conn.close()
    return alert_id


def fetch_contextual_alerts(node_id: str | None = None, limit: int = 20) -> list:
    conn = get_conn()
    if node_id:
        rows = conn.execute(
            "SELECT * FROM contextual_alerts WHERE node_id = ? ORDER BY id DESC LIMIT ?",
            (node_id, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM contextual_alerts ORDER BY id DESC LIMIT ?", (limit,),
        ).fetchall()
    conn.close()
    out = []
    for r in rows:
        d = dict(r)
        d["evidence"] = json.loads(d.pop("evidence_json") or "{}")
        out.append(d)
    return out


def list_node_ids() -> list:
    conn = get_conn()
    rows = conn.execute("SELECT DISTINCT node_id FROM readings ORDER BY node_id").fetchall()
    conn.close()
    return [r["node_id"] for r in rows]


def fetch_readings_df(since_iso: str | None = None):
    import pandas as pd
    conn = get_conn()
    query = "SELECT * FROM readings"
    params = ()
    if since_iso:
        query += " WHERE ts >= ?"
        params = (since_iso,)
    query += " ORDER BY ts ASC"
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()
    return df


if __name__ == "__main__":
    init_db()
    print(f"Initialized DB at {DB_PATH}")
