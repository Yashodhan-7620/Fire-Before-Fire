"""
Remote isolation of connected nodes (SIMULATED).

Every node sits on a circuit protected by an MCB in the distribution
panel. For safety the remote switch acts on that MCB (it trips the
breaker upstream) rather than on the appliance itself -- isolating at the
panel de-energises the whole circuit, including faulty wiring/sockets
between the panel and the load, and does not depend on the appliance's
own (possibly damaged) electronics.

Only circuits fitted with a remote-trip MCB (motorised / shunt-trip
breaker with a network controller) can be switched off from here.
Conventional MCBs -- like the one feeding node-01's plain bulb -- have no
actuator, so they are shown as "manual isolation only".

Two control modes per node:
  * manual      -- only an operator can trip / reset the MCB from this page.
  * autonomous  -- the system trips the MCB itself when the danger rule
                   below is met. It NEVER re-energises a circuit: a reset
                   after any trip is always an operator action.

Danger rule (autonomous trip):
  threshold crossed (forecast >= 100% of a limit) AND NLP contextual
  priority >= HIGH, or NLP contextual priority == CRITICAL on its own.

THIS IS A FEATURE DEMONSTRATION. No actuator is provisioned in the real
installation: commands are recorded in the audit log and reflected on the
page, but nothing is physically switched. node-01 uses its real
telemetry, forecasts and NLP context; node-02..node-11 are illustrative
nodes with fixed simulated risk values.
"""
from datetime import datetime, timezone

from src.db.models import get_conn

PRIORITIES = ["info", "low", "medium", "high", "critical"]

# --------------------------------------------------------------- registry
REAL_NODE = {
    "node_id": "node-01", "name": "Lab bench lamp", "location": "Lab, bench 1",
    "load": "Incandescent bulb (not smart, no cloud link)",
    "mcb": "MCB-L1 · 6 A conventional", "remote_trip": False, "simulated": False,
    "default_mode": "manual",
    "limitation": ("The bulb is not a smart or cloud-connected device and its circuit has a "
                   "conventional MCB with no remote-trip actuator, so it cannot be switched off "
                   "from here. Isolate it manually at the panel (MCB-L1)."),
}

# Illustrative nodes: fixed simulated risk so the page shows every state.
DEMO_NODES = [
    ("node-02", "Server rack PDU", "Server room", "Rack power distribution unit",
     "MCB-S2 · 16 A shunt-trip", True, "autonomous", 72.0, "low"),
    ("node-03", "Induction hob", "Canteen kitchen", "3 kW induction cooktop",
     "MCB-K1 · 20 A motorised", True, "autonomous", 88.5, "medium"),
    ("node-04", "Air compressor", "Workshop", "Compressor motor",
     "MCB-W3 · 16 A shunt-trip", True, "manual", 64.0, "info"),
    ("node-05", "EV charger bay", "Parking B2", "7 kW AC charger",
     "MCB-P1 · 32 A motorised", True, "autonomous", 104.2, "high"),
    ("node-06", "Office AC unit", "Office floor 2", "Split air conditioner",
     "MCB-O4 · 16 A shunt-trip", True, "manual", 91.0, "medium"),
    ("node-07", "Corridor lighting", "Ground floor", "LED tube lights",
     "MCB-G2 · 6 A conventional", False, "manual", 35.0, "info"),
    ("node-08", "Water heater", "Pantry", "2 kW storage geyser",
     "MCB-K3 · 16 A conventional", False, "manual", 102.5, "high"),
    ("node-09", "Store freezer", "Cold store", "Chest freezer",
     "MCB-C1 · 10 A shunt-trip", True, "autonomous", 58.0, "low"),
    ("node-10", "Pump house motor", "Utility block", "Borewell pump",
     "MCB-U1 · 20 A motorised", True, "autonomous", 79.0, "critical"),
    ("node-11", "Lift machine room", "Roof", "Lift controller panel",
     "MCB-R1 · 32 A shunt-trip", True, "manual", 47.0, "info"),
]


def registry() -> list:
    nodes = [dict(REAL_NODE)]
    for nid, name, loc, load, mcb, remote, mode, usage, prio in DEMO_NODES:
        nodes.append({
            "node_id": nid, "name": name, "location": loc, "load": load, "mcb": mcb,
            "remote_trip": remote, "simulated": True, "default_mode": mode,
            "sim_usage_pct": usage, "sim_priority": prio,
            "limitation": None if remote else (
                "Conventional MCB without a remote-trip actuator -- manual isolation at the "
                "panel only."),
        })
    return nodes


def _node(node_id: str) -> dict | None:
    return next((n for n in registry() if n["node_id"] == node_id), None)


# ------------------------------------------------------------------ storage
_SCHEMA = """
CREATE TABLE IF NOT EXISTS breaker_state (
    node_id TEXT PRIMARY KEY,
    mcb_state TEXT NOT NULL,          -- on | off
    mode TEXT NOT NULL,               -- manual | autonomous
    updated_at TEXT NOT NULL,
    updated_by TEXT NOT NULL          -- operator | system | default
);
CREATE TABLE IF NOT EXISTS breaker_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    node_id TEXT NOT NULL,
    action TEXT NOT NULL,             -- trip | reset | mode_manual | mode_autonomous | blocked
    actor TEXT NOT NULL,              -- operator | system
    reason TEXT
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def init() -> None:
    conn = get_conn()
    conn.executescript(_SCHEMA)
    for n in registry():
        conn.execute(
            "INSERT OR IGNORE INTO breaker_state VALUES (?, 'on', ?, ?, 'default')",
            (n["node_id"], n["default_mode"], _now()),
        )
    conn.commit()
    conn.close()


def _states() -> dict:
    conn = get_conn()
    rows = conn.execute("SELECT * FROM breaker_state").fetchall()
    conn.close()
    return {r["node_id"]: dict(r) for r in rows}


def _log(conn, node_id, action, actor, reason=None):
    conn.execute(
        "INSERT INTO breaker_events (ts, node_id, action, actor, reason) VALUES (?, ?, ?, ?, ?)",
        (_now(), node_id, action, actor, reason),
    )


def events(limit: int = 25) -> list:
    conn = get_conn()
    rows = conn.execute("SELECT * FROM breaker_events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# --------------------------------------------------------------- risk input
def _real_risk(node_id: str) -> dict:
    """Live forecast + NLP context for the physical node."""
    from src.webapp import services  # local import: services loads MLflow
    result = services.realtime_inference(node_id) or {}
    preds = result.get("predictions") or {}
    usage = max((p["predicted"] / p["threshold"] * 100 for p in preds.values()
                 if p.get("threshold")), default=None)
    ctx = services.node_context(node_id, preds) or {}
    return {
        "usage_pct": None if usage is None else round(usage, 1),
        "crossed": any(p.get("crossed") for p in preds.values()),
        "priority": ctx.get("priority", "info"),
        "explanation": ctx.get("explanation"),
        "source": "live" if preds else "no live forecast",
    }


def _sim_risk(node: dict) -> dict:
    usage = node["sim_usage_pct"]
    return {"usage_pct": usage, "crossed": usage >= 100, "priority": node["sim_priority"],
            "explanation": None, "source": "simulated"}


def danger_reason(risk: dict) -> str | None:
    """Returns why the danger rule fires, or None."""
    p = PRIORITIES.index(risk["priority"]) if risk["priority"] in PRIORITIES else 0
    if p >= PRIORITIES.index("critical"):
        return "NLP contextual priority CRITICAL"
    if risk["crossed"] and p >= PRIORITIES.index("high"):
        return (f"threshold crossed ({risk['usage_pct']}% of limit) and NLP contextual "
                f"priority {risk['priority'].upper()}")
    return None


def _risk(node: dict) -> dict:
    try:
        return _sim_risk(node) if node["simulated"] else _real_risk(node["node_id"])
    except Exception as e:  # noqa: BLE001 - a risk read failure must not break the page
        return {"usage_pct": None, "crossed": False, "priority": "info",
                "explanation": None, "source": f"unavailable ({type(e).__name__})"}


# ----------------------------------------------------------------- actions
class SwitchError(ValueError):
    pass


def trip(node_id: str, actor: str = "operator", reason: str | None = None) -> None:
    node = _node(node_id)
    if node is None:
        raise SwitchError(f"unknown node {node_id}")
    conn = get_conn()
    if not node["remote_trip"]:
        _log(conn, node_id, "blocked", actor, "no remote-trip MCB on this circuit; "
             "isolate manually at the panel")
        conn.commit()
        conn.close()
        raise SwitchError(f"{node_id} has no remote-trip MCB")
    conn.execute("UPDATE breaker_state SET mcb_state='off', updated_at=?, updated_by=? "
                 "WHERE node_id=?", (_now(), actor, node_id))
    _log(conn, node_id, "trip", actor, reason or "manual trip by operator")
    conn.commit()
    conn.close()


def reset(node_id: str) -> None:
    """Re-energise: operator only -- the system never resets a breaker."""
    node = _node(node_id)
    if node is None or not node["remote_trip"]:
        raise SwitchError(f"{node_id} cannot be reset remotely")
    conn = get_conn()
    conn.execute("UPDATE breaker_state SET mcb_state='on', updated_at=?, updated_by='operator' "
                 "WHERE node_id=?", (_now(), node_id))
    _log(conn, node_id, "reset", "operator", "operator reset after inspection")
    conn.commit()
    conn.close()


def set_mode(node_id: str, mode: str) -> None:
    node = _node(node_id)
    if node is None or mode not in ("manual", "autonomous"):
        raise SwitchError("invalid node or mode")
    if mode == "autonomous" and not node["remote_trip"]:
        raise SwitchError(f"{node_id} has no remote-trip MCB; autonomous mode unavailable")
    conn = get_conn()
    conn.execute("UPDATE breaker_state SET mode=?, updated_at=?, updated_by='operator' "
                 "WHERE node_id=?", (mode, _now(), node_id))
    _log(conn, node_id, f"mode_{mode}", "operator")
    conn.commit()
    conn.close()


def evaluate_all() -> list:
    """Autonomous safety check: trips every remote-capable MCB in
    autonomous mode whose danger rule fires. Returns the node ids tripped."""
    states, tripped = _states(), []
    for node in registry():
        st = states.get(node["node_id"])
        if not st or st["mode"] != "autonomous" or st["mcb_state"] != "on":
            continue
        reason = danger_reason(_risk(node))
        if reason and node["remote_trip"]:
            trip(node["node_id"], actor="system", reason=f"autonomous trip: {reason}")
            tripped.append(node["node_id"])
    return tripped


def overview() -> list:
    states = _states()
    rows = []
    for node in registry():
        risk = _risk(node)
        rows.append({**node, "state": states.get(node["node_id"], {}), "risk": risk,
                     "danger": danger_reason(risk)})
    return rows
