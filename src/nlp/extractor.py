"""
NLP context extractor (patent draft section 6.4, FIG. 1 / FIG. 2).

Takes free operational text -- an operator report, maintenance note,
service record or incident description -- and extracts:

  * asset references  -> resolved against the node ids that actually report
                          readings ("node 1", "NODE-01", "sensor one" -> node-01)
  * conditions         -> burning odor, smoke, sparking, unusual heat, trips...
                          each with negation ("no smoke") and hedging
                          ("maybe a faint smell") detection
  * maintenance actions -> repair / replacement / tightening / isolation ...
                          with status: completed, planned, or not done
  * temporal info      -> "20 minutes ago", "at 2:30 pm", "last night",
                          "yesterday morning", ISO dates, present tense...
                          turned into a UTC interval with a confidence
  * equipment components mentioned (panel, socket, breaker, cable ...)

It then associates the text with an asset and a time interval and marks
that association `confirmed`, `uncertain` or `unassociated`. Uncertain
associations are shown to operators but never treated as confirmed
evidence by the alert service (src/nlp/context.py).

This is a deterministic, dependency-free (stdlib only) rule + lexicon
pipeline: tokenization, spelling normalization, regex/lexicon concept
matching, NegEx-style negation scoping and rule-based temporal
normalization. It needs no model download, so it runs identically in
Docker, CI and on the edge. The lexicon lives in src/nlp/lexicon.py.
"""
import difflib
import os
import re
from datetime import datetime, timedelta, timezone

from src.nlp import lexicon as lx

# Times in operator text are local. The dashboard displays IST, so that is
# the default; set LOCAL_UTC_OFFSET_MINUTES for another site.
LOCAL_TZ = timezone(timedelta(minutes=int(os.environ.get("LOCAL_UTC_OFFSET_MINUTES", "330"))))
# Lookback used when the text gives no usable time at all.
DEFAULT_LOOKBACK_HOURS = float(os.environ.get("NLP_DEFAULT_LOOKBACK_HOURS", "2"))

SOURCE_TYPES = {
    "operator_report": "Operator report",
    "maintenance_note": "Maintenance note",
    "service_record": "Service record",
    "incident_report": "Incident report",
}
RISK_LEVELS = ["none", "low", "medium", "high", "critical"]

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)*")
_SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]?")


# ------------------------------------------------------------------ helpers
def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def _local_str(dt: datetime) -> str:
    return dt.astimezone(LOCAL_TZ).strftime("%Y-%m-%d %H:%M")


def normalize_spelling(text: str) -> tuple[str, list]:
    """Lower-cases and fixes likely typos of domain words ("burnig" ->
    "burning"), returning the normalized text and the corrections made."""
    lowered = text.lower()
    corrections = []
    vocab = set(lx.SPELLING_VOCAB)

    def fix(match):
        word = match.group(0)
        if len(word) < 5 or word in vocab or not word.isalpha():
            return word
        close = difflib.get_close_matches(word, lx.SPELLING_VOCAB, n=1, cutoff=0.86)
        if close:
            corrections.append({"from": word, "to": close[0]})
            return close[0]
        return word

    return re.sub(r"[a-z]+", fix, lowered), corrections


def _clause_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    """Start/end of the clause holding [start, end): bounded by sentence
    punctuation and scope breakers such as 'but', ',' or ';'."""
    sent_start = max(text.rfind(c, 0, start) for c in ".!?\n") + 1
    sent_end_candidates = [i for i in (text.find(c, end) for c in ".!?\n") if i != -1]
    sent_end = min(sent_end_candidates) if sent_end_candidates else len(text)
    left = sent_start
    for m in re.finditer(lx.SCOPE_BREAKERS, text[sent_start:start]):
        left = sent_start + m.end()
    right = sent_end
    m = re.search(lx.SCOPE_BREAKERS, text[end:sent_end])
    if m:
        right = end + m.start()
    return left, right


def _modifiers(text: str, start: int, end: int) -> dict:
    """Negation and hedging for the mention at [start, end)."""
    left, right = _clause_bounds(text, start, end)
    before = _TOKEN_RE.findall(text[left:start])[-lx.NEGATION_WINDOW:]
    negated = any(t in lx.NEGATION_CUES or t.endswith("n't") for t in before)
    if not negated and re.search(lx.POST_NEGATION, text[end:right]):
        negated = True
    hedged = any(t in lx.HEDGE_CUES for t in _TOKEN_RE.findall(text[left:right]))
    return {"negated": negated, "hedged": hedged, "clause": text[left:right].strip()}


def _sentence_of(original: str, normalized: str, start: int) -> str:
    """The original-text sentence containing a match, as a source reference."""
    for m in _SENTENCE_RE.finditer(normalized):
        if m.start() <= start < m.end():
            return original[m.start():m.end()].strip()
    return original.strip()


def _claim(spans: list, start: int, end: int) -> bool:
    if any(start < e and end > s for s, e in spans):
        return False
    spans.append((start, end))
    return True


# --------------------------------------------------------------- conditions
def extract_conditions(text: str, original: str, completed_spans: list | None = None) -> list:
    """completed_spans: text spans of completed maintenance actions. A
    condition in the same clause as one ("replaced the scorched socket",
    "tightened a loose terminal") is marked resolved: shown as history,
    not counted as an active risk."""
    spans, found = [], {}
    completed_spans = completed_spans or []
    for key, spec in lx.CONDITIONS.items():
        for pattern in spec["patterns"]:
            for m in re.finditer(pattern, text):
                if not _claim(spans, m.start(), m.end()):
                    continue
                mod = _modifiers(text, m.start(), m.end())
                left, right = _clause_bounds(text, m.start(), m.end())
                mention = {
                    "term": m.group(0),
                    "negated": mod["negated"],
                    "hedged": mod["hedged"],
                    "resolved": any(left <= s and e <= right for s, e in completed_spans),
                    "source_text": _sentence_of(original, text, m.start()),
                }
                entry = found.setdefault(key, {
                    "condition": key, "label": spec["label"], "severity": spec["severity"],
                    "params": spec["params"], "guidance": spec["guidance"], "mentions": [],
                })
                entry["mentions"].append(mention)
    out = []
    for entry in found.values():
        affirmed = [mm for mm in entry["mentions"] if not mm["negated"]]
        current = [mm for mm in affirmed if not mm["resolved"]]
        entry["negated"] = not affirmed
        entry["resolved"] = bool(affirmed) and not current
        entry["active"] = bool(current)
        entry["certainty"] = (
            0.0 if not current
            else 0.5 if all(mm["hedged"] for mm in current) else 1.0
        )
        out.append(entry)
    out.sort(key=lambda e: (not e["active"], e["negated"], -e["severity"]))
    return out


# ------------------------------------------------------------------ actions
def extract_actions(text: str, original: str) -> list:
    spans, out = [], []
    seen = set()
    for key, spec in lx.ACTIONS.items():
        for pattern in spec["patterns"]:
            for m in re.finditer(pattern, text):
                if not _claim(spans, m.start(), m.end()):
                    continue
                mod = _modifiers(text, m.start(), m.end())
                left, _ = _clause_bounds(text, m.start(), m.end())
                before = text[left:m.start()]
                if mod["negated"]:
                    status = "not_done"
                elif re.search(lx.PLANNED_CUES, before):
                    status = "planned"
                elif m.group(0).endswith("ed") or re.search(lx.COMPLETED_CUES, mod["clause"]):
                    status = "completed"
                else:
                    status = "mentioned"
                if (key, status) in seen:
                    continue
                seen.add((key, status))
                out.append({
                    "action": key, "label": spec["label"], "term": m.group(0),
                    "status": status, "span": [m.start(), m.end()],
                    "source_text": _sentence_of(original, text, m.start()),
                })
    return out


def extract_components(text: str) -> list:
    comps = []
    for m in re.finditer(lx.COMPONENT_PATTERN, text):
        c = m.group(0)
        c = re.sub(r"(ies)$", "y", c) if c.endswith("ies") else re.sub(r"(?<=[^s])s$", "", c)
        if c not in comps:
            comps.append(c)
    return comps


# ------------------------------------------------------------------- assets
def _id_key(value: str) -> str:
    """'NODE-01' / 'node 1' / 'node_001' -> 'node1'."""
    s = re.sub(r"[^a-z0-9]", "", value.lower())
    return re.sub(r"0+(\d)", r"\1", s)


def _numeric(value: str) -> str | None:
    nums = re.findall(r"\d+", value)
    return str(int(nums[-1])) if nums else None


_ASSET_REF_RE = re.compile(
    r"\b(node|esp32|esp|sensor|device|asset|unit|meter)\s*(?:no\.?|number|#)?\s*[-_#:]?\s*"
    r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|[a-z]\d+)\b"
)


def resolve_asset(text: str, known_nodes: list, provided_node: str | None = None) -> dict:
    """Finds asset references in the text and resolves them to a known
    node id, with a confidence and the method used."""
    refs = []
    for node in known_nodes:
        if re.search(r"(?<![a-z0-9])" + re.escape(node.lower()) + r"(?![a-z0-9])", text):
            refs.append({"mention": node, "node_id": node, "confidence": 1.0, "method": "exact_id"})
    for m in _ASSET_REF_RE.finditer(text):
        kind, ident = m.group(1), m.group(2)
        if ident in lx.NUMBER_WORDS:
            ident = str(lx.NUMBER_WORDS[ident])
        key = _id_key(f"{kind}{ident}")
        match = next((n for n in known_nodes if _id_key(n) == key), None)
        conf, method = 0.9, "normalized_id"
        if match is None:
            num = _numeric(ident)
            same_num = [n for n in known_nodes if num is not None and _numeric(n) == num]
            if len(same_num) == 1:
                match, conf, method = same_num[0], 0.8, "numeric_match"
        if any(r["node_id"] == match and r["confidence"] >= conf for r in refs if match):
            continue
        refs.append({"mention": m.group(0), "node_id": match,
                     "confidence": conf if match else 0.0,
                     "method": method if match else "unresolved"})

    resolved = {r["node_id"] for r in refs if r["node_id"]}
    unresolved = [r["mention"] for r in refs if not r["node_id"]]
    notes = []
    if provided_node:
        if resolved and provided_node not in resolved:
            notes.append(f"text refers to {', '.join(sorted(resolved))} but the report was filed "
                         f"against {provided_node}")
            node, conf, method = provided_node, 0.5, "provided_conflict"
        else:
            node, conf, method = provided_node, 1.0, "provided"
    elif len(resolved) == 1:
        best = max((r for r in refs if r["node_id"]), key=lambda r: r["confidence"])
        node, conf, method = best["node_id"], best["confidence"], best["method"]
    elif len(resolved) > 1:
        best = max((r for r in refs if r["node_id"]), key=lambda r: r["confidence"])
        node, conf, method = best["node_id"], 0.5, "ambiguous"
        notes.append(f"several assets mentioned ({', '.join(sorted(resolved))}); "
                     f"associated with {node} provisionally")
    elif unresolved:
        node, conf, method = None, 0.0, "unknown_asset"
        notes.append(f"referenced asset(s) {', '.join(unresolved)} do not match any reporting node")
    elif len(known_nodes) == 1:
        node, conf, method = known_nodes[0], 0.5, "only_known_asset"
        notes.append("no asset named in the text; assumed the only reporting node")
    else:
        node, conf, method = None, 0.0, "none"
    return {"node_id": node, "asset_confidence": conf, "method": method,
            "references": refs, "notes": notes}


# ------------------------------------------------------------------ time
_UNIT_RE = r"(sec(ond)?s?|min(ute)?s?|h(ou)?rs?|hours?|days?|weeks?)"
_NUM_RE = r"(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|" \
          r"twenty|thirty|forty|forty-five|few|couple|several)"
_PARTS_OF_DAY = {
    "morning": (6, 12), "afternoon": (12, 17), "evening": (17, 21), "night": (19, 30),
}


def _unit_delta(n: float, unit: str) -> timedelta:
    if unit.startswith("sec"):
        return timedelta(seconds=n)
    if unit.startswith("min"):
        return timedelta(minutes=n)
    if unit.startswith("h"):
        return timedelta(hours=n)
    if unit.startswith("day"):
        return timedelta(days=n)
    return timedelta(weeks=n)


def _num(word: str) -> float:
    return float(word) if word.isdigit() else float(lx.NUMBER_WORDS.get(word, 1))


def extract_time(text: str, reference: datetime) -> dict:
    """Normalizes the temporal expression(s) in the text to a UTC interval.
    Picks the most specific expression; falls back to an assumed lookback
    window with low confidence when the text has no time at all."""
    ref = reference.astimezone(timezone.utc)
    ref_local = ref.astimezone(LOCAL_TZ)
    today = ref_local.replace(hour=0, minute=0, second=0, microsecond=0)

    def result(start, end, conf, basis, expression):
        start, end = min(start, ref), min(end, ref)
        if start > end:
            start = end
        return {"start": _iso(start), "end": _iso(end), "confidence": conf, "basis": basis,
                "expression": expression,
                "display": f"{_local_str(start)} – {_local_str(end)[-5:]}"
                           if start.date() == end.date() else
                           f"{_local_str(start)} – {_local_str(end)}"}

    # Day anchor: an explicit date, "yesterday", "today".
    day, day_expr, day_conf = None, None, 0.0
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", text) or \
        re.search(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", text)
    if m:
        try:
            if "-" in m.group(0):
                y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            else:  # dd/mm/yyyy (Indian / European order)
                d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            day, day_expr, day_conf = today.replace(year=y, month=mo, day=d), m.group(0), 0.95
        except ValueError:
            pass
    if day is None and re.search(r"\byesterday\b", text):
        day, day_expr, day_conf = today - timedelta(days=1), "yesterday", 0.6
    if day is None and re.search(r"\b(today|earlier today|this (morning|afternoon|evening))\b", text):
        day, day_expr, day_conf = today, "today", 0.55

    # 1. Clock time ("at 2:30 pm", "around 14:05", "9am").
    m = re.search(r"\b(\d{1,2}):(\d{2})\s*(am|pm|a\.m\.|p\.m\.)?", text) or \
        re.search(r"\b(\d{1,2})()\s*(am|pm|a\.m\.|p\.m\.)", text)
    if m:
        h, mi, ap = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").replace(".", "")
        if ap == "pm" and h < 12:
            h += 12
        if ap == "am" and h == 12:
            h = 0
        if h < 24 and mi < 60:
            base = day or today
            dt = base.replace(hour=h, minute=mi)
            if day is None and dt > ref_local + timedelta(minutes=5):
                dt -= timedelta(days=1)
            conf = 0.95 if day_conf >= 0.95 else 0.85
            expr = f"{day_expr} {m.group(0).strip()}" if day_expr else m.group(0).strip()
            return result(dt - timedelta(minutes=15), dt + timedelta(minutes=15), conf,
                          "clock time", expr)

    # 2. "20 minutes ago", "an hour back", "half an hour ago".
    m = re.search(r"\bhalf an hour (ago|back|earlier)\b", text)
    if m:
        dt = ref - timedelta(minutes=30)
        return result(dt - timedelta(minutes=10), dt + timedelta(minutes=10), 0.8,
                      "relative", m.group(0))
    m = re.search(rf"\b{_NUM_RE}\s+(of\s+)?{_UNIT_RE}\s+(ago|back|earlier)\b", text)
    if m:
        delta = _unit_delta(_num(m.group(1)), m.group(3))
        tol = max(timedelta(minutes=5), delta * 0.2)
        return result(ref - delta - tol, ref - delta + tol, 0.8, "relative", m.group(0))

    # 3. Ranges: "for the past 2 hours", "since yesterday", "since 10 am" handled above.
    m = re.search(rf"\b(for|over|in) the (past|last)\s+{_NUM_RE}?\s*(of\s+)?{_UNIT_RE}\b", text)
    if m:
        n = _num(m.group(3)) if m.group(3) else 1
        return result(ref - _unit_delta(n, m.group(5)), ref, 0.75, "range", m.group(0))
    m = re.search(r"\bsince (yesterday|this (morning|afternoon|evening)|last night|morning)\b", text)
    if m:
        what = m.group(1)
        if what == "yesterday":
            start = today - timedelta(days=1)
        elif what == "last night":
            start = today - timedelta(days=1) + timedelta(hours=19)
        else:
            start = today + timedelta(hours=_PARTS_OF_DAY[what.split()[-1]][0])
        return result(start, ref, 0.7, "range", m.group(0))

    # 4. Parts of day ("this morning", "yesterday evening", "last night", "tonight").
    m = re.search(r"\b(last night|tonight|overnight)\b", text)
    if m:
        start = today - timedelta(days=1) + timedelta(hours=19) if m.group(1) != "tonight" \
            else today + timedelta(hours=19)
        return result(start, start + timedelta(hours=11), 0.65, "part of day", m.group(0))
    m = re.search(r"\b(this|yesterday|in the)\s+(morning|afternoon|evening|night)\b", text)
    if m:
        base = today - timedelta(days=1) if m.group(1) == "yesterday" else (day or today)
        h0, h1 = _PARTS_OF_DAY[m.group(2)]
        return result(base + timedelta(hours=h0), base + timedelta(hours=h1), 0.65,
                      "part of day", m.group(0))

    # 5. A bare day.
    if day is not None:
        return result(day, day + timedelta(days=1), min(day_conf, 0.6), "day", day_expr)

    # 6. "now" / present tense: the condition is ongoing at report time.
    m = re.search(r"\b(just now|right now|currently|at the moment|at present|ongoing|still|now)\b",
                  text)
    if m:
        return result(ref - timedelta(minutes=15), ref, 0.9, "present", m.group(0))
    m = re.search(r"\b(is|are|am|keeps?|smells|feels|looks|seems|sounds|"
                  r"there'?s|there is|there are|can (smell|see|hear|feel))\b", text)
    if m:
        return result(ref - timedelta(minutes=30), ref, 0.6, "present tense", m.group(0))

    return result(ref - timedelta(hours=DEFAULT_LOOKBACK_HOURS), ref, 0.3,
                  "assumed (no time in text)", None)


# --------------------------------------------------------------------- main
def _text_risk(conditions: list) -> str:
    active = [c for c in conditions if c["active"]]
    if not active:
        return "none"
    effective = [c["severity"] - (1 if c["certainty"] < 1 else 0) for c in active]
    level = min(4, max(0, max(effective) - 1))  # severity 5 -> critical ... 2 -> low
    if level < 4 and sum(1 for e in effective if e >= 3) >= 3:
        level += 1  # several independent serious symptoms reinforce each other
    return RISK_LEVELS[level]


def _summary(source_type, assoc, conditions, actions, interval) -> str:
    who = SOURCE_TYPES.get(source_type, "Report")
    asset = assoc["node_id"] or "unassociated asset"
    parts = [f"{who} for {asset} ({assoc['status']})"]
    active = [c["label"].lower() + (" (possible)" if c["certainty"] < 1 else "")
              for c in conditions if c["active"]]
    ruled_out = [c["label"].lower() for c in conditions if c["negated"]]
    resolved = [c["label"].lower() for c in conditions if c["resolved"]]
    parts.append("reports " + ", ".join(active) if active else "no active risk condition reported")
    if ruled_out:
        parts.append("rules out " + ", ".join(ruled_out))
    if resolved:
        parts.append("addressed by maintenance: " + ", ".join(resolved))
    if actions:
        done = [f"{a['label'].lower()} ({a['status'].replace('_', ' ')})" for a in actions]
        parts.append("maintenance: " + ", ".join(done))
    parts.append(f"time {interval['display']} ({interval['basis']})")
    return "; ".join(parts) + "."


def extract(text: str, known_nodes: list | None = None, provided_node: str | None = None,
            source_type: str = "operator_report", reference_time: datetime | None = None) -> dict:
    """Runs the full extractor and the asset/time association. Pure
    function: does not touch the database."""
    known_nodes = known_nodes or []
    reference_time = reference_time or datetime.now(timezone.utc)
    if reference_time.tzinfo is None:
        reference_time = reference_time.replace(tzinfo=LOCAL_TZ)
    normalized, corrections = normalize_spelling(text)

    actions = extract_actions(normalized, text)
    completed = [a["span"] for a in actions if a["status"] == "completed"]
    conditions = extract_conditions(normalized, text, completed)
    components = extract_components(normalized)
    asset = resolve_asset(normalized, known_nodes, provided_node)
    interval = extract_time(normalized, reference_time)

    if asset["node_id"] is None:
        status = "unassociated"
    elif asset["asset_confidence"] >= 0.8 and interval["confidence"] >= 0.5:
        status = "confirmed"
    else:
        status = "uncertain"
    reasons = list(asset["notes"])
    if asset["node_id"] and interval["confidence"] < 0.5:
        reasons.append("no usable time in the text; event time assumed")
    association = {
        "node_id": asset["node_id"], "asset_confidence": asset["asset_confidence"],
        "asset_method": asset["method"], "time_confidence": interval["confidence"],
        "status": status, "reasons": reasons,
    }
    return {
        "source_type": source_type,
        "conditions": conditions,
        "actions": actions,
        "components": components,
        "asset": asset,
        "time": interval,
        "association": association,
        "text_risk": _text_risk(conditions),
        "spelling_corrections": corrections,
        "summary": _summary(source_type, association, conditions, actions, interval),
    }
