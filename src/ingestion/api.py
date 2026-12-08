"""
Data intake service.
The ESP32 firmware POSTs a JSON reading here every ~5s. This is the
"data collection" stage of the MLOps lifecycle: every reading is
persisted immediately and untouched (raw), so preprocessing always
starts from a full, replayable history.

It also accepts operational text (operator reports, maintenance notes,
service records, incident reports) on /notes -- the second input
channel of the system. Each note is run through the NLP context
extractor, associated with an asset and time interval, stored with its
source text, and correlated with that node's telemetry alerts.

Run:
    uvicorn src.ingestion.api:app --host 0.0.0.0 --port 8000
"""
import sys
from datetime import datetime
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from src.db.models import fetch_notes, init_db, insert_reading  # noqa: E402
from src.nlp.context import process_note  # noqa: E402

app = FastAPI(title="Sensor Ingestion API")
init_db()


class Reading(BaseModel):
    node_id: str
    temperature_c: float
    voltage_v: float
    current_a: float
    power_w: float
    kwh: float


class Note(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000,
                      examples=["Burning smell near node-01 panel about 20 minutes ago, no smoke."])
    node_id: str | None = Field(None, description="Asset the note was filed against, if known")
    source_type: str = Field("operator_report", description=(
        "operator_report | maintenance_note | service_record | incident_report"))
    author: str | None = None
    observed_at: datetime | None = Field(
        None, description="When the text was written/observed; relative times "
                          "('20 minutes ago') are resolved against it. Defaults to now.")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest(reading: Reading):
    insert_reading(
        node_id=reading.node_id,
        temperature_c=reading.temperature_c,
        voltage_v=reading.voltage_v,
        current_a=reading.current_a,
        power_w=reading.power_w,
        kwh=reading.kwh,
    )
    return {"status": "stored"}


@app.post("/notes")
def ingest_note(note: Note):
    try:
        result = process_note(note.text, node_id=note.node_id, source_type=note.source_type,
                              author=note.author, observed_at=note.observed_at)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {"status": "stored", **result}


@app.get("/notes")
def list_notes(node_id: str | None = None, limit: int = 50):
    return fetch_notes(node_id, limit=min(max(limit, 1), 500))
