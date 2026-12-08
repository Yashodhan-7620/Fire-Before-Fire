# Fire / Short-Circuit Early-Warning System — IoT + MLOps

Detects anomalies in **voltage, current, power, and heat** from a sensor
node to predict and prevent short circuits, fires, and to schedule
maintenance before failure.

Two detection paths, as specified, plus an NLP context path:

1. **Batch path (end of day):** all readings from the day are used to
   retrain a forecasting model that predicts tomorrow's parameters; if
   a prediction crosses a threshold, a maintenance alert fires.
2. **Real-time path (continuous):** a lightweight statistical detector
   watches every incoming reading for a *sudden* rise or fall and
   alerts immediately, independent of the trained model.
3. **NLP operational-context path:** operator reports, maintenance
   notes, service records and incident descriptions ("burning smell
   near node 1 panel 10 minutes ago, no smoke") are parsed for the
   asset, the reported condition, maintenance actions and the time.
   The result is linked to that node and time window and correlated
   with its telemetry alerts and forecasts. This produces a
   **prioritized, explained alert**. Text can raise an alert's priority
   or explain it, but it **never cancels or lowers** an alert raised by
   a sensor rule.

The design follows the patent draft in
[`PATENT_APPLICATION_DRAFT.md`](PATENT_APPLICATION_DRAFT.md) and its
figures in [`patent-drawings/`](patent-drawings/): FIG. 1 (system
architecture), FIG. 2 (detection and contextual alert flow) and FIG. 3
(drift-triggered model refresh).

## Quick start (one command per step)

The fastest way to run the whole system — ingestion, serving, the web
dashboard, monitoring — is Docker Compose:

```bash
git clone https://github.com/Yashodhan-7620/Fire-Before-Fire.git   # 1. clone
cd Fire-Before-Fire                                                 # 2. enter the repo
cp .env.example .env                                                # 3. copy env defaults (optional: set ALERT_WEBHOOK_URL)
docker compose up --build                                           # 4. build + start every service
docker compose up -d --build
# only needed to retrain on the CSV:
docker compose run --rm -e RESAMPLE_FREQ=2min serving-api sh -c "python -m src.pipelines.preprocess && python -m src.pipelines.train"

docker compose up -d --build 
#is still the right command. The first time I ran it, the webapp image kept the old code. Running docker compose build and then 
docker compose up -d picked up the change.

#If a change doesn't show up, use the same two steps or 
docker compose up -d --build --force-recreate webapp.
Run docker compose restart webapp 
#after replacing mlflow.db or retraining, otherwise the batch page can show nothing.

#Stop only the webapp: 
docker compose stop webapp. 
#Start it again with 
docker compose start webapp.

#Stop everything: 
docker compose down. 
#Add -v only if you also want to delete volumes (Grafana's saved data).

#For firewall - keep running
docker compose logs -f ingestion-api
```

That's it — open:

| Service | URL |
|---|---|
| **Web dashboard** | http://localhost:8080 |
| Ingestion API docs | http://localhost:8000/docs |
| Serving API docs | http://localhost:8001/docs |
| MLflow UI | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana (`admin`/`admin`) | http://localhost:3000 |

To seed some data and train an initial model before you have real
sensor readings flowing in, run this once while the stack is up:

```bash
docker compose run --rm serving-api python -m src.pipelines.preprocess && docker compose run --rm serving-api python -m src.pipelines.train
```

Prefer running it without Docker? See the step-by-step sections below
(1–7) for firmware flashing, a plain Python/venv setup, Airflow,
DVC, and CI/CD details.

## Architecture

```
ESP32 sensor node (firmware/sensor_node.ino)
   │  DS18B20 temp, EmonLib volt/current, 
   │  HTTP POST every 2s
   ▼
Ingestion API (src/ingestion/api.py) ──► SQLite (src/db/models.py)
   │                                         │
   │                                         ├──► Real-time monitor (src/realtime/stream_monitor.py)
   │                                         │       pulls new rows, z-score + rate-of-change → alerts
   │                                         │       (+ operational context for the node, see below)
   │                                         │
Operational text ──► POST /notes (ingestion) or /context (dashboard)
 operator reports,     │
 maintenance notes     ▼
                     NLP context extractor (src/nlp/extractor.py)
                       asset · condition (with negation) · maintenance action · time
                       │
                       ▼
                     Asset + time association (confirmed / uncertain / unassociated)
                       │
                       ▼
                     Alert & audit service (src/nlp/context.py)
                       correlates text ⇄ telemetry alerts ⇄ forecasts
                       → prioritized contextual alert + explanation + trace record
                         (operational_notes / contextual_alerts tables)
   │                                         │
   │                                         ▼
   │                              Preprocess (src/pipelines/preprocess.py)
   │                                         │  hourly features + next-period labels
   │                                         ▼
   │                              Train (src/pipelines/train.py)
   │                                 IsolationForest (anomaly) +
   │                                 RandomForestRegressor per parameter (forecast)
   │                                 → logged + registered in MLflow
   │                                         │
   │                                         ▼
   ├────────────────────────────► Serving API (src/serving/predict_api.py)
   │                                   loads latest registered model, /predict, /drift-check
   │
   └────────────────────────────► Web dashboard (src/webapp/app.py, FastAPI + Jinja2)
                                       Ingestion view · drift detection (KS-test, src/monitoring/drift.py)
                                       → automatic retrain on drift (src/monitoring/retrain.py: fetch all
                                       history → CSV → `dvc repro` → best-effort git push) · batch +
                                       real-time inference with SHAP explanations (src/monitoring/explain.py)
                                       and emergency/recommendation banners · /metrics for Prometheus,
                                       visualized in Grafana (monitoring/)

Orchestration: run_batch.bat (Windows Task Scheduler, daily) via `dvc repro`,
               and the web dashboard's own drift-triggered auto-retrain
               -- src/dags/batch_training_dag.py (Airflow) is an optional
                  alternative, not required and not used in CI/CD
Data versioning: dvc.yaml (DVC)
Containers: Dockerfile.api + docker-compose.yml (ingestion/serving/webapp
            APIs, realtime monitor, mlflow UI, Prometheus, Grafana)
CI/CD: .github/workflows/ci-cd.yml -- lint + unit tests (incl. the web
       dashboard) + a DVC batch-pipeline dry run (CI, Airflow-free), then a
       compose-validated, container-smoke-tested image build (CD, local
       deployment target)
```

## How this maps to the syllabus (for your report)

| Unit | Concept | Where it's used |
|---|---|---|
| I | ML lifecycle, versioning, reproducibility | Overall pipeline structure; DVC + MLflow |
| II | Data versioning, experiment tracking, feature engineering, model registry | `dvc.yaml`, `train.py` (MLflow tracking + registry) |
| III | Pipelines/DAGs, workflow automation | `src/dags/batch_training_dag.py` (Airflow) |
| IV | Model deployment, Fast API, batch vs real-time inference, drift basics | `predict_api.py` (`/predict`, `/drift-check`), `stream_monitor.py`, `src/webapp/app.py` |
| V/VI | Monitoring, alerting, explainability, industry application (predictive maintenance) | `alerts/notifier.py`, threshold + forecast alerts, `src/monitoring/` (drift, auto-retrain, SHAP), Prometheus + Grafana (`monitoring/`) |
| V/VI | NLP for operational context, multi-source evidence correlation | `src/nlp/` (extractor + context/alert service), `/context` dashboard page, `POST /notes` |

## Repo layout

```
firmware/sensor_node.ino        ESP32 firmware (merged + debugged, LCD + RGB added)
src/ingestion/api.py            Receives sensor POSTs, writes to DB; POST/GET /notes for operational text
src/db/models.py                SQLite schema + access helpers (readings, alerts, operational_notes,
                                 contextual_alerts)
src/nlp/lexicon.py              Domain vocabulary: conditions, severities, sensor-parameter mapping,
                                 maintenance actions, negation/hedge cues (tune per deployment)
src/nlp/extractor.py            NLP context extractor: asset, conditions, actions, time → association
src/nlp/context.py              Alert & audit service: correlates text with telemetry + forecasts,
                                 prioritizes, explains, stores the trace record
src/pipelines/preprocess.py     Raw readings → hourly features + labels
src/pipelines/train.py          Trains + logs to MLflow, registers model, checks thresholds
src/serving/predict_api.py      Loads registered model, serves predictions
src/realtime/stream_monitor.py  Continuous sudden rise/fall detector
src/alerts/notifier.py          Alert delivery (console + optional webhook)
src/dags/batch_training_dag.py  Optional Airflow DAG for the daily batch job (not used in CI/CD)
src/monitoring/drift.py         KS-test drift detection (recent readings vs. training baseline)
src/monitoring/retrain.py       Auto-retrain: fetch all history → CSV → `dvc repro` → best-effort git push
src/monitoring/explain.py       SHAP explanations → human-readable "what to focus on" recommendations
src/monitoring/metrics.py       Prometheus counters/gauges/histograms for the dashboard
src/webapp/app.py               FastAPI dashboard: ingestion view, drift detection, batch/real-time
                                 inference, /metrics; background scheduler auto-retrains on drift
src/webapp/services.py          Loads the latest MLflow forecasters, runs batch/real-time inference
src/webapp/templates/           Jinja2 templates (navbar + pages), styled with the project color palette
dvc.yaml                        DVC pipeline for reproducible preprocess/train
Dockerfile.api / docker-compose.yml   Local containerized deployment (adds webapp, prometheus, grafana)
monitoring/prometheus.yml       Prometheus scrape config (targets the webapp's /metrics)
monitoring/grafana/             Provisioned Grafana datasource + starter dashboard
.github/workflows/ci-cd.yml     CI (lint + tests, incl. the dashboard + DVC batch-pipeline dry run) +
                                 CD (compose validate + image build + container
                                 smoke test), local-deployment scope, Airflow-free
scripts/generate_synthetic_data.py  Synthetic sensor data generator used by CI
                                     to dry-run the batch pipeline (also usable
                                     for local testing)
tests/test_pipeline.py          Unit tests for preprocessing
tests/test_webapp.py            Smoke tests for every dashboard page + the drift/metrics APIs
tests/test_nlp.py               NLP extractor, correlation safety rules, /notes + /context APIs,
                                 real-time monitor context hook (isolated temp DB)
PATENT_APPLICATION_DRAFT.md     Patent draft describing the system
patent-drawings/                FIG. 1–3 (architecture, contextual alert flow, drift/model refresh)
```

## 1. Firmware setup

1. Open `firmware/sensor_node.ino` in Arduino IDE with the **ESP32
   board package** installed (this code needs Wi-Fi — see the note at
   the top of the file about why it can't run on a plain Uno).
2. Install libraries via Library Manager: `EmonLib`, `OneWire`,
   `DallasTemperature`, `Blynk`, `LiquidCrystal_I2C`.
3. Wiring (as coded):
   - DS18B20 data → GPIO 4 (with a 4.7kΩ pull-up to 3.3V)
   - Voltage sensor output → GPIO 35
   - Current sensor (SCT) output → GPIO 34
   - RGB LED → GPIO 25 (R), 26 (G), 27 (B), through current-limiting resistors
   - 16x2 I2C LCD → SDA=21, SCL=22
4. Set your real `ssid`/`pass`, Blynk template/auth values, and
   `INGEST_URL` (your PC's LAN IP + port 8000) in the sketch.
5. Flash it. Open Serial Monitor at 115200 baud to confirm readings.

## 2. Local pipeline setup (no Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Initialize the database
python -m src.db.models

# 2. Start the ingestion API (point the ESP32's INGEST_URL here)
uvicorn src.ingestion.api:app --host 127.0.0.1 --port 8000
uvicorn src.ingestion.api:app --host 0.0.0.0 --port 8000
/docs /health
# 3. In another terminal: start the real-time monitor
python -m src.realtime.stream_monitor

# 4. Let readings accumulate for a while, then run the batch pipeline manually
python -m src.pipelines.preprocess
set RESAMPLE_FREQ=2min && python -m src.pipelines.preprocess
python -m src.pipelines.train

# 5. Inspect experiments
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://localhost:5000

# 6. Serve the latest registered model
uvicorn src.serving.predict_api:app --host 0.0.0.0 --port 8001
curl http://localhost:8001/health
curl http://localhost:8001/drift-check
```

## 3. Automate the daily batch job with Airflow

```bash
export AIRFLOW_HOME=~/airflow
airflow db init
cp src/dags/batch_training_dag.py ~/airflow/dags/
airflow webserver -p 8080 &
airflow scheduler &
```
The DAG (`fire_risk_batch_training`) runs `preprocess → train` daily
at 23:30 — this is the automated "end of day" batch cycle from the
brief. No manual re-running needed once it's registered.

## 4. Data versioning with DVC

```bash
dvc init
dvc remote add -d local_remote ./dvc_store
python -c "from src.db.models import fetch_readings_df; fetch_readings_df().to_csv('data/raw_export.csv', index=False)"
dvc add data/raw_export.csv
dvc repro       # runs preprocess -> train per dvc.yaml
dvc push
```

## 5. Full local deployment with Docker Compose

```bash
cp .env.example .env       # optionally set ALERT_WEBHOOK_URL
docker compose up --build
```
This starts, on your machine: ingestion API (`:8000`), serving API
(`:8001`), the **web dashboard** (`:8080`, see section 6), the
real-time monitor, the MLflow UI (`:5000`), **Prometheus** (`:9090`)
and **Grafana** (`:3000`, default login `admin` / `admin`, with the
dashboard in `monitoring/grafana/dashboards/` provisioned automatically).
Run the batch job directly inside the compose network with:
```bash
docker compose run --rm serving-api python -m src.pipelines.train
```

## 6. Web dashboard — ingestion, drift detection, auto-retrain, inference, SHAP, NLP context, monitoring

A single FastAPI app (`src/webapp/app.py`) ties every feature above
together behind one navbar, styled with the project's color palette
(maroon `#6D0808` / near-black `#2D0000` / sage `#757D6F` / cream
`#EEEAD7`):

```bash
uvicorn src.webapp.app:app --host 0.0.0.0 --port 8080   # or: docker compose up webapp
```

| Page | What it does |
|---|---|
| **Dashboard** (`/`) | Readings/node counts, last alert, models loaded, last trained time. |
| **Ingestion** (`/ingestion`) | Per-node reading counts/date-range and the latest 50 raw readings. |
| **Drift Detection** (`/drift`) | Runs a **two-sample Kolmogorov-Smirnov test** (`src/monitoring/drift.py`) per raw feature, comparing a recent window of readings to the distribution saved as the baseline the last time the model trained. "Run drift check now" and "Retrain now" buttons trigger the same checks/pipeline the background scheduler runs automatically every `DRIFT_CHECK_INTERVAL_MINUTES` (default 15) — **when drift is detected, the system retrains itself with no manual step**: it fetches *all* historical readings from the database, saves them to `data/raw_export.csv`, runs `dvc repro` (the exact `preprocess → train` path `run_batch.bat` runs), refreshes the drift baseline, and then best-effort commits + pushes the updated `dvc.lock`/baseline to GitHub (`src/monitoring/retrain.py`; set `AUTO_GIT_PUSH=false` to disable the push, e.g. in CI/sandboxes without git credentials). Every run is logged to `data/retrain_log.json` and shown as history on this page. |
| **Batch Inference** (`/batch`) | Next-period predictions for every node from the latest committed features (`data/features.parquet`), using every `forecaster_<param>` model from the most recent MLflow run. Crossing a threshold (`src/pipelines/train.py::THRESHOLDS`) shows an **emergency banner**. |
| **Real-time Inference** (`/realtime`) | Same prediction/threshold/emergency flow, but the feature vector is built on-the-fly from each node's most recent live readings instead of the precomputed feature table — so you get a live "predicted next value" per node. |
| **Operational Context** (`/context`) | Submit an operator report, maintenance note, service record or incident report. The page shows what the NLP extractor found: asset and confidence, time window, conditions (crossed out when negated, e.g. "no smoke"), maintenance actions and spelling fixes. It also lists the prioritized **contextual alerts** and recent notes. Batch and Real-time Inference show the same **Operational context** panel for each node. |

**Explainability:** whenever a threshold is crossed (batch or
real-time), `src/monitoring/explain.py` runs `shap.TreeExplainer` on
the forecaster that crossed it, picks the strongest contributing
feature, and turns it into a plain-English **recommendation** ("Inspect
wiring, connectors and the connected load...", etc.) shown right under
the emergency banner — "what aspect to focus on."

**Monitoring:** the app exposes Prometheus metrics at `/metrics`
(`src/monitoring/metrics.py`) — drift checks/events, retrain
runs/failures, batch/real-time predictions served, emergency alerts,
last predicted value per node/parameter, inference latency, and last
training time. `monitoring/prometheus.yml` scrapes it, and Grafana is
pre-provisioned (`monitoring/grafana/`) with a starter dashboard
visualizing all of the above — open it from the dashboard's top-right
**📊 Grafana** link (`http://localhost:3000`). Two NLP metrics are also
exported and charted: `nlp_notes_processed_total{association}` and
`contextual_alerts_total{priority,raised_by_text}`.

### Operational context (NLP)

Sensor readings show *that* something changed. They don't capture what
people on site noticed or did, such as a burning smell, a breaker that
keeps tripping, or a terminal that was just tightened. The NLP subsystem
(`src/nlp/`) adds that second evidence channel, as described in section
6.4 and FIG. 2 of the patent draft.

**1. Extraction** (`src/nlp/extractor.py`). The extractor reads each
piece of text and returns:

| What | How | Example |
|---|---|---|
| Asset | Resolved against the node ids that report readings, with a confidence score | "node 1", "NODE-01", "sensor one" → `node-01`; "node 7" (unknown) → unassociated |
| Conditions | Domain lexicon of 14 conditions, each with a severity and the sensor parameters it would show up in | burning odor, smoke, sparking/arcing, unusual heat, breaker trips, loose connection, scorch marks, buzzing, flicker, moisture… |
| Negation / hedging | NegEx-style negation scoped to the clause; hedge words lower certainty | "no smoke or sparking" → both ruled out; "maybe a faint smell" → *possible* |
| Maintenance actions | Each with a status: completed / planned / not done | "replaced the MCB" → completed; "need to inspect tomorrow" → planned |
| Addressed conditions | A condition in the same clause as a completed fix counts as history, not an active risk | "tightened a loose terminal" → loose connection *addressed by maintenance* |
| Time | Relative, clock, part-of-day and date expressions, converted to a UTC interval with a confidence. Text times are site-local (IST by default) | "20 minutes ago", "at 2:15 pm", "last night", "yesterday morning", "2026-11-13", present tense → now |
| Spelling | Fuzzy correction of domain words | "burnig smell" → "burning smell" |

It's a deterministic, stdlib-only pipeline (rules + lexicon). There's
no model download and no new dependency, so it behaves the same in
Docker, CI and on edge hardware. To tune the vocabulary for a site, edit
`src/nlp/lexicon.py`.

**2. Association.** Each note is linked to a node and time window and
marked:

- `confirmed`: asset confidence ≥ 0.8 and time confidence ≥ 0.5.
- `uncertain`: the node is a guess (only node, conflicting or several
  nodes named), or the text gives no usable time.
- `unassociated`: no node could be identified.

Uncertain notes are shown to operators but never used as confirmed
evidence.

**3. Correlation and prioritization** (`src/nlp/context.py`). For a node
and time, the alert service combines:

- the node's telemetry alerts (limit / rapid change / outlier) in the window,
- its forecasts (crossed or rising toward a limit), and
- confirmed notes whose time interval overlaps the window.

Priority (`info < low < medium < high < critical`) works like this:

- **Starting level:** sensor/forecast evidence alone. Limit crossing or
  crossed forecast = `high`; rapid change or outlier = `medium`.
- **Corroboration:** a reported condition corroborates the sensors when it
  maps to a parameter that is alerting, e.g. burning odor ↔
  `temperature_c`, sparking ↔ `current_a`/`voltage_v`. It raises
  priority by one level, or by two for severe conditions (smoke,
  sparking, scorch marks).
- **Text-only reports** become an inspection advisory: smoke or sparking
  with no sensor evidence → `high`, flames → `critical`.
- **Never lower or cancel:** text such as "no smoke, everything fine",
  completed repairs, or missing or inconclusive text never reduces a
  sensor-derived priority.

Every contextual alert includes a plain-English explanation, the
evidence it used (with the original source text), inspection guidance
for the reported conditions, and recent completed maintenance. It is
stored in the `contextual_alerts` table as an audit trail.

**Where it runs:**

- **New note** (`POST /notes` on the ingestion API, or the dashboard's
  `/context` form / `POST /api/notes`): extract → store with source text
  → correlate with telemetry around the reported time (and the live
  forecast, on the dashboard) → store a contextual alert. A webhook
  notification goes out when the result is `high` or above.
- **Real-time monitor:** every telemetry alert is stored and sent first,
  unchanged. *Then* the monitor checks for associated text. If there is
  any, it records a contextual alert and sends its explanation. This
  step is best-effort and de-duplicated, so a failure can't block the
  telemetry alert and a noisy sensor doesn't repeat the same context.
- **Batch / Real-time Inference pages:** each node gets an *Operational
  context* panel computed from its current forecasts.

Example (with the stack running):

```bash
# Submit an operator report (node and time are detected from the text)
curl -X POST http://localhost:8000/notes -H "Content-Type: application/json" \
     -d '{"text": "Strong burning smell near the node 1 panel about 10 minutes ago, no smoke yet. Electrician tightened a loose terminal there yesterday.", "author": "shift-B"}'

# Dry run: see what the extractor finds without storing anything
curl -X POST http://localhost:8080/api/nlp/extract -H "Content-Type: application/json" \
     -d '{"text": "Breaker on node-01 tripped twice last night"}'

# Current contextual priority + explanation for a node
curl http://localhost:8080/api/context/node-01
```

If `node-01` had a temperature outlier in the same window, the first call
returns a contextual alert raised from `MEDIUM` to `HIGH`. The burning
odor corroborates the `temperature_c` evidence. The loose terminal is
recorded as addressed by maintenance, and "no smoke" is recorded as
ruled out.

## 7. CI/CD

Every push/PR to `main` triggers `.github/workflows/ci-cd.yml`, which
validates the project end to end — lint, unit tests, a real batch-pipeline
dry run, and a container smoke test — before anything is considered
"deployable." **Airflow is not used or required anywhere in this
pipeline**: CI/CD validates the same `run_batch.bat` / `dvc repro` batch
path described in section 2/4, not the optional Airflow DAG from section 3.

Two jobs run in parallel first:

- **`ci` (Lint & Test):** `flake8` on `src`, then `pytest` for the unit
  tests in `tests/` (including `tests/test_webapp.py`, which exercises
  every dashboard page plus the drift-check and `/metrics` APIs, and
  `tests/test_nlp.py`, which covers the NLP extractor, the "text never
  lowers a sensor alert" rules, the `/notes` and `/context` APIs and the
  real-time monitor's context hook). The NLP subsystem adds no new
  dependencies, so the CI install step is unchanged.
- **`batch-pipeline` (Validate batch pipeline):** generates a small,
  synthetic, fully offline sensor dataset
  (`scripts/generate_synthetic_data.py`), initializes the SQLite schema,
  then runs **`dvc repro`** — the real, committed `dvc.yaml` pipeline
  (`preprocess` → `train`), the same stages `run_batch.bat` runs daily —
  against that synthetic data, and asserts `data/features.parquet` and
  `mlruns/` come out the other end. This fails the build if the batch
  training path itself is broken, not just if a unit test is.

Only once **both** of those pass does the final job run:

- **`cd` (Build and smoke-test deployment image):** validates
  `docker-compose.yml` with `docker compose config`, builds the Docker
  image with `Dockerfile.api`, then actually brings up the
  `ingestion-api`, `serving-api` **and `webapp`** containers with
  `docker compose up` and polls all three `/health` endpoints before
  tearing them down. This runs on every push/PR (not just after
  merging), so "deployability" is checked before code lands on `main`,
  not only after. Deployment is intentionally kept **local-only** for
  this project — CD stops once it has proven every image builds *and*
  runs correctly; it does not push to
  a registry or deploy to any server. Add a `docker push` step with
  registry secrets if you want to take it further.

## Alert thresholds

Defined in `src/pipelines/train.py::THRESHOLDS` (batch/forecast) and
`src/realtime/stream_monitor.py::RATE_THRESHOLDS` (real-time
rise/fall). Tune both to your actual sensor calibration before relying
on them — the shipped numbers are placeholders. The NLP condition
severities and condition → sensor-parameter mapping that drive
contextual priority live in `src/nlp/lexicon.py`. Review them against
your site's real reports before relying on them too.

## Notes / assumptions made

- "RGB module + LCD" was implemented as a separate RGB status LED
  (traffic-light style: green/amber/red) plus a standard 16x2 I2C text
  LCD, since that's the combination that best matches the "alert
  humans" goal — swap in a true single RGB-backlit LCD driver if
  that's what you actually have.
- Local deployment uses SQLite + local MLflow (SQLite backend) to keep
  everything runnable without any cloud account; swapping to
  Postgres/S3-backed MLflow later only touches `src/db/models.py` and
  `MLFLOW_TRACKING_URI`.
- Web dashboard env vars (all optional, sensible defaults): `GRAFANA_URL`
  (link in the navbar, default `http://localhost:3000`), `AUTO_GIT_PUSH`
  (`true`/`false`, default `true` — auto-retrain's commit+push step is
  always best-effort and never crashes the app if git isn't configured),
  `DRIFT_CHECK_INTERVAL_MINUTES` (default `15`), `DISABLE_SCHEDULER=1`
  to turn off the background drift-check job entirely (it's already
  disabled automatically under `pytest`).
- NLP env vars (all optional): `LOCAL_UTC_OFFSET_MINUTES` (timezone of
  times written in notes, default `330` = IST), `NLP_CONTEXT_WINDOW_HOURS`
  (how long a note stays relevant context, default `6`),
  `NLP_TELEMETRY_WINDOW_MINUTES` (telemetry alerts pulled in as
  evidence, default `30`), `NLP_DEFAULT_LOOKBACK_HOURS` (assumed window
  when a note has no time, default `2`). `SENSOR_DB_PATH` points every
  service at a different SQLite file (the tests use it to stay isolated).
- Existing databases are upgraded automatically: the
  `operational_notes` and `contextual_alerts` tables are created on
  startup (`CREATE TABLE IF NOT EXISTS`). Readings and alerts are not
  touched.
