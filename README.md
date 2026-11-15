# CSV Doctor

Drop any CSV and know what's wrong, what's weird, and what's interesting in
your data — in plain English.

CSV Doctor profiles the file, gives it a deterministic **Health Score**, flags
anomalous rows **with the reasons** they were flagged, detects **drift and
change-points** over time, groups **near-duplicate records**, and answers
questions about the data (**Ask-Your-Data**) with numbers that are shown only
after an independent re-computation confirms them. Every figure on a report is
computed by the engine, not written by a language model, and every benchmark
number below comes from a script you can re-run.

**An independent product by Khushi Yadav ([DevK-26](https://github.com/DevK-26)).**

> **Status:** the engine, the benchmarks and the web app are built and tested.
> It is **not deployed yet, so there is no live URL** —
> [run it locally](#quickstart). Details are in [Project status](#project-status).

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ apps/web/            Next.js 14 frontend (App Router, TypeScript)            │
│                                                                              │
│   /                  landing page: measured benchmark tiles, CSV upload,     │
│                      sample files                                            │
│   /report            Health Score, drift chart, anomaly table with reasons,  │
│                      duplicate clusters, Ask-Your-Data box                   │
│   lib/engine.ts      typed client for the engine API                         │
└────────────────────┬─────────────────────────────────────────────────────────┘
                     │  HTTP from the browser: file upload, JSON, SSE
                     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ services/engine/     FastAPI engine (app/main.py)                            │
│                                                                              │
│ POST /analyse        in-memory path: files up to 10 MB / 50,000 rows         │
│   parse.py           delimiter and encoding, column types (IDs stay IDs)     │
│   profile.py         per-column profile + deterministic Health Score         │
│   anomalies.py       Isolation Forest, Local Outlier Factor, PyTorch         │
│                      autoencoder; reasons for every flagged row              │
│   drift.py           PSI, KS, Jensen-Shannon, ADWIN, Page-Hinkley,           │
│                      all written by hand                                     │
│   relations.py       fuzzy duplicates: blocking, rapidfuzz, union-find       │
│   facts.py           masked facts pack behind the plain-English summary      │
│                                                                              │
│ POST /ask            Ask-Your-Data                                           │
│   ask/               question → pandas program → sandbox → independent       │
│                      re-computation → verified answer, or none               │
│                                                                              │
│ POST /jobs           scale path: larger files (up to 512 MB), profile +      │
│                      Health Score only                                       │
│   scale.py           chunked pandas pass + DuckDB exact aggregates           │
│   jobs.py            Celery task; job queue and progress log in Redis        │
│                      (runs in-process when there is no Redis)                │
│ GET /jobs/{id}/events    live progress as Server-Sent Events (SSE)           │
└──────────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────────────┐
│ Also in the repo                                                             │
│                                                                              │
│   services/engine/benchmarks/     four scripts → results/*.md (tables below) │
│   services/engine/tests/          pytest suite                               │
│   samples/                        three CSVs to try without your own data    │
│   docker-compose.yml, deploy/     Caddy in front of web + engine, plus Redis │
│                                   (written, not deployed yet)                │
│   .github/workflows/deploy.yml    engine tests, then deploy over SSH         │
└──────────────────────────────────────────────────────────────────────────────┘
```

**Stack:** Python 3.12 · FastAPI · pandas / NumPy · scikit-learn · PyTorch (CPU) ·
rapidfuzz · DuckDB · Celery + Redis · Next.js 14 · React 18 · TypeScript ·
Docker Compose · Caddy · GitHub Actions.

## How it works

1. **Parse and type.** The engine sniffs the delimiter and encoding and gives
   every column a type: id, datetime, numeric, boolean, categorical, text,
   constant or empty. ID-like columns stay IDs and never enter numeric maths.
   (`parse.py`)
2. **Profile and score.** Per-column statistics, missing cells and duplicate
   rows feed the Health Score: start at 100, subtract capped penalties for
   missing values, duplicate rows, suspect mixed-type columns and
   constant/empty columns. It is a pure function of the profile — no ML, no
   LLM — so the same file always gets the same score, with its reasons.
   (`profile.py`)
3. **Find anomalies and explain them.** Isolation Forest, Local Outlier Factor
   and a small PyTorch autoencoder each score every row on the numeric
   columns. The scores are calibrated onto one 0–1 scale and averaged; a row
   is flagged only when the ensemble score reaches the threshold *and* at
   least two of the three detectors agree. Every flagged row comes back with
   the columns that drove its score, in a sentence a person can read.
   (`anomalies.py`)
4. **Detect drift and change-points.** If the file has a datetime column, rows
   are put in time order. Each column's first half is compared with its second
   half (PSI, Kolmogorov–Smirnov and Jensen–Shannon for numbers,
   Jensen–Shannon for categories), and Page-Hinkley and ADWIN run over every
   numeric column to date the change. All five are implemented by hand — no
   drift library. No datetime column: the section is skipped and says so.
   (`drift.py`)
5. **Cluster near-duplicates.** Values are normalised (case, accents,
   punctuation, address abbreviations), blocked on phonetic and spelling keys
   so only plausible pairs are compared, scored with rapidfuzz and clustered
   with union-find. Each cluster gets a confidence — the mean similarity over
   every pair of its members — and nothing is deleted or merged for you.
   (`relations.py`)
6. **Ask your data.** A question becomes a small pandas program plus a declared
   plan. The program runs in a sandbox (static policy check, isolated
   subprocess with CPU, memory and time limits, audit hook), and the plan is
   re-computed independently in plain Python. Only if the two agree is a
   number shown; otherwise the answer says "not verified" and shows none.
   (`ask/`)
7. **Scale path.** Files above the in-memory limit are queued as a job: one
   chunked pandas pass plus DuckDB over the file for exact distinct counts,
   medians, duplicate rows and top values, then the same Health Score
   function. Progress is streamed to the browser over Server-Sent Events.
   (`scale.py`, `jobs.py`)

## Benchmarks

Every number in this section is copied from a report that a script in
`services/engine/benchmarks/` generated. Each table links to its report and
gives the command that regenerates it, and `npm run check-readme` (see
[Quickstart](#quickstart)) fails if this section and the reports disagree.

### Anomaly detection

Dataset: Statlog (Shuttle) test split from the UCI Machine Learning Repository
— 12,345 rows scored, 867 of them labelled anomalies (7.02%), 9 numeric
features. Seed 42. The models never see the labels.

| Model | Precision | Recall | F1 | AUROC |
|:--|--:|--:|--:|--:|
| Isolation Forest | 0.987 | 0.529 | 0.689 | 0.995 |
| Local Outlier Factor | 0.178 | 0.200 | 0.188 | 0.614 |
| Autoencoder | 0.956 | 0.957 | 0.957 | 0.997 |
| **Ensemble** | 0.909 | 0.344 | 0.499 | 0.994 |

Acceptance check (the ensemble must beat at least one single model on F1):
**PASS** — ensemble F1 0.499 beats Local Outlier Factor (0.188), and only
Local Outlier Factor.

Source: [`services/engine/benchmarks/results/anomaly_benchmark.md`](services/engine/benchmarks/results/anomaly_benchmark.md).
Reproduce (downloads the dataset on first run):

```bash
cd services/engine
python -m benchmarks.anomaly_benchmark --seed 42 --dataset shuttle
```

### Drift detection

Dataset: a synthetic stream of 2,000 samples of N(0, 1) noise whose mean jumps
by +1.5 standard deviations at sample index 1000, plus a control stream from
the same generator with no jump. Seed 42. Detection delay is the first alarm
index minus the planted drift index.

| Detector | First alarm index | Detection delay (samples) | Alarms on control stream |
|:--|--:|--:|:--|
| Page-Hinkley | 1017 | +17 | none |
| ADWIN | 1048 | +48 | none |
| WindowedDetector (PSI) | 1039 | +39 | none |
| WindowedDetector (KS) | 1059 | +59 | none |
| WindowedDetector (JS) | 1039 | +39 | none |

No detector raised a false alarm on the control stream. The batch statistics
on the same two streams, first half against second half:

| Stream | PSI | KS statistic | KS p-value | JS divergence (bits) | Level |
|:--|--:|--:|--:|--:|:--|
| Drift stream (before vs after) | 2.2925 | 0.5360 | 1.36e-126 | 0.2988 | significant |
| Control stream (first half vs second half) | 0.0236 | 0.0380 | 0.459 | 0.0042 | stable |

Source: [`services/engine/benchmarks/results/drift_benchmark.md`](services/engine/benchmarks/results/drift_benchmark.md).
Reproduce:

```bash
cd services/engine
python -m benchmarks.drift_benchmark --seed 42
```

### Fuzzy dedupe

Datasets: a generated set (seed 42: 300 random name/address/city entities, 30%
of them with 1-2 corrupted copies) that was never used for tuning, and the
hand-written fixture `tests/fixtures/dirty_names.csv`, which was — so the
fixture row is a regression check, not a generalisation estimate. Metrics are
pair-level: every pair of rows inside a predicted group is a predicted pair.

| Dataset | Rows | True pairs | Pair precision | Pair recall | Pair F1 |
|:--|--:|--:|--:|--:|--:|
| Generated (seed 42, 300 entities) | 419 | 147 | 1.0000 | 0.9456 | 0.9720 |
| Fixture (dirty_names.csv) | 47 | 10 | 1.0000 | 1.0000 | 1.0000 |

Blocking — how many row pairs the scorer is spared, and the share of true
pairs that survive it:

| Dataset | All row pairs | Candidate pairs after blocking | Reduction | Blocking recall |
|:--|--:|--:|--:|--:|
| Generated (seed 42, 300 entities) | 87,571 | 6,969 | 92.04% | 1.0000 |
| Fixture (dirty_names.csv) | 1,081 | 26 | 97.59% | 1.0000 |

Source: [`services/engine/benchmarks/results/dedupe_benchmark.md`](services/engine/benchmarks/results/dedupe_benchmark.md).
Reproduce:

```bash
cd services/engine
python -m benchmarks.dedupe_benchmark --seed 42
```

### Scale

Dataset: a generated CSV (seed 42) of 1,000,000 rows x 10 columns, 74.1 MB,
profiled through the chunked path in chunks of 100,000 rows. Measured on
2026-11-13 on a Linux machine with 4 logical CPUs and 7.7 GB RAM. Wall time
covers profiling only; peak memory is the profiling process's resident
high-water mark, and the baseline is the interpreter plus libraries before
profiling starts.

| Run | Rows | Columns | CSV size (MB) | Wall time (s) | Rows/s | Peak memory (MB) | Baseline before profiling (MB) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| headline | 1,000,000 | 10 | 74.1 | 21.46 | 46,592 | 510 | 243 |
| smaller file, same code | 250,000 | 10 | 18.5 | 5.42 | 46,108 | 325 | 237 |

Health Score of the generated file: 96. Memory is bounded, not flat: 4.0x the
rows raised the peak by 185 MB (1.57x).

Source: [`services/engine/benchmarks/results/scale_benchmark.md`](services/engine/benchmarks/results/scale_benchmark.md).
Reproduce (the generated data and the profile are identical on every run; wall
time and memory depend on the machine):

```bash
cd services/engine
python -m benchmarks.scale_benchmark --seed 42
```

### Honest caveats

- **The ensemble is not the best model.** Its F1 (0.499) is below the
  autoencoder alone (0.957) on the
  [anomaly benchmark](services/engine/benchmarks/results/anomaly_benchmark.md)
  — a real tuning question, stated here rather than hidden.
- **The Redis job store has only been tested with a fake client.** The
  development machine has no Redis, so the Celery-over-Redis path has never
  run against a live broker.
- **SSE progress has only been verified in eager mode,** where the job runs
  inside the request and its events are replayed, not against a separate
  worker process.

## Quickstart

You need Python 3.12 and Node.js 18.17 or newer. No API key, database or Redis
is required to run it locally.

```bash
git clone https://github.com/DevK-26/csv-doctor.git
cd csv-doctor
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r services/engine/requirements.txt
```

**Run the engine tests**

```bash
cd services/engine
python -m pytest tests/ -v        # 260 passed
```

**Run the engine** (terminal 1, virtualenv active)

```bash
cd services/engine
uvicorn app.main:app --port 8000
# check it: curl http://localhost:8000/health
```

**Run the web app** (terminal 2)

```bash
cd apps/web
npm install
npm run dev                       # http://localhost:3000
```

The web app calls the engine at `NEXT_PUBLIC_ENGINE_URL` (default
`http://localhost:8000`); the engine accepts the browser origin in
`CSV_DOCTOR_WEB_ORIGIN` (default `http://localhost:3000`). Without Redis the
engine logs a warning and runs async jobs in-process.

Open <http://localhost:3000> and drop a CSV, or click a sample.
`samples/sales.csv` has planted problems — duplicate rows, one order of 9,800
units and a jump in `returns` — and the report surfaces each of them; the other
two samples are clean. For near-duplicate clusters, upload
`services/engine/tests/fixtures/dirty_names.csv`.

**Check that the published numbers still match the benchmark reports**

```bash
cd apps/web
npm run check-readme              # this README's benchmark tables
npm run check-benchmarks          # the landing page's numbers (lib/benchmarks.json)
```

The landing page's numbers are not typed into the UI either: they are parsed
from `services/engine/benchmarks/results/*.md` into
`apps/web/lib/benchmarks.json`. After re-running a benchmark, refresh that file
with `npm run extract-benchmarks` and update the tables above until
`npm run check-readme` passes.

## Project status

**Done** — phases A1 to C2 of the build sprint (`BUILD-SPRINT.md`), all pushed
to GitHub. The engine suite has 260 tests, all passing.

| Phase | What was built |
|:--|:--|
| A1 | Anomaly ensemble with per-row reasons (`anomalies.py`) |
| A2 | Anomaly benchmark harness on a public labelled dataset |
| A3 | Drift engine written from scratch, with a detection-delay benchmark (`drift.py`) |
| B1 | Fuzzy duplicate detection, with a pair precision/recall benchmark (`relations.py`) |
| B2 | Ask-Your-Data: sandboxed text-to-pandas with deterministic verification (`ask/`) |
| C1 | Scale path: chunked profiling + DuckDB, Celery/Redis jobs, SSE progress (`scale.py`, `jobs.py`) |
| C2 | Web app on the real API: landing page with the measured numbers, report page |

**Not done yet**

- **Not deployed — there is no live URL.** Deployment (phase C3) is pending;
  until then, [running it locally](#quickstart) is the way to try it. The
  Compose stack, the Caddy config and the GitHub Actions deploy job are written
  but have never run against a server, and `docker-compose.yml` predates
  phases C1 and C2: it still needs a Celery worker service and the web-to-engine
  URL wiring before a first deploy.
- **No LLM is wired in.** The summary on the report page is built from fixed
  templates over the computed facts. Ask-Your-Data uses a deterministic
  rule-based generator that understands a limited set of question shapes
  (filter, group, aggregate, before/after compare) and says so when it cannot
  answer. An LLM generator adapter exists and is tested against a fake
  provider, but no provider is connected, and `lanes.yaml` (a planned
  free-tier model router) is not read by any code.
- **Large files get a smaller report.** Above 10 MB / 50,000 rows only the
  profile and Health Score are computed; anomalies, drift, duplicates and
  Ask-Your-Data run on the in-memory path only.
- The three [honest caveats](#honest-caveats) above.

## Principles

1. **Deterministic first.** Every number on a report is computed, reproducible
   and unit-tested: same file, same score, always. The steps that use
   randomness (Isolation Forest, the autoencoder) take a fixed seed.
2. **Measured numbers only.** Benchmark figures come from re-runnable scripts.
   They are parsed, not typed, into the landing page, and this README is
   checked against the same reports.
3. **Explained, verified, or not shown.** A flagged row always carries its
   reasons. An Ask-Your-Data number appears only after an independent
   re-computation matches it. A section that cannot run on a file (too few
   rows, no datetime column) says so instead of guessing.
4. **No language model writes a number.** Nothing in the engine calls a model
   or any other outside service; everything runs locally on CPU.
5. **Your file is not kept.** `/analyse` and `/ask` store nothing. The async
   path writes the upload to a private temp directory and deletes it when the
   job ends; the job's result (the profile and score) expires from Redis after
   24 hours. There is no database.
