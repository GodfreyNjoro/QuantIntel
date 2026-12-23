# Phase 7.6 — Market intelligence dashboard

Phase 7.7 adds optional prospective recording and continuous collection; see the [upgrade guide](continuous-prospective.md). This guide describes the original read-only mode (the default without `--record`).

Phase 7.6 is a small, local-first, read-only web application. It uses the
existing Twelve Data PostgreSQL schema and the **original** Phase 7.5 run
directory; no schema migration, API call, new model fit, trading action,
live-model registration, or forward outcome evaluation is performed by
this application.

The interface presents completed five-minute candles (up to 120 observed
bars, with gaps marked), rolling 24-bar support/resistance, ADX, RSI,
compression, current causal regime, and the last sampled event/cooldown.
Rolling levels are market context, not a previously frozen event's levels.
The model section displays independent calibrated probabilities for the
selected horizons only when a new event is eligible. A direction estimate,
if a direction lock exists, means the probability of an upward first close
break **conditional** on a close break. Missing models show WAIT.

## Windows: use the existing lock-compatible virtual environment

In PowerShell from the repository root, with Docker Desktop already started:

```powershell
cd C:\Projects\QuantIntel
git pull --ff-only origin main
docker compose up -d db collector
docker compose ps
```

If the host database connection is not already configured, use the locally
running database password without printing it. This project setup maps
PostgreSQL to host port 5434 via a local compose override; adjust the port
if yours is different. Do not commit credentials or the machine-specific
override.

```powershell
$pw = docker compose exec -T db printenv POSTGRES_PASSWORD
$encoded = [uri]::EscapeDataString($pw)
$env:DATABASE_URL = "postgresql://quantintel:${encoded}@127.0.0.1:5434/quantintel"
Remove-Variable pw,encoded
```

Inspect the retained runs and select the ORIGINAL, predeclared prospective
run. Do not choose another after examining the forward data:

```powershell
Get-ChildItem .\artifacts\ranges -Directory | Select-Object Name
$run = Read-Host "Enter the original Phase 7.5 run directory name"
.\.venv\Scripts\python.exe -m quantintel.dashboard --symbol USD/CAD --run ".\artifacts\ranges\$run"
```

Open **http://127.0.0.1:8765** in your browser. Leave this PowerShell window
running; Ctrl+C stops only the dashboard. The collector continues separately.
The existing ML requirements must be installed. For an existing locked run,
do not upgrade, reinstall, or downgrade packages blindly: its recorded
versions must match. The dashboard uses the existing ML dependencies,
Python's standard library HTTP server, and locally bundled HTML/CSS/JS;
there are no extra dashboard package installs.

Without `--run`, the dashboard is chart-only and uses the last 45 calendar
days of completed candles (subject to availability). All models remain WAIT.
For a compatible lock the exact original history start is used, rather than
a short rolling warmup, so the existing causal indicators and 60-minute
event cooldown can be reproduced. A background worker refreshes the
PostgreSQL snapshot every 30 seconds after completing the previous snapshot;
the page polls that cached result every ten seconds. Full causal feature
computation is reused only if the entire ordered OHLC fingerprint is unchanged. `--interval 60` reduces
load on slower hosts. Clicking Refresh only requests the cached snapshot.
A stale or disconnected page suppresses predictions.

## Optional Docker deployment

Run chart-only with:

```powershell
docker compose --profile dashboard up -d --build dashboard
```

For a trusted frozen artifact, set the explicit container-relative path first:

```powershell
$env:QUANTINTEL_RANGE_RUN = "artifacts/ranges/$run"
docker compose --profile dashboard up -d --build dashboard
docker compose logs --tail 50 dashboard
```

The optional service publishes port 8765 on host loopback only, mounts
artifacts read-only and connects to the existing PostgreSQL service via the
internal Docker network. The generic ML Docker image may install dependency
versions different from an existing Windows lock: the dashboard will refuse
that lock and show WAIT. Use the original Windows environment for the current
experiment or build a matching, version-pinned ML environment for migration.
No attempt is made to convert the artifact or change its lock. These commands
do not enable the Phase 8 predictor.

For cloud migration, retain the original artifacts, database history, version
pins and implementation hashes. Use an authenticated private connection or
reverse proxy that forwards a localhost Host header; do not publish the
unauthenticated development HTTP service directly on the Internet. The
database does not need a public port. The application supports loopback by
default; the Docker profile uses an internal bind with a loopback host port.
Only load trusted local joblib files. Checksums are reproducibility checks,
not a security signature for untrusted serialized code.

## Status and forward-test safeguards

The dashboard reads in a repeatable-read, READ ONLY transaction, from
`source='twelvedata'` and timeframe 5 only. The displayed credit counters use
the same shared PostgreSQL budget ledger and the actual rolling 60-second
attempt timestamps. Limits come from the configured local budget (default
800/day, 8/min); this is not the provider's account balance. The rate-limit
migration from Phase 7.1 must already be applied. Missing tables or
unavailable PostgreSQL cause WAIT, without displaying connection secrets.

A probability is only available when:
- the original report and task manifest agree, the lock metadata and time
  boundaries are valid, and the current code and dependency versions match;
- the historical pre-cutoff fingerprint, frozen bundle checksum and
  expected bundle schema all match;
- the current completed decision is within the frozen forward interval and
  its common 60-minute path can fit within that interval;
- the conventional FX session is open, the exact current five-minute slot
  is available, a corresponding successful live collector report is recent,
  and at most 120 seconds have elapsed since the candle close;
- the unchanged Phase 7.5 detector and outcome-independent 60-minute cooldown
  select the latest candle as a new eligible event.

This is intentionally a narrow publication window. The next candle may return
WAIT even while a previously displayed 45-minute estimate would have been
in horizon. No historical or expired decision is republished as current.
If persistence and breakout share a decision/horizon and their raw probabilities
sum above one, **both are withheld**; no joint distribution is constructed
and neither model is changed. Drift PSI uses the frozen training reference,
only sampled forward decision features, and a minimum of 100 samples;
the raw width diagnostic is separate from model-input flags. It is feature
shift, not evidence of real-world model accuracy.

Calendar progress and conventional FX candle coverage are descriptive, not
an evaluation. A mature schedule shows maturity, not a model pass.
No prediction ledger or early forward calibration/accuracy is generated;
the model card's metrics are explicitly historical **development** metrics.
The existing `quantintel.ranges evaluate` remains the only formal Phase 7.5
forward-test command, to be run after the locked endpoint. The dashboard
does not persist its estimates, so it does not replace that retrospective
frozen-model evaluation with a genuinely timestamped prospective ledger.

## Keeping the forward data complete

The default five-pair 06:00–18:00 UTC collector schedule cannot by itself
cover 95% of all conventional open-market five-minute slots for USD/CAD.
Continue using the quota-aware existing collector/backfill tools to acquire
missing **post-cutoff** data. Do not refetch/modify the fingerprinted
development interval. If you elect to focus on USD/CAD around the clock,
configure a single-pair live schedule and matching credit reservation in
the local Compose override; one pair x 12 requests/hour x 24 hours = 288
scheduled credits on a full day before retries. This changes the collector,
not the dashboard. A 24-hour reservation defers standard background backfill
during the live window; deliberately stop the collector and use the existing
`--allow-during-live` option only when needed and within shared limits.
Do not run duplicate collectors or bypass the quota ledger.

Preserve the previously selected locks and ML environment until the specified
endpoint. Do not tune or replace models on the forward observations. A new
research hypothesis must use a genuinely new prospective period.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Controlled tests cover the fresh-event, cooldown, stale-quality, changed-history,
version mismatch, corrupt artifact, coherence and publication-window paths,
as well as the fixed HTTP routes. The opt-in PostgreSQL test uses
`TEST_DATABASE_URL` for an isolated schema and checks source filtering and
budget reads, not the live database. No trading performance or provider
availability is claimed by these tests.
