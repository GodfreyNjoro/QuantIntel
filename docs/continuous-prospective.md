# Phase 7.7 — Continuous collection and prospective capture

Phase 7.7 adds an opt-in single-pair collector and append-only prospective
forecast history. No LLM or AI-token API is used. The existing Twelve Data
key, shared request ledger and PostgreSQL database remain the only market
data infrastructure. The Phase 7.5 detector, feature engineering, model
weights, original implementation digest and formal forward evaluation are
unchanged.

## Upgrade the existing Windows deployment

Stop the dashboard with Ctrl+C in its PowerShell window. Start Docker
Desktop if needed. From the existing project directory:

```powershell
cd C:\Projects\QuantIntel
git pull --ff-only origin main
Get-Content -Raw .\sql\range_prospective.sql | docker compose exec -T db psql -v ON_ERROR_STOP=1 -U quantintel -d quantintel
```

The migration is additive and repeatable. Never remove the database volume.

The original Phase 7.5 development end is the first permissible recovery
candle open. Read it from the explicitly selected **original** lock, not the
current date or a newly trained artifact:

```powershell
$run = Read-Host "Enter the original Phase 7.5 run directory name"
$runPath = Join-Path (Join-Path (Get-Location) "artifacts\ranges") $run
$lock = Get-Content -Raw (Join-Path $runPath "locks\breakout\forward-lock.json") | ConvertFrom-Json
$env:QUANTINTEL_RECOVERY_START = ([datetimeoffset]$lock.development_end_exclusive).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
$env:QUANTINTEL_RECOVERY_START
```

For the December 2026 experiment this must be **2026-12-22T16:45:00Z**.
An incorrect earlier cutoff would defeat the data-preservation policy;
inspect the value before enabling recovery.

Replace the existing collector service. The extra Compose file deliberately
does not overwrite the local database port override. The following assumes
the existing Windows machine has `compose.override.yaml`; if it has
`compose.override.yml` use that name instead. If neither exists, omit that
file and ensure the dashboard has the actual host database binding.

```powershell
docker compose -f compose.yaml -f compose.override.yaml -f compose.continuous.yaml up -d --build --no-deps collector
docker compose -f compose.yaml -f compose.override.yaml -f compose.continuous.yaml ps
docker compose -f compose.yaml -f compose.override.yaml -f compose.continuous.yaml logs --tail 30 collector
```

This switches **one existing service** from the old five-pair schedule to
continuous USD/CAD. Do not start the old collector or a manual historical
backfill in parallel. For future commands that recreate the collector use
the same Compose files and environment cutoff, not plain
`docker compose up -d collector`. Normal `docker compose logs collector`
and `docker compose ps` can still inspect that service. A running Docker
container retains its configured environment across restarts.

The live collector polls at approximately 15 seconds after every five-minute
close during the conventional FX week. Maximum scheduled usage is 288
requests in a full open 24-hour day, before retries. It consumes provider
credits, not AI tokens. The conventional calendar is not a complete provider
holiday calendar.

### Enable prospective recording

Use the same lock-compatible Python 3.12 virtual environment that produced
the frozen models. Do not upgrade its dependencies. The host database URL
must point to the running database; for the existing local port 5434:

```powershell
$pw = docker compose exec -T db printenv POSTGRES_PASSWORD
$encoded = [uri]::EscapeDataString($pw)
$env:DATABASE_URL = "postgresql://quantintel:${encoded}@127.0.0.1:5434/quantintel"
Remove-Variable pw,encoded
.\.venv\Scripts\python.exe -m quantintel.dashboard --symbol USD/CAD --run $runPath --record
```

Open http://127.0.0.1:8765 and use **Forecast history**. A background worker
records independently of browser refresh or an open browser tab. The
PowerShell process must remain running and the laptop must not be asleep.
No recorded forecasts initially is normal. Ordinary dashboard startup
without `--record` remains read-only. If the migration is missing or recording
fails, recording mode withholds unrecorded probabilities.

For cloud migration the dashboard Compose profile also accepts
`QUANTINTEL_RECORD_FORECASTS=1` along with explicit
`QUANTINTEL_RANGE_RUN=artifacts/ranges/<original-run>`. Keep the locked ML
versions, original artifact checksums, history and schema; the generic
Docker ML image must match those versions to record successfully.
Keep dashboard port bound to loopback or an authenticated private network.
Do not expose PostgreSQL publicly.

## Automated recovery

The opt-in continuous collector:
- uses the existing shared PostgreSQL quota lock and rolling 60-second ledger
  for **every actual request**, including retries;
- reserves all remaining five-minute live requests for that UTC day plus
  32 credits of retry headroom before any historical request;
- attempts at most 12 recovery windows per UTC day, each at most 14 days,
  with recovery initiation between 150 and 210 seconds after a candle slot;
- waits two hours before repairing absent candles because regular live
  responses already include the last 24 bars;
- records attempts durably and excludes recently attempted intervals for
  24 hours (15 minutes if deferred by quota or scheduling); records partial
  windows and errors rather than hiding them. Holidays may remain missing;
- inserts absent five-minute candles only, never overwrites an existing
  completed candle, and never writes base candles before the explicit
  development cutoff. Existing conflicting candles remain untouched.
  Phase 7.7 originally blocked any conflict; Phase 7.7.1 separately audits
  earlier revisions and blocks a newest-candle conflict. See the
  [revision management guide](revision-management.md) for the versioned policy;
- re-aggregates complete higher-timeframe bars affected by inserted data
  only at or after cutoff.

The PostgreSQL session advisory lease excludes duplicate Phase 7.7
collectors for the same pair. It does not prevent an operator from starting
an older legacy collector; stop that service before switching. Network,
provider limits, shutdowns and holidays can still cause gaps. Recovery is
best effort, not guaranteed coverage. It may continue after the forward
endpoint. No interpolation, alternate feed or quota bypass is used.

## Prospective publication protocol

The model forecast must meet all existing Phase 7.6 gates, including exact
current slot, maximum 120-second candle age, matching fresh live quality
report, intact lock and bundle, causal eligibility and 60-minute cooldown.
The recorder captures each independent model and its three frozen baseline
probabilities, the actual decision, feature-input OHLC fingerprint, frozen
support/resistance and entry price, lock and artifact checksums, collector
quality observation and PostgreSQL publication timestamp. It rechecks the
latest candle and live quality under the same pair advisory lock used by
the collector. The publication transaction checks the actual database
clock again before completion.

Unique lock/decision keys make repeat snapshots idempotent. Changed input
or conflicting probabilities cannot replace an earlier publication. An
additional persistent cooldown prevents repair-induced shifts in the
recomputed event sequence from creating overlapping recorded events. A
missed window is **never replayed** as a prospective publication. Late
repairs can recover candles, not past real-time predictions. The database
timestamps are local audit evidence, not externally signed timestamps.

The dashboard shows publication history, per-task counts, heartbeat and
recovery status; operational alerts are displayed in the dashboard and
logged locally for missing/stale feed, quota/cooldown and ledger failures.
A normal 120–300 second prediction WAIT between polls is not an outage.

## Outcomes: after the original locked endpoint only

Before the end, no outcome labels or performance metrics are computed for
the prospective ledger. This protects the original study from interim
performance-driven tuning. Candle collection and feature-only PSI
monitoring continue.

After the original forward endpoint, execute:

```powershell
.\.venv\Scripts\python.exe -m quantintel.prospective settle --run $runPath --symbol USD/CAD
.\.venv\Scripts\python.exe -m quantintel.prospective status --run $runPath --symbol USD/CAD
```

Settlement explicitly refuses an immature or incompatible lock. Each
publication requires the same fully observed contiguous 60-minute
Twelve Data path as Phase 7.5, even for shorter horizons. The label uses
the frozen range boundaries, strict wick or close rules and conditional
direction semantics. Missing paths stay pending and may be settled after
repair; resolved rows are not overwritten. A checksum identifies the
actual settlement path. Published-only accuracy, Brier, log-loss skill
and calibration are descriptive, separate from the full-sample Phase 7.5
out-of-period research evaluation. The dashboard hides all outcome
performance until maturity. Low-support results are explicitly identified.
Do not call this a verified profitable trading strategy or platform quote
settlement.

The original `quantintel.ranges evaluate` command and its independent gates
remain mandatory for the formal study. Do not select a new run or change
model weights based on the collected forward observations.

## Verification

Run the existing tests from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

PostgreSQL integration tests use the isolated `TEST_DATABASE_URL` test
database; never point it at production. Tests cover recovery planning,
insert-only data protections, publication deadlines and idempotence,
original target parity, maturity embargo and read-only dashboard routes.
No provider requests are performed by automated tests.
