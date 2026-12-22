# Phase 7 — Historical population and validation

The existing Twelve Data collector is the primary research feed for the
fixed-expiry engine. Phase 7 adds an offline quota plan, historical coverage
audit, readiness counts for exact-expiry research and an optional **separate**
Dukascopy CSV import. It does not mix provider prices or invent historical bars.

The locally verified Windows setup uses the existing PostgreSQL container and
a private host binding. Keep the current `compose.override.yaml`, `.env` and
Docker volume. Phase 7 itself needs no migration; Phase 7.1 adds a separate
[additive migration](rate-limits.md). The same commands apply on
Linux/Oracle Cloud using the Linux Python executable and environment variables.
The collector's Docker image must be rebuilt only if collector code changes.

## 1. Budget planning and pilot backfill

**Phase 7.1 update:** Apply the [rate-limit migration](rate-limits.md) before
starting upgraded collectors. The new historical policy reserves live credits,
paces requests and defers during the live window. Use the new
`--wait-for-budget` option to resume automatically after a deferred window or
daily block; do not clear an existing block.

From the project directory after pulling the update, activate the existing
virtual environment. For host commands, set DATABASE_URL from the local private
configuration without printing it; see the Twelve Data guide. Do not paste
credentials into chat. Use the existing running Compose database.

```powershell
.\.venv\Scripts\python.exe -m quantintel.phase7 plan --symbols USD/CAD --start 2025-12-01 --end 2025-12-05
docker compose run --rm collector backfill --symbols USD/CAD --start 2025-12-01 --end 2025-12-05
.\.venv\Scripts\python.exe -m quantintel.phase7 audit --symbols USD/CAD --start 2025-12-01 --end 2025-12-05
```

The plan separates historical pair count from the number of live pairs
(default five). A full day of the existing 06:00–18:00 UTC schedule uses up
to 720 base credits, leaving at most 80 of 800 for retries or backfills.
The existing shared credit ledger enforces actual attempts; other consumers
using the same key are not counted. Backfills may need to span more days.
An incomplete checkpoint can be resumed using the identical command.
To reserve capacity for live monitoring, prefer historical jobs after the
live window and stop before UTC midnight. If running before the live window,
set an explicitly lower daily limit for that one Compose backfill process
(e.g. `docker compose run --rm -e TWELVE_DATA_DAILY_LIMIT=80 collector backfill ...`).
This is a limit on the shared total used so far, not 80 extra requests. The
regular collector retains its configured 800 limit. Inspect the provider
dashboard and ledger before starting any historical job.

Once pilot coverage is inspected, extend the historical window (for example
three years); do not assume your provider entitles every historical date:

```powershell
.\.venv\Scripts\python.exe -m quantintel.phase7 plan --symbols USD/CAD --start 2023-12-22 --end 2026-12-22
docker compose run --rm collector backfill --symbols USD/CAD --start 2023-12-22 --end 2026-12-22
.\.venv\Scripts\python.exe -m quantintel.phase7 audit --symbols USD/CAD --start 2023-12-22 --end 2026-12-22 --features
```

The optional feature audit builds the causal features and counts rows where
all five exact-expiry labels are observed. It reports per-horizon class counts
on those common opportunities. These are **coverage** counts, not model scores
or a guarantee of adequate samples in every purged fold. Long histories can
consume substantial RAM; audit one pair at a time. The conventional FX weekly
calendar is not a holiday calendar; inspect gaps rather than imputing prices.

## 2. Optional authorized Dukascopy history

Acquire a five-minute OHLC export from an authorized source. The importer does
not automatically download from an unverified or undocumented endpoint.
Normalize to these column names:
`timestamp,open,high,low,close`. Use explicit offset or Z timestamps
representing the **opening time** of complete candles. Do not relabel bid,
ask or midpoint data as another price type. Do not give this CSV to the
Twelve Data-only backtester as though it were Twelve Data data.

```powershell
.\.venv\Scripts\python.exe -m quantintel.phase7 import-dukascopy --symbol USD/CAD --csv data/dukascopy_usdcad_5m.csv --start 2025-12-01 --end 2025-12-05
# Review the dry run before writing.
.\.venv\Scripts\python.exe -m quantintel.phase7 import-dukascopy --symbol USD/CAD --csv data/dukascopy_usdcad_5m.csv --start 2025-12-01 --end 2025-12-05 --commit
```

Provide the actual date range and symbol of your export. The dry run requires
no database. An import validates the entire input, rejects off-grid/out-of-range
timestamps, non-finite prices and conflicting duplicate timestamps, counts
and excludes conventional off-session bars, and commits calendar-month batches.
Re-running the same file after interruption is idempotent; conflicting existing
base-price records cause the affected month transaction to roll back. Earlier
committed months remain intact. Source is fixed to `dukascopy`; all complete
higher bars (15/30/60/240 minutes) are constructed only from that source.
The audit reports independent coverage and matching-time close differences
in basis points. It can flag mismatches but cannot certify platform price
alignment. Do not combine feeds automatically.

## 3. Validate the primary feed and train

After sufficient real Twelve Data history and a quality review, use the existing
walk-forward protocol rather than a new unvalidated model. Choose the untouched
holdout before inspecting results and do not repeatedly tune against it:

```powershell
.\.venv\Scripts\python.exe -m quantintel.backtest run --symbols USD/CAD --folds 3 --threads 2
```

See [Phase 6](walk-forward.md) for model selection, hypothetical payout
sensitivity, baseline comparisons, gaps, label purging, holdout and artifact
details. The existing model is a fixed-expiry feed-close proxy, not a live
broker settlement or executable bid/ask model. No real results or profitability
claims are produced until the actual data is acquired and evaluated on the
user's machine. Never commit raw licensed data or fitted bundles.

## 4. Local verification and migration

Run the existing virtualenv test suite, setting TEST_DATABASE_URL to your
isolated test database, never the production database:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Phase 7 temporarily constrains NumPy below 2.5 because the observed test
suite emitted repeated timedelta and serialization deprecations with NumPy
2.5.5. Refresh the local dependencies using the existing virtual environment
(`.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt`).
The regression suite was warning-free on the tested NumPy 2.4.6 / pandas
2.3.3 / joblib 1.6.0 combination. Re-evaluate the bound after upstream fixes;
do not blanket-suppress warnings. For cloud migration, back up PostgreSQL
using pg_dump, transfer the dump securely, restore into an empty database
with PostgreSQL 17, configure secrets outside Git and verify counts, health,
and tests before switching the collector. Keep PostgreSQL on the private
Compose network; use SSH tunneling for remote administration if needed.
Do not copy the Windows virtual environment or expose port 5432 publicly.
Run only one active collector with the key during cutover.
