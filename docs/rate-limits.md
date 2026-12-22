# Phase 7.1 — Durable rate limits and safe historical recovery

Twelve Data documents per-minute quota refreshes and, for the Basic plan, a
daily refresh at 00:00 UTC. Both limits can produce 429 responses. See the
[provider credit guide](https://support.twelvedata.com/en/articles/5615854-credits).
The shared local ledger counts every attempted API request; it cannot see
other applications or devices using the same key. Limits on this project
remain at most eight attempts per minute and 800 per UTC day.

## Upgrade an existing Windows deployment

Keep the existing private .env, compose.override.yaml, PostgreSQL volume and
all historical checkpoints. Stop the old collector and any running one-off
backfills before migration. Do not run `docker compose down -v`, reset the
database or clear the daily block.

From the existing checkout:

```powershell
git pull --ff-only origin main
docker compose stop collector
Get-Content -Raw .\sql\rate_limits.sql | docker compose exec -T db psql -v ON_ERROR_STOP=1 -U quantintel -d quantintel
docker compose build collector
docker compose up -d --no-deps collector
docker compose ps
```

Check each command before proceeding. The migration is additive, transactional
and idempotent. The new tables hold a rolling timestamp ledger and a shared
cooldown; existing candles, quality records, checkpoint and budget tables
remain unchanged. The first migration also preserves a conservative guard
from the last legacy minute bucket when that bucket still matters. Fresh
PostgreSQL volumes run the migration on initialization using Compose. Do not
copy local credentials or Windows overrides to the cloud.

## Resume the existing backfill

The exact date range is the checkpoint key. For the three-year USD/CAD
collection begun in Phase 7:

```powershell
docker compose run --rm --no-deps collector backfill --symbols USD/CAD --start 2023-12-22 --end 2026-12-22 --wait-for-budget
```

The optional flag waits through a daily block or live-window deferral and
then resumes the saved checkpoint. Without it the job stops safely, with a
resume timestamp where available. Repeated confirmed minute errors stop
after bounded in-request retries even with this flag. Cancel a waiting
backfill with Ctrl+C; completed checkpoints remain. If the original daily
block is still active, the upgrade does **not** remove it. Midnight UTC is
03:00 East Africa Time the following local day.

### Collection policies

- All collector instances sharing the database and API key use the same
  transaction lock and rolling 60-second timestamp ledger.
- Live uses the configured minute cap (maximum eight), while historical
  work uses at most four requests per rolling minute and a minimum
  reservation spacing of 16 seconds. Attempts including retries count.
- In addition to the rolling cap, the calendar-day ledger persists across
  restarts and prevents daily quota overuse.
- Historical work defers during the scheduled live window (default
  06:00–18:00 UTC, 09:00–21:00 EAT). Before the window, it reserves the
  default 720 scheduled live credits, leaving at most 80 of 800 total
  attempts. After the window, the remaining daily budget may be used.
  The reservation is for base live requests, not unlimited retry capacity.
- If changing live hours or pair count, set the same values in the private
  environment for both live and historical collectors:
  TWELVE_DATA_LIVE_START_HOUR, TWELVE_DATA_LIVE_END_HOUR and
  TWELVE_DATA_LIVE_PAIRS. Manual live probes and other applications must
  still share the actual provider limits. `--allow-during-live` bypasses
  only the live reservation policy, not the provider/day/rolling quota;
  use it only when the regular live collector has deliberately been stopped.
- A structured 429 message explicitly identifying minute scope (and not
  daily scope) persists a shared cooldown of at least 65 seconds, honoring
  a longer valid Retry-After within a one-year defensive bound. Historical
  fetches attempt at most three calls total, each reserved and counted.
  Live yields until a later scheduled cycle. Raw provider errors and
  credentials are not printed.
- Daily or ambiguous 429 responses retain the conservative block until
  midnight UTC; no override clears it. Never treat a generic 429 as evidence
  that only the minute quota was reached.
- Transport errors keep the existing bounded exponential retry approach.
  Non-quota provider errors require investigation rather than unlimited
  automatic retries.

## Review gaps and perform targeted recovery

Existing historical coverage is a conventional forex-session audit, not a
verified provider holiday calendar. Christmas/New Year closures and daily
session differences may appear as gaps. Ask the provider or compare with an
authorized source before spending credits repairing a gap.

Dry-run the bounded set of earliest open-session missing windows, with no
API calls:

```powershell
docker compose run --rm --no-deps collector repair --symbol USD/CAD --start 2023-12-22 --end 2024-06-07 --max-windows 3
```

Choose a reviewed date range that excludes expected closures where possible.
Once inspected, explicitly request the selected windows:

```powershell
docker compose run --rm --no-deps collector repair --symbol USD/CAD --start 2024-01-05 --end 2024-01-19 --max-windows 3 --commit
```

The command recomputes the plan at execution, limits it to at most 20
requested windows (each at most 14 days), and uses the same quota policy.
A request can still incur bounded transport/minute retries. It refetches
only missing ranges from Twelve Data, updates that source's stored candles
and complete derived timeframes, and does not change the original historical
checkpoint. Remaining gaps are reported; no prices are fabricated or sourced
from another feed. Empty/denied historical responses require inspection,
not unbounded automatic holiday retries.

## Verify and monitor

```powershell
docker compose exec -T db psql -U quantintel -d quantintel -c "SELECT utc_day,daily_used,minute_used,blocked FROM twelve_data_budget;"
docker compose exec -T db psql -U quantintel -d quantintel -c "SELECT cooldown_until FROM twelve_data_rate_state;"
docker compose exec -T db psql -U quantintel -d quantintel -c "SELECT count(*) AS rolling_attempts FROM twelve_data_rate_events WHERE attempted_at > now() - make_interval(secs => 60);"
docker compose exec -T db psql -U quantintel -d quantintel -c "SELECT symbol,start_at,end_at,next_at FROM twelve_data_backfill ORDER BY start_at;"
```

For tests, configure TEST_DATABASE_URL to the isolated test database, never
the live database, and run the existing virtual environment's pytest. Test
fixtures apply the new migration to isolated schemas. No production API calls
are made by the automated tests.

The upgrade is also compatible with a Linux/Oracle Cloud PostgreSQL 17
deployment: apply the migration before starting upgraded collectors and
retain the same shared database. PostgreSQL can remain on the private
Compose network. Use only one active collector deployment per API key;
database-level limits cannot coordinate independent databases.
