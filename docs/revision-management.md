# Phase 7.7.1 — Revision-aware live quality

This is an operational capture-policy revision, not a new research model
or a change to the original Phase 7.5 study. It addresses repeated fresh
provider batches being rejected because older, already stored OHLC values
differ from values returned again in subsequent polls. The differences
are observed facts; their cause is not assumed to be known.

The new policy identifier is `immutable-latest-v2`. Its effective time
in each deployment is the first live quality observation bearing that
identifier. Existing observations (including pre-cutoff history), previous
quality reports, recorded forecasts, model artifacts, development
fingerprints and the original forward interval are not revised. Do not
retrain, shorten the forward interval, replay missed publications or
change research thresholds because of this operational change. The
prospective capture population before and after this change can differ;
report that limitation in the eventual published-only evaluation.

## Quality rules

All real provider responses must first pass the existing parser. Invalid
OHLC, off-grid/future timestamps, unexpected instruments and conflicting
duplicate timestamps remain rejected; identical duplicates and excluded
unfinished candles retain their original parser semantics.

| Observation | Live quality decision |
|---|---|
| Valid, fresh complete batch; latest candle matches stored original | Ready |
| Older candle revisions; valid fresh latest candle matches stored original | Ready, revisions audited |
| Latest completed candle differs from stored original | WAIT |
| Missing open-session slots or outside-session observations | WAIT |
| No completed candle, stale data, provider failure or inconsistent quality metadata | WAIT |
| Newest candle before the recovery cutoff | WAIT |

The current candle must still close in the current five-minute slot,
be at most 120 seconds old, and have a matching recent successful live
quality observation. Dashboard feature readiness, lock and artifact
integrity, forward period, event eligibility, coherence and publication
cooldown are unchanged. Ready data does not imply a qualifying event.
The recorder never publishes a retroactive estimate.

The existing `twelve_data_quality.report` JSONB is used for transactional
auditing, so no database migration or new service is required. New
observations contain:

- `quality_policy`, `quality_gate_reason`, and the original provider
  `provider_ready_for_research` before the final store assessment;
- `latest_candle_matches_stored` (null when no completed candle was returned);
- counts of all conflicts, prior conflicts and protected pre-cutoff
  conflicts; the count now includes protected pre-cutoff observations
  when they were returned and already stored;
- `candle_revisions` with each candle-open timestamp, latest/prior scope,
  cutoff flag, stored and returned OHLC, and names of changed fields.

Each recorded difference is a reobservation, not a unique revision or
proof that either quote is erroneous. The same difference may recur on
successive polls. It never overwrites a stored candle. The base candle
inserts, affected derived-bar updates and quality report commit together.
An unsuccessful transaction does not publish a successful final report.
Collector logs show the same final report as the database.

Historical recovery remains insert-only and independent of the live
gate. It cannot make a historical report eligible for publication. No
additional provider call is made to generate the diagnostics.

## Upgrade on the existing Windows machine

Stop the local dashboard with Ctrl+C before pulling. Ensure Docker
Desktop is running. Use the same original recovery cutoff and Compose
override as Phase 7.7 (adjust the run path or override filename only if
your installation differs).

```powershell
cd C:\Projects\QuantIntel
git pull --ff-only origin main
$env:QUANTINTEL_RECOVERY_START = "2026-12-22T16:45:00Z"
docker compose -f compose.yaml -f compose.override.yaml -f compose.continuous.yaml up -d --build --no-deps collector
docker compose logs --tail 20 collector
```

Do not recreate the database or remove its volume. Keep the existing
Python virtual environment and lock-compatible versions. Restart the
dashboard in the same environment (port 5434 in the local installation):

```powershell
$pw = docker compose exec -T db printenv POSTGRES_PASSWORD
$encoded = [uri]::EscapeDataString($pw)
$env:DATABASE_URL = "postgresql://quantintel:${encoded}@127.0.0.1:5434/quantintel"
Remove-Variable pw,encoded
.\.venv\Scripts\python.exe -m quantintel.dashboard --symbol USD/CAD --run ".\artifacts\ranges\20261223T170426Z-f4bb36ca" --record
```

If the above run is not the original lock on your machine, use the
actual original run. Do not develop another run for the upgrade. The
dashboard refreshes locally and the collector still uses the same
Twelve Data credit budget. Leave both processes operating while
prospective collection is required.

## Verify the upgrade

After a fresh live poll, execute these read-only checks from a second
PowerShell window:

```powershell
docker compose exec -T db psql -U quantintel -d quantintel -c "SELECT observed_at, report->>'quality_policy' AS policy, report->>'fresh' AS fresh, report->>'ready_for_research' AS ready, report->>'latest_candle_matches_stored' AS latest_matches, report->>'prior_conflicting_existing_candles' AS prior_revisions, report->>'quality_gate_reason' AS reason FROM twelve_data_quality WHERE symbol='USD/CAD' AND kind='live' ORDER BY observed_at DESC,id DESC LIMIT 5;"
```

A valid current poll may report `ready=true` even with nonzero
`prior_revisions`, but a newest-candle conflict has `ready=false`.
A normal inter-poll WAIT, no eligible consolidation event or an active
cooldown is still expected. Inspect the new Data health indicators for
the timestamp of the last check, latest-candle consistency and count of
older revisions returned in that check, even after its freshness expires.

To retrieve the detailed audit for the most recent live check:

```powershell
docker compose exec -T db psql -U quantintel -d quantintel -c "SELECT observed_at, jsonb_pretty(report->'candle_revisions') FROM twelve_data_quality WHERE symbol='USD/CAD' AND kind='live' ORDER BY observed_at DESC,id DESC LIMIT 1;"
```

To establish the first recorded application of the policy and its link
to actual publications (without looking at outcomes):

```sql
SELECT min(observed_at) AS policy_first_observed
FROM twelve_data_quality
WHERE symbol='USD/CAD' AND kind='live'
  AND report->>'quality_policy'='immutable-latest-v2';

SELECT COALESCE(q.report->>'quality_policy','legacy/unversioned') AS policy,
       count(*) AS recorded_estimates
FROM range_prospective_forecasts f
LEFT JOIN LATERAL (
    SELECT report FROM twelve_data_quality
    WHERE symbol=f.symbol AND kind='live'
      AND observed_at=f.quality_observed_at
    ORDER BY id DESC LIMIT 1
) q ON true
WHERE f.run_id='20261223T170426Z-f4bb36ca' AND f.symbol='USD/CAD'
GROUP BY 1;
```

Keep the quality ledger with the forecast ledger on cloud migration:
each existing forecast uses `quality_observed_at` and its symbol to
identify the actual live quality record. The policy timestamp and
per-policy counts are audit metadata, not performance metrics. No
outcomes should be scored or inspected before the original locked end.

## Tests

Run the existing Python test suite using a separate PostgreSQL test
database via `TEST_DATABASE_URL`. Integration cases verify unchanged
stored values and protected history, older revisions allowed, latest
conflict blocked, unrelated quality failures blocked, committed
audit/log agreement and original prospective protections. No tests use
the live API key.
