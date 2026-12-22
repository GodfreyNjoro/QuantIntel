# Twelve Data collection

QuantIntel uses Twelve Data as its sole supported market-data provider.
Alternate-provider download and arbitrary-source database ingestion are
retired; only the shared-budget collector populates market prices. The
training and scoring tools read the stored Twelve Data rows only. No
real-money orders are supported.

## Local installation

Use Python 3.11/3.12 and PostgreSQL. Install requirements, create a database and
apply `sql/schema.sql`, `sql/twelve_data.sql`, `sql/rate_limits.sql` and
`sql/live_predictions.sql` using psql. Copy
`.env.example` to a private .env file for Docker Compose. For the Python CLI,
export the variables explicitly (it does not automatically load .env).
Use a personal machine and network, not a workplace device.

PowerShell (local PostgreSQL):

```powershell
python -m pip install -r requirements.txt
$env:DATABASE_URL = "postgresql://quantintel:YOUR_DB_PASSWORD@localhost:5432/quantintel"
# Enter the key privately; it will not appear in command history.
$secret = Read-Host "Twelve Data key" -AsSecureString
$env:TWELVE_DATA_API_KEY = [System.Net.NetworkCredential]::new("", $secret).Password
psql "$env:DATABASE_URL" -f sql/schema.sql
psql "$env:DATABASE_URL" -f sql/twelve_data.sql
psql "$env:DATABASE_URL" -f sql/rate_limits.sql
psql "$env:DATABASE_URL" -f sql/live_predictions.sql
python -m quantintel.collect backfill --symbols USD/CAD --start 2025-12-01 --end 2025-12-05
python -m quantintel.collect live --symbols USD/CAD --once
```

The key is sent in an HTTPS authorization header; no URL or log includes it.
Never push keys, local database data, or licensed raw provider data to GitHub.

## Historical collection

Date ranges are UTC and half-open: start inclusive, end exclusive. Start with a
small historical sample, then expand after inspecting the quality reports:

```bash
python -m quantintel.collect backfill --start 2021-12-22 --end 2026-12-22
```

By default all five pairs are downloaded: EUR/USD, USD/CAD, USD/CHF, GBP/USD,
USD/JPY. The date range is split into 14-calendar-day chunks (at most 4,032
five-minute candles), keeping every request safely below the 5,000-record cap.
A five-year run is about 655 requests across five pairs before retries. A
checkpoint advances in the same transaction as the candle and quality writes.
Run exactly the same command to resume after a failure. If the report identifies
missing open-session bars, investigate and backfill a smaller date range; a
completed checkpoint is not proof of complete coverage.

## Live collection

```bash
python -m quantintel.collect live
```

The default schedule is 06:00–18:00 UTC (09:00–21:00 in Kenya), five pairs
every five minutes, after a 15-second publication allowance. This uses up to
720 base credits on a full monitoring day; retries and backfills use the
remaining shared budget. Change hours or symbols using the CLI options.
Each poll fetches up to 24 bars to recover recent gaps. For a longer outage,
backfill the affected period. Outside the conventional FX trading week the
collector skips requests.

Budget counters persist across restarts in PostgreSQL and coordinate processes
sharing the same database and key. Defaults are 8 attempts per minute and 800
attempts per UTC day. Each attempted request consumes one local credit.
Phase 7.1 uses a shared rolling 60-second limit and historical pacing.
Explicit minute-level 429s cause a temporary shared cooldown; ambiguous or
daily 429s preserve the next-UTC-day block. Backfills defer during the live
window and reserve scheduled live credits before it. See the
[Phase 7.1 upgrade guide](rate-limits.md) before using an existing volume.
Calls made elsewhere with the same API key are not included in this local ledger.
Actual entitlement and usage must still be checked on the provider dashboard.

## Quality and timestamp policy

- API requests explicitly specify UTC; stored timestamps mark candle opens.
- Future/off-grid timestamps, wrong instrument/timeframe, and invalid OHLC
  prices reject a batch. In-progress candles are excluded.
- Identical duplicate timestamps are counted and deduplicated; conflicting
  duplicates reject the batch. Storage upserts use the existing candle key.
- Conventional New York Sunday 17:00–Friday 17:00 FX hours are applied with DST.
  Off-session records are excluded and counted. Holiday/reduced-hour schedules
  are not yet known; missing expected bars are flagged, not filled.
- Live reports include close age, gaps, and readiness. A fresh close is at most
  120 seconds old when checked; this is a research flag, not a trade signal.
- Complete 15-, 30-, 60- and 240-minute OHLC bars are derived from base candles;
  no partial bars are published. Ingestion never invents tick volume.
- A separate comparison with Olymp Trade settlement quotes is required. Prices
  and payout rules can differ, and OTC products are not represented.

Inspect stored data:

```sql
SELECT symbol, timeframe_minutes, count(*), min(candle_time), max(candle_time)
FROM candles WHERE source='twelvedata'
GROUP BY 1,2 ORDER BY 1,2;

SELECT symbol, kind, observed_at, report
FROM twelve_data_quality ORDER BY id DESC LIMIT 20;

SELECT * FROM twelve_data_backfill ORDER BY symbol, start_at;
SELECT utc_day, daily_used, minute_used, blocked FROM twelve_data_budget;
```

## Docker Compose deployment

Set POSTGRES_PASSWORD and TWELVE_DATA_API_KEY in your private .env file.
For a fresh database, Compose initializes all four SQL scripts automatically.

```bash
docker compose up -d db
docker compose run --rm collector backfill --symbols USD/CAD --start 2025-12-01 --end 2025-12-05
docker compose up -d collector
docker compose logs -f collector
```

The PostgreSQL port is private to the Compose network. For an existing volume,
apply the new SQL migration explicitly (initialization scripts run only once):

```bash
docker compose exec -T db psql -U quantintel -d quantintel < sql/twelve_data.sql
```

The configuration is portable to an Ubuntu VPS; Oracle Cloud is not a
requirement. Docker image build/ARM compatibility and 24/7 operation require
deployment testing. Back up the database independently.

## Tests

```bash
python -m pytest -q
# Optional live PostgreSQL integration tests (isolated schema, dedicated test DB):
TEST_DATABASE_URL=postgresql://localhost/quantintel_test python -m pytest -q
```

Unit tests use controlled provider responses, not a real-time feed. PostgreSQL
integration tests require a locally accessible server and the ability to create
schemas. Use an isolated test database. Do not mistake test data or the
user's manually validated API response for an end-to-end live deployment.

Provider references: [historical queries](https://support.twelvedata.com/en/articles/5214728-getting-historical-data),
[timezone behavior](https://support.twelvedata.com/en/articles/5745849-timezones),
[credit limits](https://support.twelvedata.com/en/articles/5615854-credits),
and [API authentication](https://twelvedata.com/docs/introduction/libraries).
