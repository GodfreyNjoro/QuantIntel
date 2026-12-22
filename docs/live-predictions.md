# Phase 8 — Live research prediction infrastructure

The predictor reads the existing Twelve Data PostgreSQL history and live-quality
reports. **It never calls the provider or broker and requires no API key.**
The separate collector is the only market-price ingestion process. Phase 8
does not train models, place orders, promise returns, or manufacture data.
A running service may legitimately emit only WAIT until real historical
training and forward validation succeed.

## 1. Local Windows upgrade

Pull the verified update, keep the existing PostgreSQL volume, .env, local
Compose override, rate ledger and checkpoints. This adds three tables;
it does not alter the market data or need a quota reset. The migration is
transactional and idempotent. No need to stop a running collector or
waiting backfill for this independent migration.

```powershell
git pull --ff-only origin main
Get-Content -Raw .\sql\live_predictions.sql | docker compose exec -T db psql -v ON_ERROR_STOP=1 -U quantintel -d quantintel
New-Item -ItemType Directory -Force artifacts | Out-Null
docker compose --profile prediction build predictor
docker compose --profile prediction up -d --no-deps predictor
docker compose --profile prediction ps
```

Check each command succeeds. The predictor is an opt-in Compose profile
using the existing ML image and a read-only artifacts mount. Its default
symbol is USD/CAD. It does not restart or recreate the already-running
database/collector when started with --no-deps. Fresh databases initialize
all four SQL scripts automatically. The same private Compose network,
SQL migration and relative registry paths support Linux/cloud deployment;
ensure the predictor user can read the trusted artifact files. Do not expose
PostgreSQL publicly, share secrets, or publish artifacts.

Check the latest stored cycle and aggregate statistics:

```powershell
docker compose --profile prediction run --rm --no-deps predictor latest --symbols USD/CAD
docker compose --profile prediction run --rm --no-deps predictor summary
```

Use logs if desired:

```powershell
docker compose --profile prediction logs -f predictor
```

For a manual research smoke test, with the continuous predictor stopped,
use `docker compose --profile prediction run --rm --no-deps predictor run --once`.
A cycle may be WAIT for a missing model or an expired publication window.
A duplicate cycle in the same symbol/slot cannot overwrite its first record.

## 2. Register an eligible real-data model

Complete historical coverage and Phase 6 walk-forward evaluation before
registering any model. The predictor deliberately accepts only the locked
single-horizon model exported by a passing walk-forward **and** holdout
research screen. The Phase 5 standalone training artifacts and old CSV
bundles are not sufficient to activate this service. If the backtester
does not emit selected-model.joblib, the predictor must remain WAIT;
do not substitute another candidate based on the holdout.

Run the documented backtest using Twelve Data PostgreSQL records and a
predeclared holdout. With the host virtual environment, privately configured
DATABASE_URL and trusted result, explicitly register its actual path:

```powershell
.\.venv\Scripts\python.exe -m quantintel.live register --symbol USD/CAD --bundle artifacts/backtests/ACTUAL_RUN/USDCAD/selected-model.joblib
```

Replace ACTUAL_RUN with the output directory from your validated run. The
registry defaults to artifacts/live-models.json. A model must reside beneath
that registry directory. Relative paths and SHA-256 checksums make artifacts
portable and detect accidental file changes. A checksum is not an authenticity
signature. Joblib deserialization can run code: register only your own trusted
locally produced bundles, never download or register untrusted files. The
predictor rereads the registry each cycle. Keep model files and manifests
private; move them securely when migrating to Oracle Cloud.

Model registration requires Twelve Data/PostgreSQL provenance, matching
currency/feature schema, the locked selected horizon, matching policy and
evaluation cutoff, and a passing stored research screen. No reliable market
edge is implied by that screen. Only the one validated horizon can yield
probabilities; all other horizons remain WAIT. To promote a later eligible
model, explicitly register it; saved cycles preserve their original checksum.

## 3. Scheduling and abstention

A cycle begins 60 seconds after each UTC five-minute boundary by default,
giving the collector an opportunity to publish its completed candle.
The scheduled slot is the actual current boundary; there is no historical
live-signal catch-up if a process was offline. The scheduler uses a
PostgreSQL read-only snapshot for market data and the existing model scorer.
It verifies the current live quality report, completed close age, causal
multi-timeframe readiness, market session and model evaluation cutoff.
Inference finishing more than 120 seconds after the slot is refused. The
published timestamp records inference completion, not a broker entry or
confirmed executable quote. System clock accuracy matters. Initial scope
is one pair; test runtime/memory on long histories before adding more
pairs, because features are computed over the stored history.

ADX, RSI, Bollinger relative width, relative ATR and regime diagnostics
are recorded when the eligible model has ready features. UP/DOWN/TIE
probabilities and maximum class probability are not guaranteed reliability.
The existing locked hypothetical-payout policy determines abstention;
no new threshold is selected based on the final holdout. Model coverage,
data freshness and probability validation can result in WAIT. No new API
requests are made by the prediction scheduler, even when the quota is
blocked.

## 4. Persistence and exact-expiry outcomes

- live_prediction_cycles stores a first, immutable cycle per symbol and UTC
  slot, even when WAIT. Inserting duplicate cycles never changes the first
  payload. No model probabilities are invented for unavailable horizons.
- live_prediction_forecasts stores actual modeled probabilities, fixed entry
  close proxy, expiry, research policy and horizon. Probability-bearing
  abstentions are also retained for model-quality evaluation.
- live_prediction_outcomes records the first observed valid expiry outcome.
  Settlement requires every expected consecutive five-minute candle from
  decision to expiry, after the expiry publication allowance (15 seconds).
  Missing data is kept pending until checked after a 24-hour repair grace,
  then recorded explicitly as missing_data if still missing. No interpolation,
  alternative provider or later candle replaces the exact expiry. Once
  recorded, outcomes are not rewritten by later repairs.
- The summary groups results by symbol, horizon and frozen model checksum.
  It reports counts, pending/missing data, accuracy, multiclass Brier score,
  log loss and hypothetical directional outcomes and net fixed stake units.
  WAIT without probabilities is not a forecast. WAIT with probabilities
  contributes to model quality but not directional net return.

Predictions are recorded for independent opportunities; they can overlap
and are not a jointly executed portfolio or non-overlapping strategy.
Payout assumptions and Twelve Data's feed-close expiry proxy are not
verified platform fills or settlements. No trading orders or investment
recommendations are generated.

## 5. Verification

Run the automated tests with TEST_DATABASE_URL pointing to the isolated
test database, never live data. The new integration tests initialize
the additive schema in isolated temporary schemas. The software tests
use controlled data and test bundles, not actual market performance.
A full deployment smoke test in Docker and real screened model training
remain pending on the user's machine.

If needed, stop only the optional service:

```powershell
docker compose --profile prediction stop predictor
```

This does not stop Twelve Data ingestion or erase history.
