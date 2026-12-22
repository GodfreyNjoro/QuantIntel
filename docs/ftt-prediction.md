# Phase 5 — Fixed-expiry prediction research

This module adds supervised three-class forecasts for a single Twelve Data
currency pair at a time. It does not submit orders, subscribe to a broker, or
claim a profitable trading strategy. Models must be fitted on real historical
data before any live scoring is possible.

## Data and labels

- Five-minute base OHLC candles; timestamps are UTC interval opens. Decision
  time is the completed candle's close time. In-progress bars are excluded.
- For each of 5, 15, 30, 45 and 60 minutes, the target is DOWN (0), TIE (1)
  or UP (2), determined by comparing the exact future candle close with the
  decision candle close. Missing intermediate/expiry candles invalidate labels.
  The earlier triple-barrier research labels remain intact but are not used by
  the fixed-expiry models.
- The decision close is a historical feed-price proxy, not an executable entry
  quote. In live scoring, the price is necessarily observed after publication;
  the modeled expiration remains anchored to that close. Broker execution,
  latency and actual settlement prices have not been validated. Rebuild labels
  using timestamped platform quotes before considering any execution.
- Train and score with the same instrument and feed. The CSV route assumes a
  trusted export from Twelve Data using explicit UTC timestamps, but cannot
  independently verify provenance or entitlement.

## Causal feature construction

Base and complete 15-, 30-, 60- and 240-minute candles supply normalized price
returns, EMA distances, RSI, ADX, directional indicators, ATR, Bollinger width,
MACD and range width. Higher timeframe features become available only at their
close; stale values expire after one corresponding interval. The feature
allowlist excludes raw entry prices, timestamps and all target-related fields.
Clock features encode UTC hour and weekday cyclically.

The regime classifier is a deterministic research rule, not a trained HMM:
high Bollinger width relative to its trailing 80th percentile is volatile;
low ADX and width below the trailing 20th percentile imply consolidation;
ADX at least 25 with dominant positive or negative directional movement
identifies bullish/bearish trends; other cases are mixed. Percentile windows
exclude the current bar. Indicators span observed bars across market closures;
models require recent contiguous base bars and complete, sufficiently recent
higher bars for scoring. At least 50 complete 4-hour bars are needed merely for
that time frame's EMA warm-up; more data is needed for model fitting.

## Training protocol

Each horizon is fitted independently with a three-class CPU XGBoost or
LightGBM model. Both use fixed research hyperparameters; the CLI does not
optimize or select a model using test results. Train/calibration/test partitions
use common chronological 60/20/20 boundaries across horizons.
Training labels ending at or after calibration starts, and calibration labels
ending at or after testing starts, are purged. A grid-searched scalar temperature
is chosen solely by calibration log loss. Test metrics compare raw and calibrated
probabilities against the training class-frequency baseline.

Minimum per-horizon sample counts: 500 train, 150 calibration, 150 test after
purging, with 10 training and 5 calibration examples of every class. These are
software guardrails, not proof of statistical adequacy. A horizon that lacks
enough data or tie examples stays unavailable. If all are unavailable, training
fails without writing a model. Additional walk-forward validation, confidence
intervals, robustness tests and untouched future-market evidence are necessary
before drawing performance conclusions.

Report metrics: multiclass accuracy, log loss, Brier score (sum across three
classes), class counts, calibration results, regime metrics, and a paper-only
one-position-at-a-time simulation per pair and expiry. The simulation uses
fixed unit stakes, a configured hypothetical payout and tie refund or loss.
It is not a multi-pair portfolio simulation and does not reflect actual
platform payouts, fees, entry slippage, settlement differences or execution.

## Setup and usage

From the project root:

```powershell
python -m pip install -r requirements-ml.txt
python -m pytest -q
```

First acquire sufficient data via the Phase 4 collector. Configure the API key
and DATABASE_URL privately as described in [collection setup](twelve-data.md).
For example, after setting up PostgreSQL and the key:

```powershell
python -m quantintel.collect backfill --symbols USD/CAD --start 2021-12-22 --end 2026-12-22
python -m quantintel.ftt train --symbol USD/CAD --algorithm both --payout 0.8 --output artifacts
```

Train one pair at a time initially to avoid memory and CPU pressure. Supply
`--algorithm xgboost` or `--algorithm lightgbm` to train one engine.
Training reads completed Twelve Data candles from PostgreSQL only.
Arbitrary standalone CSV training is no longer supported to preserve
data provenance. Retrain any pre-existing bundle whose report does not identify
a PostgreSQL input; the live/replay CLI rejects unverified legacy bundles.

Each algorithm writes its owned, private bundle and readable report to
`artifacts/USDCAD/<algorithm>/`. Do not commit these, underlying licensed
data or credentials to GitHub. Only load joblib bundles you created and trust:
deserialization can execute code. Keep the same Python/library versions for
training and scoring; retrain after dependency upgrades.

Start the existing collector and then request a research forecast:

```powershell
python -m quantintel.ftt predict --symbol USD/CAD --bundle artifacts/USDCAD/xgboost/model.joblib
```

The output is JSON, with modeled UP/DOWN/TIE probabilities and hypothetical
expected net returns per stake. For an 80% net payout and refunded ties,
EV(UP) = 0.8 * P(UP) - P(DOWN); analogous for DOWN. WAIT is returned unless
the best directional expected return exceeds the configured minimum edge
(0.03 stake units by default). A hypothetical losing tie can instead be modeled
using `--tie-return -1` during training. Thresholds are not validated.
No order is placed. Choosing among horizons based on the largest modeled EV
alone is not a reliable strategy.

Live scoring additionally checks a recent good collector quality report,
open market session, data age <= 120 seconds, feature readiness, and a
decision time strictly later than the model's evaluated-through timestamp.
Stale or poor-quality data and unavailable horizons yield WAIT. A live
scoring request never silently falls back to historical predictions.

Historical forward research can use `predict --as-of <ISO timestamp with timezone>`
with stored Twelve Data records. The same freshness rules apply relative to
the supplied timestamp, but the live quality-report requirement is disabled.
This replay mode is not evidence that the current live feed has been tested.

Optional CPU ML image (collector Dockerfile remains lightweight):
```bash
docker build -f Dockerfile.ml -t quantintel-ml .
```
The build and ARM deployment need verification. In production mount the model
artifact directory persistently and provide DATABASE_URL and credentials through
secure environment configuration. The one-shot prediction command remains for research. The [Phase 8 service](live-predictions.md)
provides scheduled inference, an immutable prediction ledger and exact-expiry
outcomes for explicitly registered, walk-forward-screened models; dashboard is later work.

## Verification

Run `python -m pytest -q` after installing ML dependencies. The tests include
controlled price sequences for all five horizons and both model engines,
causal prefix invariance, missing candles, split purging, calibration,
serialized-model scoring, stale feed checks and non-overlapping paper trades.
These tests establish software behavior, not real-market accuracy.
PostgreSQL integration tests from Phase 4 remain opt-in with a dedicated
TEST_DATABASE_URL. No real-data training or live paper forecasts are bundled.
