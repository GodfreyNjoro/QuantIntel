# QuantIntel

Machine learning-based market regime detection and breakout prediction for short-term algorithmic trading.

QuantIntel investigates whether volatility compression, market structure and social trends can improve short-horizon breakout forecasts after trading costs. The initial research focuses on EUR/USD using completed 15-minute candles.

## Current implementation

- CSV candle validation and chronological ordering
- PostgreSQL storage with repeatable imports
- Schema for timestamped social trend observations
- Data validation tests
- Causal feature engineering and triple-barrier research labels
- Twelve Data five-minute historical and live collection with UTC normalization, durable API quotas, PostgreSQL checkpoints and quality reports
- Complete 15M, 30M, 1H and 4H OHLC aggregation
- Exact-expiry DOWN/TIE/UP labels for five durations, causal multi-timeframe features, XGBoost and LightGBM training, chronological purging, calibration and paper-only evaluation
- Common-opportunity walk-forward model and duration comparisons, locked final holdout, payout sensitivity, drawdown, UTC-day bootstrap intervals and feature drift diagnostics

## Getting started

Use Python 3.11 or 3.12 and a running PostgreSQL instance.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m pytest
```

Activate the virtual environment before installing dependencies. Create a PostgreSQL database and set DATABASE_URL in your shell using the format in .env.example. Apply sql/schema.sql using psql or your database client.

```bash
python -m quantintel.ingest data/eurusd.csv --symbol EURUSD --source dukascopy --minutes 15
```

The CSV must contain timestamp, open, high, low and close columns. Supply completed candles with explicit UTC timestamps. Obtain data from an authorized provider; no historical dataset is bundled.

## Twelve Data collection

The fixed-expiry research feed now uses Twelve Data. Follow the [collection and deployment guide](docs/twelve-data.md) to configure credentials privately, run a historical backfill, and start scheduled live collection. The original historical research workflows are preserved.

## Fixed-expiry prediction research

See the [Phase 5 training and scoring guide](docs/ftt-prediction.md). Install optional ML dependencies with `python -m pip install -r requirements-ml.txt`. The command-line engine fits models and produces research-only probabilities from the stored feed; real-market training and performance validation are still pending.

## Walk-forward evaluation

Use `python -m quantintel.backtest run --symbols USD/CAD` after acquiring enough history. The [Phase 6 guide](docs/walk-forward.md) explains the locked-holdout protocol, independent per-pair reports and forward drift diagnostics. All metrics require real historical input before market performance can be assessed.

## Phase 7 — Historical population and validation

Use the [Phase 7 guide](docs/phase7-history.md) for quota planning, a pilot backfill, coverage/feature readiness reporting, separate authorized Dukascopy imports and the existing walk-forward validation workflow. Actual market-data population and fitting must run with your private local or cloud database.

## Phase 7.1 — Rate-limit management

Follow the [upgrade and recovery guide](docs/rate-limits.md) for the additive PostgreSQL migration, unified rolling limits, live priority, provider minute cooldowns, checkpoint resumption and bounded gap repair. Existing daily blocks are preserved.

## Research roadmap

1. Historical data acquisition and quality checks
2. Exploratory analysis and causal feature engineering
3. Hidden Markov regime detection and breakout classification
4. Chronological validation, calibration and cost-aware backtesting
5. Social trend research and platform integration
6. Dashboard and paper trading

See [integration notes](docs/integrations.md) for Olymp Trade and TikTok access requirements.

## Limitations

The current release is a data foundation, not a validated trading strategy. The live feed collector and research model pipeline are implemented. Actual credentialed operation, real-data model fitting, platform price alignment, and real-market performance evaluation are pending. No real-money orders are supported.

