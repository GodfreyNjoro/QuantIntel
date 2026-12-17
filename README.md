# QuantIntel

Machine learning-based market regime detection and breakout prediction for short-term algorithmic trading.

QuantIntel investigates whether volatility compression, market structure and social trends can improve short-horizon breakout forecasts after trading costs. The initial research focuses on EUR/USD using completed 15-minute candles.

## Current implementation

- CSV candle validation and chronological ordering
- PostgreSQL storage with repeatable imports
- Schema for timestamped social trend observations
- Data validation tests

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

## Research roadmap

1. Historical data acquisition and quality checks
2. Exploratory analysis and causal feature engineering
3. Hidden Markov regime detection and breakout classification
4. Chronological validation, calibration and cost-aware backtesting
5. Social trend research and platform integration
6. Dashboard and paper trading

See [integration notes](docs/integrations.md) for Olymp Trade and TikTok access requirements.

## Limitations

The current release is a data foundation, not a validated trading strategy. Live feeds, model training, execution and performance evaluation are pending. No real-money orders are supported.
