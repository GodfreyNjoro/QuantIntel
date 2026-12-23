# QuantIntel

Machine learning-based market regime detection and breakout prediction for short-term algorithmic trading.

QuantIntel investigates whether volatility compression, market structure and social trends can improve short-horizon breakout forecasts after trading costs. The current fixed-expiry research starts with USD/CAD using completed Twelve Data five-minute candles. Twelve Data is the sole supported market-price source.

## Current implementation

- Candle validation and chronological ordering
- PostgreSQL storage with repeatable Twelve Data ingestion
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

Activate the virtual environment before installing dependencies. Create a PostgreSQL database and set DATABASE_URL in your shell using the format in .env.example. Apply all three SQL scripts as described in the [collection guide](docs/twelve-data.md) or initialize the database with Docker Compose.

```bash
python -m quantintel.collect backfill --symbols USD/CAD --start 2025-12-01 --end 2025-12-05
```

Only the Twelve Data collector writes market prices. Training, backtesting and prediction read its PostgreSQL records; no external historical dataset is bundled.

## Twelve Data collection

The fixed-expiry research feed uses Twelve Data exclusively. Follow the [collection and deployment guide](docs/twelve-data.md) to configure credentials privately, run a historical backfill, and start scheduled live collection. Legacy alternate-feed acquisition commands are retired.

## Fixed-expiry prediction research

See the [Phase 5 training and scoring guide](docs/ftt-prediction.md). Install optional ML dependencies with `python -m pip install -r requirements-ml.txt`. The command-line engine fits models and produces research-only probabilities from the stored feed; real-market training and performance validation must be performed against the operator’s database.

## Walk-forward evaluation

Use `python -m quantintel.backtest run --symbols USD/CAD` after acquiring enough history. The [Phase 6 guide](docs/walk-forward.md) explains the locked-holdout protocol, independent per-pair reports and forward drift diagnostics. All metrics require real historical input before market performance can be assessed.

## Phase 7 — Historical population and validation

Use the [Phase 7 guide](docs/phase7-history.md) for quota planning, a pilot backfill, coverage/feature readiness reporting and the existing walk-forward validation workflow. Actual market-data population and fitting must run with your private local or cloud database.

## Phase 7.1 — Rate-limit management

Follow the [upgrade and recovery guide](docs/rate-limits.md) for the additive PostgreSQL migration, unified rolling limits, live priority, provider minute cooldowns, checkpoint resumption and bounded gap repair. Existing daily blocks are preserved.

## Phase 7.3 — Adaptive regime-aware research

The [adaptive research guide](docs/adaptive-research.md) covers causal volatility and range features, rolling and regime-specific model comparisons, stronger benchmarks, fold stability gates and a frozen prospective evaluation. Run `python -m quantintel.adaptive develop` with an explicit previously examined development cutoff. No adaptive artifact is eligible for live registration; market prices still come only from the existing Twelve Data database.

## Phase 7.4 — Historical feed integrity and event research

The [event research guide](docs/event-research.md) provides monthly Twelve Data feed diagnostics, causal non-overlapping consolidation events, close-confirmed range persistence and breakout-direction modeling, and an independent prospective evaluation protocol. These event targets are separate from fixed-expiry settlement labels and event artifacts cannot be registered in the live engine.

## Phase 7.5 — Independent range intelligence

The [range intelligence guide](docs/range-intelligence.md) describes dedicated binary research models for recorded OHLC range persistence, close-confirmed breakout occurrence, and conditional breakout direction. Each task is independently calibrated, benchmarked, screened and prospectively locked; probabilities must not be interpreted as a combined trading signal or live fixed-expiry prediction.

## Phase 7.6 — Market intelligence dashboard

The [dashboard guide](docs/market-dashboard.md) introduces a local, read-only market monitor for completed Twelve Data candles, rolling consolidation ranges, independent frozen Phase 7.5 probabilities, quota/quality status and forward-test coverage. The dashboard cannot register, retrain or evaluate a model, and only displays estimates for fresh, cooldown-eligible decision slots. The original forward locks and evaluation protocol are unchanged.

## Phase 7.7 — Continuous collection and prospective forecast tracking

The [continuous collection guide](docs/continuous-prospective.md) introduces an opt-in single-pair 24-hour collector, bounded quota-aware insert-only gap recovery, timestamped independent forecast publication and post-end outcome tracking. The dashboard shows publication history, recovery progress and operational alerts. The original Phase 7.5 locks and formal evaluation are unchanged; the new ledger is separate and never replays missed live forecasts.

## Phase 7.7.1 — Revision-aware data quality

The [revision management guide](docs/revision-management.md) documents immutable candle revision audits, a versioned live quality policy, accurate collector logging and separate dashboard freshness and consistency indicators. The policy allows earlier candle revisions to be logged without overwriting observations or disabling an otherwise valid current candle. A newest-candle conflict still blocks forecasts. No new database migration, additional data feed, API credits or model retraining are required.

## Phase 7.8 — Operational reliability and notifications

The [operations guide](docs/operations.md) adds an independent health monitor, opt-in Telegram notices for actual recorded research estimates, daily operational summaries, verified PostgreSQL and frozen-run backups, and optional Windows logon supervision. It uses the existing Twelve Data collector and prospective ledger, with no additional market-data requests or changes to the original study. The monitor can use native PostgreSQL backup tools on a future cloud host.

## Phase 8 — Live research predictions

The [Phase 8 guide](docs/live-predictions.md) describes the optional read-only-artifact prediction service, explicit approved-model registration, scheduled WAIT/forecast cycles and exact-expiry outcome tracking without additional API credits. The service is inactive until enabled and will abstain without an eligible trained bundle.

## Research roadmap

1. Historical data acquisition and quality checks
2. Exploratory analysis and causal feature engineering
3. Hidden Markov regime detection and breakout classification
4. Chronological validation, calibration and cost-aware backtesting
5. Social trend research and platform integration
6. Dashboard and paper trading

See [integration notes](docs/integrations.md) for Olymp Trade and TikTok access requirements.

## Limitations

The current release is a data foundation, not a validated trading strategy. The live feed collector and research model pipeline are implemented. Credentialed operation and real-data fitting take place in the operator’s environment; successful fitting alone does not establish a predictive advantage or verified platform price alignment. No real-money orders are supported.

