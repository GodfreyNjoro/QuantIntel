# Phase 6 — Walk-forward model and expiry evaluation

This stage is a research backtester, not a trading bot. It compares XGBoost
and LightGBM across the five supported durations for each requested currency
pair. It uses the same Twelve Data feed-price proxy and completed,
five-minute candle conventions as [Phase 5](ftt-prediction.md). No order is
placed, and no real-market performance has been established by the software tests.

## Method

1. Construct causal multi-timeframe features. Keep only decisions at which
   every horizon has a fully observed exact-expiry label, including contiguous
   base candles through expiration. All candidate algorithms and durations
   share the same validation decision timestamps. This deliberately sacrifices
   some short-horizon observations to make comparisons fairer.
2. Set the calendar-time development and final holdout boundaries before
   inspecting outcomes. Default: the last 20% of the eligible calendar span
   is held out; an explicit UTC date/time can be supplied instead.
3. Within development, the first evaluation begins at 65% of the development
   calendar span; the preceding 15% is calibration and the initial training
   window is approximately 50%. Each subsequent fold expands historical
   training data and rolls its fixed-duration calibration window forward.
4. Purge all candidates conservatively using the longest (60-minute) label
   end. Training labels finish strictly before calibration begins;
   calibration labels finish strictly before testing begins; evaluation
   labels finish strictly before the next boundary. A model never uses
   evaluation outcomes to fit or calibrate probabilities.
5. Fit each algorithm/horizon independently with unchanged hyperparameters
   (CPU tree count is configurable for research). Calibrate a single
   temperature using only that fold's calibration rows. Retain candidates
   only if they complete every development fold. Report failures; do not
   silently compare partial coverage.
6. Lock one candidate per pair by the greatest fixed-policy hypothetical
   net return per common validation opportunity among candidates meeting
   minimum trade count, positive net return and positive log-loss skill
   against the training-prior baseline. If none meet the screen, evaluate
   the highest-net benchmark only, with status `benchmark_only`. Never
   choose a replacement by looking at the final holdout.
7. Refit and calibrate only the locked candidate using preceding data;
   evaluate once on the final holdout. The holdout is reported even if
   it performs poorly. A model bundle is saved for forward **paper**
   scoring only when both descriptive screens pass. These screens are
   not evidence of a statistically reliable trading edge.

The holdout is untouched by **this run's** selection. If it was previously
used in another run, viewed, or used to tune settings, it is no longer a
genuinely unseen sample. Do not repeat selection after inspecting holdout
results; acquire fresh future data for further independent evaluation.

## Metrics

For each complete candidate, the report records each fold and pooled
development results. The final holdout is reported for only the locked
candidate. Metrics include:

- Three-class accuracy, multiclass log loss and Brier score, with an expanding
  training-class-prior baseline and relative log-loss skill. Apply the same
  hypothetical policy to the prior baseline and report the improvement in net
  stake units per opportunity.
- Model confidence, class frequencies and performance attributed to the
  actual market-regime rule used by the feature engine.
- Wins, losses, ties, participation, fixed-unit net result per trade and
  per common opportunity, maximum drawdown and longest economic losing and
  winning streaks (a refunded tie breaks a streak; a losing tie extends it).
- Payout sensitivity from 60% to 95%, including the configured payout.
  The decision rule is recomputed at each hypothetical payout. These are
  descriptive scenarios, not automatically tuned payout choices.
- Exploratory 95% UTC decision-day-block bootstrap interval for net stake
  units per opportunity when at least 10 days are available. Days with no
  trades are included. It captures within-day dependence, not all
  multi-day dependence, multiple-testing effects, or nonstationarity.
- Population stability index (PSI) for each feature, based only on training
  quantile bins. The default 0.2 flag is a heuristic for distribution shift;
  shift is not equivalent to outcome degradation. Reported metrics and
  validation folds may be inspected for model-performance deterioration.

Paper simulations allow at most one active position per pair/horizon.
Stake size is one fixed unit, with no compounding, leverage or portfolio
capital assumptions. The selected candidate's trade ledger is included.
Regime results attribute the actual simulated trades, without independently
opening overlapping positions per regime.

Separate pair/horizon simulations are **not** a jointly tradable portfolio.
The price at the close is an analytical proxy; actual platform prices,
publication/entry latency, fees, OTC products and settlement can differ.
Payout and tie treatment are hypothetical, not broker-verified.

## Run with stored Twelve Data

Install optional ML requirements and run the Phase 4 collector first:

```powershell
python -m pip install -r requirements-ml.txt
python -m quantintel.backtest run --symbols USD/CAD --folds 3 --payout 0.8
```

Training/evaluation uses stored Twelve Data candles only. Regenerate old
drift references without PostgreSQL input provenance before forward checks. To predefine the
holdout boundary, use:

```powershell
python -m quantintel.backtest run --symbols USD/CAD --folds 3 --holdout-start 2026-10-01T00:00:00Z
```

Compare all five requested pairs sequentially (each requires adequate
history and enough DOWN/TIE/UP examples):

```powershell
python -m quantintel.backtest run --symbols EUR/USD USD/CAD USD/CHF GBP/USD USD/JPY --algorithm both --folds 3 --threads 2
```

A default three-fold, two-algorithm run performs up to 30 development
fits plus one locked final fit per pair. Start with one pair and inspect
memory/time before expanding. With insufficient rows or class examples,
the program reports the inability to evaluate rather than inventing results.
The optional `--trees` and `--algorithm` switches can speed a smoke test;
do not change them repeatedly based on holdout performance.

Each execution writes a uniquely named, private run directory under
`artifacts/backtests/`. Files include:

- `summary.json`: pair-by-pair research status.
- `USDCAD/report.json`: detailed fold, candidate, locked holdout, and regime
  metrics, payout sensitivity, uncertainty and drift flags.
- `USDCAD/candidate_comparison.csv`: comparable development metrics.
- Selected validation and holdout prediction/trade CSVs, if available.
- `USDCAD/drift_reference.json`: fitted training-only reference bins.
- `USDCAD/selected-model.joblib`: only if both descriptive screens passed;
  compatible with the Phase 5 prediction command, for research only.

Generated market-derived records and trained models stay local and are
ignored by Git. Do not publish licensed feed data or load untrusted bundles.

## Forward drift check

After the evaluation range ends and at least 150 new ready observations
have accumulated, use the reference file from the locked candidate:

```powershell
python -m quantintel.backtest drift --symbol USD/CAD --reference artifacts/backtests/<run>/USDCAD/drift_reference.json --since 2026-12-23T00:00:00Z
```

Replace the sample date with an actual timestamp strictly after the
reference's evaluated-through time. The test compares new feature values to
fixed training bins; it does not update the model or trigger orders.
Outcome-drift monitoring in live operation and automatic scheduling are later
work.

## Verification

```powershell
python -m pytest -q
```

Phase 6 tests use controlled candle sequences. They cover common decision
timestamps, boundary purging, locking the holdout candidate, point-in-time
data availability, overlapping-trade prevention, P&L and drawdown, payout
policy, block bootstrap, feature drift, both CPU classifiers and report export.
Real-market backtesting requires independently collected historical data.
