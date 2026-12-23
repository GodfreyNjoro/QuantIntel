# Phase 7.4 — Feed integrity and event-based consolidation research

This experiment investigates a different target from earlier fixed-expiry
research. It is not a trading strategy and does not change the live prediction
engine. All price input still comes exclusively from completed five-minute
Twelve Data candles in PostgreSQL. Neither command makes API requests or writes
to the database. No new SQL migration is needed.

## 1. Audit the historical feed

Run from the repository root with the ML dependencies installed and DATABASE_URL
set privately. Windows PowerShell example:

```powershell
.\.venv\Scripts\python.exe -m quantintel.events audit --symbol USD/CAD --start 2023-12-22T00:00:00Z --end 2026-12-22T16:45:00Z
```

The requested interval is start-inclusive/end-exclusive (UTC). Each invocation
writes a new directory under `artifacts/events/<run-id>/`. The audit produces
`integrity_report.json` and `monthly_integrity.csv`:

- Monthly conventional FX open-session coverage, missing slots/longest missing
  sequence, malformed OHLC, duplicates, off-grid and outside-session counts.
  Completely missing months are represented. Structural defects block event
  research; outside-session candles are excluded.
- Zero close-to-close returns, flat high/low candles, absolute return and
  high-low range quantiles in basis points, and opening gaps. Return measures
  use contiguous five-minute observations only.
- Fraction of close and all OHLC values compatible with 2–6 decimal grids.
  These are observed price-grid diagnostics, **not** the actual tick size or
  platform quote precision.
- Monthly exact-expiry tie counts/fractions for 5, 15, 30, 45 and 60 minutes,
  using complete paths in the audit interval. These are historical descriptive
  diagnostics, not inputs to the event model.
- Flags for coverage below 95%, twofold month-to-month changes in range/return
  quantiles, five-percentage-point changes in flat/tie fractions and
  fifteen-percentage-point observed precision-grid changes. Month comparison
  requires at least 1,000 expected slots and 800 valid rows in both adjacent
  months. A 20-basis-point absolute contiguous return is counted for inspection.

Missing slots can include FX holidays; anomalies require investigation and do
not prove a feed defect. The audit never fills a gap, repairs a price, infers
a bid/ask spread from OHLC, or deletes database records.

## 2. Develop the consolidation event models

```powershell
.\.venv\Scripts\python.exe -m quantintel.events develop --symbol USD/CAD --start 2023-12-22T00:00:00Z --end 2026-12-22T16:45:00Z --folds 3 --threads 2
```

This runs the integrity audit again against the very same queried history. The
cutoff in this example is the end of the previously examined USD/CAD run.
Everything in this interval is **development data**, not a new unseen holdout.

### Causal target

A candidate decision is sampled only when the existing causal consolidation
rule is ready (ADX below 20 and compressed Bollinger width relative to prior
observations, subject to the existing regime classification priority). At that
decision the upper and lower range are the highest high and lowest low of the
last 24 completed five-minute candles, including the decision candle. The
feature set also requires contiguous recent candles and completed
multi-timeframe indicators.

Sample the first eligible decision, then wait a fixed 60 minutes before taking
another eligible decision, regardless of its eventual outcome. This avoids
overlapping maximal outcome windows without selecting events using future
labels. A sampled event's 24-bar support/resistance stays frozen. For each
horizon (5, 15, 30, 45, 60 minutes), the first subsequent completed close
strictly outside the frozen range defines BREAK_DOWN or BREAK_UP. No outside
close gives STAY_INSIDE. Exactly touching a boundary at close does not break it.
Intrabar wick excursions that return inside are reported separately, never
assigned an assumed first-touch direction. This is **close-confirmed** range
persistence, not proof the price stayed inside intrabar.

All horizons require the exact full contiguous 60-minute future path, even if
an early breakout was observed. A gap or incomplete path invalidates the
common sample, with no interpolation. Training, calibration and test labels
are purged at boundaries using this longest expiry. This removes differing
sample opportunities and prevents boundary leakage.

The multinomial distribution gives coherent probabilities:
- Persistence = P(STAY_INSIDE).
- Breakout = P(BREAK_DOWN) + P(BREAK_UP).
- Direction conditional on a breakout = P(BREAK_UP) / P(breakout), when defined.

Direction skill is evaluated only on observed breakouts. These targets are
different from settlement-price UP/DOWN/TIE and cannot be used to calculate
fixed-duration payout returns.

### Model comparison and gates

The predeclared two models (regularized, standardized logistic regression and
XGBoost) use a compact causal feature set: range location/width, compression,
directional efficiency, 5/15/60-minute indicators, normalized ATR/Bollinger
width, UTC cyclic hour features. Both use expanding history with separate
chronological temperature calibration. There are 10 configurations and three
default development folds. Rare horizon classes may lack training/calibration
support; such candidates are reported as incomplete, never silently replaced.

Two transparent training-only baselines are smoothed unconditional class prior
and a smoothed prior by current location quartile within the frozen range.
Reports include multiclass log loss/Brier/accuracy, binary breakout log loss
and Brier, conditional breakout direction log loss, calibration, feature PSI
and paired day-block bootstrap uncertainty. Monthly results permit tracing
prediction-skill deterioration without looking at trade profits.

All gates must pass before locking a model:
- At least 100 events and at least 10 examples of each class in each evaluation
  fold and the pooled evaluation.
- Positive pooled skill against the strongest respective baseline for
  multiclass and binary breakout log loss and Brier, and conditional direction
  log loss.
- Positive multiclass, breakout and conditional direction log-loss skill in
  every chronological development fold.
- Breakout calibration error at most 0.05 (diagnostic threshold, not proof of
  individual forecast reliability).
- Strictly positive lower 95% paired day-block bootstrap skill bound, against
  the better baseline on each resample.
- At least 95% development candle coverage before a qualifying candidate may
  be locked.

The strongest lower skill bound ranks qualified candidates, then shorter
horizon. This is a research screen, not a multiple-testing-adjusted proof of
predictability. No cash returns, position sizing or order execution are
computed for event targets.

Outputs:
- `event_report.json` — event counts, folds, monthly metrics, failed gates,
  candidate selection or no selection;
- `event_comparison.csv` — compact comparison;
- `monthly_performance.csv` — per-month and per-configuration event skill;
- per-configuration event ledgers — frozen barriers, observed labels, baseline
  and model probabilities and conditional breakout direction;
- the integrity report and monthly integrity CSV.

An insufficient-history result still preserves the audit and a diagnostic
event report; do not reduce sample support or change thresholds merely to
force a pass.

## 3. Prospective evaluation

If the development gate qualifies a candidate and final training/calibration
succeeds, freeze it before a new forward period. The model, baselines, feature
code and library versions, and pre-cutoff candle fingerprint are preserved in
`frozen-event-research.joblib` and `forward-lock.json`. The interval begins
strictly after the local lock timestamp, which is generated after artifact
serialization. Default duration is 60 calendar days, fixed at lock time.
Evaluation refuses to run before the fixed endpoint, or if the history,
artifact or implementation changes, or future candle coverage is below 95%.
Missing future history can be repaired through the existing Twelve Data
collector. The current limited live-collection schedule alone may not provide
full coverage. The forward report is written once per run.

```powershell
.\.venv\Scripts\python.exe -m quantintel.events evaluate --run "artifacts/events/<actual-run-id>"
```

Local locks are reproducibility checks, not signed externally timestamped
certificates. Keep the clock accurate and manifests unedited. Load only trusted
locally generated joblib files. Changing the experiment requires a genuinely
new future period, not retuning on a forward report. Forward evaluation scores
the locked model on subsequently available prices; it is not a ledger of
real-time recorded forecasts.

**Neither a development-qualified nor forward-qualified event artifact is
compatible with Phase 8's live fixed-expiry model registry.** An independently
validated event-specific inference and monitoring integration is a separate
future phase. Everything remains portable to a Linux/cloud PostgreSQL
deployment using the same code, data and dependency versions.
