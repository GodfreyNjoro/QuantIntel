# Phase 7.5 — Independent range intelligence research

Separates the Phase 7.4 multiclass problem into three distinct binary probability
forecasts. This is a **new research hypothesis**, not a retrospective relaxation
of the earlier model gate. All previously examined history remains development
data. Only Twelve Data five-minute OHLC records in PostgreSQL are read; no
additional provider calls, database schema changes, or orders are made.

## Targets and sampling

Each consolidation decision freezes the support and resistance from the last
24 completed five-minute candles. Use the existing causal consolidation
detector and the same fixed 60-minute, outcome-independent cooldown. Require
a fully observed contiguous 60-minute future candle path for all compared
horizons (5/15/30/45/60 minutes); missing data invalidates all labels. Purge
all train/calibration/evaluation partitions by the longest label end.

The three targets are:

| Task | Positive class | Negative class |
|---|---|---|
| persistence | No recorded high ABOVE or low BELOW the frozen range | At least one recorded OHLC excursion outside |
| breakout | Any completed close strictly outside the frozen range | No confirmed close outside |
| direction | First completed close outside is above resistance | First completed close outside is below support |

Boundary equality is inside. A wick-only excursion is negative for persistence,
but not a close breakout. OHLC cannot establish the intrabar path beyond its
recorded extrema, price executable at a platform, bid/ask spreads, or the
platform's InZone settlement definition.

Direction probabilities mean P(upward first close break **given** a close
break). Non-breaks are excluded from directional training/calibration and
evaluation, not mislabeled as DOWN. Predict the conditional probability for
every eligible decision before evaluating it on the subset that subsequently
breaks. The ledgers therefore keep both all opportunities and the scored
subset. The three independently calibrated binary outputs are not a joint
probability distribution. Persistence and confirmed breakout are disjoint; the
development report flags any same-horizon model-pair probability sum above
one instead of silently rescaling it. No combined live inference is supported.

## Features, models and baselines

Keep the compact Phase 7.4 features, removing raw range-width-to-ATR from model
inputs and replacing it with its logarithmic ratio to a strictly prior
288-observation rolling median (minimum 144 observations). Normalize the
relative price width similarly, and include distance to the nearest range
edge. This uses only completed observations before the current candle for
normalization and is performed **before** event sampling and labeling. The
raw width/ATR measurement remains in the dataset solely for PSI comparison.

Compare standardized regularized logistic regression and binary XGBoost for
each task/horizon (30 proposed configurations). Each model is separately
sigmoid-calibrated on chronological calibration rows. A negative calibration
slope falls back to the smoothed calibration class frequency rather than
reversing the estimator; this fallback is reported per fold.

Three baselines use the same task and decision rows:
- smoothed unconditional training class prior;
- smoothed training class rate by range-location quartile;
- compact geometry-only logistic regression using range location, distance
  to the nearest edge, normalized range/ATR and normalized relative width,
  calibrated on the same chronological calibration window.

These are stronger controls than simply predicting a dominant class. For the
direction task all baselines use only realized breaks in training/calibration
and evaluation. They forecast conditional probabilities on all eligible rows.

## Run on known history

Windows PowerShell, from the repository root with DATABASE_URL configured
privately and existing ML requirements installed:

```powershell
.\.venv\Scripts\python.exe -m quantintel.ranges develop --symbol USD/CAD --start 2023-12-22T00:00:00Z --end 2026-12-22T16:45:00Z --folds 3 --threads 2
```

Linux uses `python -m quantintel.ranges` with the same arguments. This first
re-runs the price integrity audit on the same snapshot. Structural defects
block development; conventional holidays and distribution flags remain
investigation diagnostics. Insufficient class support is recorded separately
per task/horizon/failed fold before fitting, and may invalidate both model
types at that horizon. No support threshold is automatically reduced.

The default acceptance screen requires:
- At least 500 training and 150 calibration labeled rows with at least 10
  and five of each binary class respectively.
- At least 100 evaluated rows and 10 of each class in every fold and pooled
  development (a larger `--minimum-events` may be predeclared).
- Positive relative binary log-loss skill and positive Brier improvement
  against the best respective baseline, in every fold and pooled.
- Pooled binary expected calibration error at most 0.05, each fold at most
  0.08 (screening limits, not guarantees).
- A strictly positive pooled lower 95% paired UTC-day bootstrap bound for
  log-loss skill against the best baseline within each resample.

The paired day bootstrap uses 500 predeclared resamples. This is a screening
procedure, not a multiple-comparison-adjusted significance guarantee. Rank
qualified candidates per task by lower confidence bound, then shorter horizon.
Freeze at most one candidate **per objective** after final fit and calibration
on pre-cutoff rows only. Require development coverage of at least 95% of the
conventional FX calendar before locking. No passing candidate means no lock
for that objective, irrespective of whether another objective succeeds.

Outputs under `artifacts/ranges/<run-id>/`:
- `range_report.json`: independent acceptance checks, incomplete candidates,
  fold/monthly metrics, uncertainty, feature PSI and probability-coherence
  diagnostics.
- `range_comparison.csv`: compact candidate comparison.
- `monthly_performance.csv`: task-specific monthly binary skill.
- `integrity_report.json` and `monthly_integrity.csv`: source data diagnostics.
- Per-task/configuration development prediction ledgers, including the
  `scored` flag and nullable conditional direction outcome.
- If qualified, `locks/<task>/forward-lock.json` and
  `locks/<task>/frozen-range-research.joblib`.

An insufficient-data result preserves the audit and a diagnostic report.

## Prospective research

Each qualifying task gets its own frozen weights, calibrator, three baselines,
feature reference, selection, source fingerprint, implementation hash and
dependency version lock. Any locked tasks in the same run share a future
interval beginning at the next five-minute boundary after model serialization;
the default is 60 calendar days, fixed when locking.

```powershell
.\.venv\Scripts\python.exe -m quantintel.ranges status --run "artifacts/ranges/<actual-run-id>"
.\.venv\Scripts\python.exe -m quantintel.ranges evaluate --run "artifacts/ranges/<actual-run-id>" --task breakout
```

Only evaluate a task that has its own lock. The status command reports schedule
without inspecting outcomes. Evaluation is refused before the fixed endpoint
or if the model, history, code, dependency versions or artifact checksum
change. Require at least 95% forward candle coverage and enough labeled task
events; repair missing Twelve Data history via the existing quota-aware
collector, not interpolation. Reuse the same predeclared pooled support,
skill, calibration and uncertainty checks on the held future interval. A
completed forward report is not overwritten on subsequent sequential
evaluation attempts. The code scores the frozen model retrospectively against
subsequently observed candles, not real-time published forecasts.

Keep the local manifests and clock accurate; these are reproducibility checks,
not externally signed timestamps. Only load trusted locally generated joblib
files. Do not select a favourable lock after looking at future outcomes. A
redesign requires a genuinely new prospective interval.

## Deployment boundaries

These are research-only binary target models, not fixed-expiry settlement
models or a joint probability engine. No artifact is accepted by the Phase 8
live registry, even if a forward task gate passes. An event-specific inference
and monitoring integration, independently tested with the actual market feed
and relevant quote/settlement definitions, is separate future work. Code,
database and artifact directories remain portable to Linux/cloud environments
with the locked dependency versions.
