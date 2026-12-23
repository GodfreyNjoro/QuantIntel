# Phase 7.3 — Adaptive market-regime research

The original XGBoost/LightGBM backtest remains available. This phase is a separate,
stricter experiment: previously inspected validation **and** holdout data may be
used for development, but cannot be claimed as an independent test again.

The adaptive command reads completed five-minute Twelve Data candles from
PostgreSQL. It makes no provider requests, adds no database tables, changes no
collector configuration, and does not place orders.

## Develop on known history

Install the ML requirements if not already installed. Set the database connection
in the shell privately; use the same database connection as the prior audit.

Windows PowerShell example (the cutoff is the end of the previously examined
USD/CAD run, not an independently held-out date):

```powershell
.\.venv\Scripts\python.exe -m quantintel.adaptive develop --symbol USD/CAD --development-end 2026-12-22T16:45:00Z --folds 3 --threads 2
```

On Linux or another environment with the ML requirements installed, use
`python -m quantintel.adaptive` with the same arguments. A run compares 20
configurations (four recipes × five horizons); training separate specialists can
take substantially longer than the original backtest. The default is 100 trees
per fit and a two-thread budget for boosted trees.

| Recipe | Training history | Features | Model routing |
|---|---|---|---|
| expanding_xgb | All available | Existing | Pooled XGBoost control |
| rolling180_xgb | Last 180 calendar days | Adaptive | Pooled XGBoost |
| regime365_xgb | Last 365 calendar days | Adaptive | Pooled and regime specialists |
| regime365_lgbm | Last 365 calendar days | Adaptive | Pooled and regime specialists |

The fixed recipes/horizons are compared on common decision times with fully
observed labels at all five expiries. Training and calibration precede each
evaluation and common 60-minute labels are purged at all boundaries. Adaptive
features normalize volatility, ATR, Bollinger width and range-width features
against trailing medians (excluding the current observation). Prior range
location/breakout, range-to-ATR, directional efficiency, compression and fixed
UTC time buckets are added. The UTC buckets are coarse session proxies, not
DST-adjusted exchange-session boundaries. The original feature regime is
preserved; bullish and bearish expert rows share the trending specialist.
Sparse regimes fall back to the calibrated pooled model rather than extrapolating
a poorly supported expert. Each specialist and pooled estimator has its own
chronologically separate temperature calibration.

Baselines are training-frequency prior, regularized standardized logistic
regression, and predeclared 60% conditional-on-non-tie momentum/reversal
heuristics (training-only tie rate; zero momentum falls back to the prior).
All baselines use the same decision times, payout and non-overlap rules.
Baseline probabilities, route and outcomes are recorded for the selected
candidate's development ledger.

A candidate must pass **all** of:
- At least 100 selected hypothetical trades in each development fold (or the
  larger predeclared `--minimum-trades`), and positive net per opportunity in
  every fold;
- Positive pooled net exceeding every benchmark, including no-trade;
- Lower multiclass log loss and Brier error than the best respective benchmark;
- Top-class expected calibration error (ECE) no more than 0.03 (a screening
  threshold, not proof that every directional probability is calibrated);
- A positive lower bound of the pooled UTC-day bootstrap interval.

Qualified candidates are ranked by the lower confidence bound, then benchmark
net advantage, then shorter duration. This is a research screen, not a
multiple-comparison-adjusted significance test. The report contains explicit
failed checks, top-class calibration bins/ECE, pooled and per-fold results,
regime and routing diagnostics, raw and adaptive-feature PSI, and trade
drawdowns. Reported simulated returns use a fixed 80% payout, 0.03 expected net
edge, tie refund and one active hypothetical position at a time. Feed prices,
costs, actual platform quotes, latency, payout and fill availability may differ.

## Outputs and prospective test

Runs are written under `artifacts/adaptive/<run-id>/`:
- `report.json` — full development report, including failed checks;
- `candidate_comparison.csv` — compact comparison of all configurations;
- `development_predictions.csv` — common-opportunity predictions, only if a
  candidate qualified and could be frozen;
- `forward-lock.json` and `frozen-research.joblib` — only if a candidate qualified
  and could be fitted/calibrated one final time using strictly pre-cutoff data.

No qualifying candidate means no lock and no model artifact. Do not relax
criteria repeatedly just to make a candidate pass.

When a candidate qualifies, its weights, calibration, baselines, payout,
feature implementation, package versions and historical input fingerprint are
frozen. The prospective period starts at the first five-minute boundary
strictly after the local lock timestamp (after serialization); the default
duration is 60 calendar days, fixed before evaluation. No future labels are read
by development. The future test is retrospective scoring of the locked model
on subsequently observed prices, not real-time recorded forecasts.

```powershell
.\.venv\Scripts\python.exe -m quantintel.adaptive status --run "artifacts/adaptive/<actual-run-id>"
.\.venv\Scripts\python.exe -m quantintel.adaptive evaluate --run "artifacts/adaptive/<actual-run-id>"
```

The status command reports timing without scoring outcomes. Evaluation refuses to
run before the fixed endpoint, requires at least 95% conventional FX candle
coverage during the period, and rejects changed development history, changed
feature/core implementation, incompatible library versions, or a mismatched
artifact SHA-256. Keep the run directory intact and use the exact environment
versions recorded in the lock. The current default 12-hour live schedule alone
may not provide full forward coverage: complete the missing Twelve Data candles
with the existing quota-aware historical backfill before evaluating. Holidays can
count as missing under the conventional calendar. No data are imputed. Only rows
with complete causal features and common labels inside the forward interval are
scored. The same predeclared pooled gates are applied once; a completed report
is not overwritten by another sequential evaluation. It also saves forward
predictions and the non-overlapping trade ledger.

These local locks are reproducibility checks, not signed or externally
timestamped certificates. Keep the manifest unedited, the clock accurate, and
the experiment/version predeclared; do not choose a favourable run after viewing
its outcomes. A rerun or any design change requires a genuinely new future
test interval. Only load trusted locally generated joblib files. SHA-256
detects accidental modification, not malicious replacement of both manifest and
artifact.

## Live scoring and portability

**Phase 8 registration is deliberately unsupported for the adaptive artifacts,
even after a forward screen passes.** Its feature schema and prediction
interface are different. The existing live engine remains unchanged. A
separate integration and forward-scoring verification is needed before allowing
adaptive models into the live registry. No external data providers, new secrets
or cloud-specific services are introduced. Persist the database and artifacts
during future migration and preserve the locked Python dependency versions.
