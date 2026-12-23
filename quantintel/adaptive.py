"""Phase 7.3: regime-aware development and a prospectively locked forward test.

This is deliberately separate from the live registry. All previously examined
history is development data; no adaptive artifact is eligible for live scoring.
"""
import argparse
import hashlib
import io
import json
import logging
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import psycopg
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from quantintel.backtest import write_json
from quantintel.ftt import atomic_write, now_utc, read_candles
from quantintel.ftt_backtest import (
    InsufficientData, PROB_COLS, Window, common_opportunities,
    daily_bootstrap, distribution_reference, feature_drift, paper_ledger,
    purged_window, trade_stats,
)
from quantintel.ftt_features import (
    BASE_STEP, FEATURE_COLUMNS, HORIZONS, TIMEFRAMES, build_ftt_features, completed_candles,
)
from quantintel.ftt_model import MIN_CLASS_ROWS, MIN_ROWS, build_estimator, calibrate, metrics, temperature_scale
from quantintel.twelve_data import SYMBOLS, market_open

LOG = logging.getLogger(__name__)
VERSION = 1
POLICY = {"payout": .8, "edge": .03, "tie_return": 0.}
BASELINES = ("prior", "logistic", "momentum", "mean_reversion")
RECIPES = {
    "expanding_xgb": ("xgboost", None, False, False),
    "rolling180_xgb": ("xgboost", 180, True, False),
    "regime365_xgb": ("xgboost", 365, True, True),
    "regime365_lgbm": ("lightgbm", 365, True, True),
}
SCALE_KEYS = ("atr_relative", "volatility_20", "bb_width", "range_width")
NORMALIZED = tuple(f"m{m}_{k}" for m in TIMEFRAMES for k in SCALE_KEYS)
EXTRA = ("range_location", "range_breakout", "range_to_atr", "directional_efficiency",
         "compression_ratio", "utc_00_07", "utc_07_13", "utc_13_17", "utc_17_24")
ADAPTIVE_COLUMNS = tuple(c for c in FEATURE_COLUMNS if c not in NORMALIZED) + tuple(
    f"{c}_relative_to_history" for c in NORMALIZED) + EXTRA
GROUPS = ("consolidating", "trending", "volatile", "mixed")
MIN_FORWARD_COVERAGE = .95
MAX_CALIBRATION_ECE = .03


def utc(value):
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError("Timestamp must include a timezone")
    return stamp.tz_convert("UTC")


def grid(value):
    stamp = utc(value)
    if stamp != stamp.floor("5min"):
        raise ValueError("Boundary must align with the five-minute UTC grid")
    return stamp


def candles_as_of(frame, end):
    if frame.empty:
        raise InsufficientData("No candle history")
    candles = completed_candles(frame, end)
    candles = candles.loc[candles.timestamp.map(market_open)].reset_index(drop=True)
    if candles.empty:
        raise InsufficientData("No completed open-session candles")
    return candles


def adaptive_features(candles):
    """Only past/closed candles enter a feature; rolling reference excludes current row."""
    f = build_ftt_features(candles)
    for col in NORMALIZED:
        median = f[col].shift(1).rolling(288, min_periods=144).median()
        f[col + "_relative_to_history"] = f[col] / median.where(median > 0)
    candle = candles.set_index("timestamp").reindex(f.timestamp)
    c = candle.close.to_numpy(dtype=float)
    high = candle.high.shift(1).rolling(24).max().to_numpy()
    low = candle.low.shift(1).rolling(24).min().to_numpy()
    width = high - low
    atr = f.m5_atr_relative.to_numpy() * c
    f["range_location"] = (c - low) / np.where(width > 0, width, np.nan)
    f["range_breakout"] = (np.maximum(c-high, 0) - np.maximum(low-c, 0)) / np.where(atr > 0, atr, np.nan)
    f["range_to_atr"] = width / np.where(atr > 0, atr, np.nan)
    close = pd.Series(c)
    path = close.diff().abs().rolling(24).sum()
    f["directional_efficiency"] = (close-close.shift(24)).abs() / path.where(path > 0)
    f["compression_ratio"] = f.m5_bb_width / f.m5_bb_width.shift(1).rolling(288, min_periods=144).median().replace(0, np.nan)
    hour = f.decision_at.dt.hour
    for a, b in ((0, 7), (7, 13), (13, 17), (17, 24)):
        f[f"utc_{a:02d}_{b:02d}"] = ((hour >= a) & (hour < b)).astype(float)
    f["regime_group"] = f.regime.replace({"bullish": "trending", "bearish": "trending"})
    contiguous = f.timestamp.diff().eq(BASE_STEP).rolling(24).sum().eq(24)
    f["ready"] &= contiguous & np.isfinite(f[list(ADAPTIVE_COLUMNS)]).all(axis=1)
    return f


def development_windows(start, end, folds):
    start, end = utc(start), grid(end)
    if not 3 <= folds <= 6 or not start < end:
        raise ValueError("Require 3–6 development folds and an increasing range")
    span = end-start
    first = (start + span*.55).floor("5min")
    calibration = min(pd.Timedelta(days=90), (span*.15).floor("5min"))
    bounds = pd.date_range(first, end, periods=folds+1).floor("5min")
    if calibration < BASE_STEP or bounds.has_duplicates:
        raise InsufficientData("Insufficient chronological span")
    return [Window(f"development_{i+1}", left-calibration, left, right)
            for i, (left, right) in enumerate(zip(bounds[:-1], bounds[1:]))], calibration


def rolling_parts(parts, window, days):
    train, cal, test = parts
    if days is not None:
        train = train[train.decision_at >= window.calibration_start-pd.Timedelta(days=days)]
    return train, cal, test


def enough(train, cal, target):
    return (len(train) >= MIN_ROWS[0] and len(cal) >= MIN_ROWS[1]
            and all(part[target].value_counts().get(i, 0) >= minimum
                    for part, minimum in zip((train, cal), MIN_CLASS_ROWS) for i in range(3)))


def fit_classifier(train, cal, target, columns, algorithm, threads, trees):
    if not enough(train, cal, target):
        raise InsufficientData("Insufficient training/calibration class support")
    if algorithm == "logistic":
        estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=42))
    else:
        estimator = build_estimator(algorithm, threads=threads, trees=trees)
    estimator.fit(train[list(columns)], train[target].astype(int))
    if tuple(estimator.classes_) != (0, 1, 2):
        raise ValueError("Unexpected classifier classes")
    temperature = calibrate(estimator.predict_proba(cal[list(columns)]), cal[target].astype(int))
    return {"estimator": estimator, "temperature": temperature, "columns": list(columns)}


def predict_classifier(model, data):
    raw = model["estimator"].predict_proba(data[model["columns"]])
    return temperature_scale(raw, model["temperature"])


def fit_recipe(parts, window, recipe, minutes, threads=2, trees=100):
    algorithm, days, normalize, routed = RECIPES[recipe]
    train, cal, _ = rolling_parts(parts, window, days)
    target = f"target_{minutes}"
    columns = ADAPTIVE_COLUMNS if normalize else FEATURE_COLUMNS
    pooled = fit_classifier(train, cal, target, columns, algorithm, threads, trees)
    experts, support = {}, {}
    for group in GROUPS:
        if not routed:
            break
        tr, ca = train[train.regime_group == group], cal[cal.regime_group == group]
        support[group] = {"train": len(tr), "calibration": len(ca), "expert": False}
        if enough(tr, ca, target):
            experts[group] = fit_classifier(tr, ca, target, columns, algorithm, threads, trees)
            support[group]["expert"] = True
    return {"pooled": pooled, "experts": experts, "support": support,
            "recipe": recipe, "minutes": minutes,
            "training_rows": len(train), "calibration_rows": len(cal),
            "last_train_label": train.end_60.max().isoformat(),
            "last_calibration_label": cal.end_60.max().isoformat(),
            "drift_reference": distribution_reference(train, columns),
            "raw_drift_reference": distribution_reference(train, FEATURE_COLUMNS)}


def predict_recipe(model, data):
    predicted = predict_classifier(model["pooled"], data)
    route = np.full(len(data), "pooled", dtype=object)
    for group, expert in model["experts"].items():
        mask = data.regime_group.eq(group).to_numpy()
        if mask.any():
            predicted[mask] = predict_classifier(expert, data.loc[mask])
            route[mask] = group
    return predicted, route


def fit_baselines(parts, window, minutes, threads, trees):
    train, cal, _ = rolling_parts(parts, window, 365)
    target = f"target_{minutes}"
    model = fit_classifier(train, cal, target, ADAPTIVE_COLUMNS, "logistic", threads, trees)
    prior = np.array([train[target].eq(i).mean() for i in range(3)])
    return {"prior": prior, "logistic": model}


def predict_baselines(models, data):
    prior = models["prior"]
    results = {"prior": np.tile(prior, (len(data), 1)),
               "logistic": predict_classifier(models["logistic"], data)}
    # Predeclared directional heuristic, not a fitted outcome-conditioned rule.
    # Ties use the training-only rate; zero momentum falls back to the prior.
    direction = np.sign(data.m5_roc_10.to_numpy())
    for name, multiplier in (("momentum", 1), ("mean_reversion", -1)):
        p = results["prior"].copy()
        remaining = 1-prior[1]
        for sign in (-1, 1):
            p[direction*multiplier == sign] = (
                [.60*remaining, prior[1], .40*remaining] if sign == -1
                else [.40*remaining, prior[1], .60*remaining])
        results[name] = p
    return results


def evaluation_ledger(data, model, baselines, fold, baseline_predictions=None):
    m = model["minutes"]
    target, expiry = f"target_{m}", f"end_{m}"
    ledger = data[["decision_at", "regime", "regime_group", target, expiry]].rename(
        columns={target: "target", expiry: "expiry_at"}).reset_index(drop=True)
    ledger["target"] = ledger.target.astype(int)
    p, route = predict_recipe(model, data)
    ledger[list(PROB_COLS)] = p
    ledger["route"] = route
    ledger["fold"] = fold
    benchmarks = baseline_predictions if baseline_predictions is not None else predict_baselines(baselines, data)
    for name, values in benchmarks.items():
        ledger[[f"{name}_{c}" for c in ("down", "tie", "up")]] = values
    return ledger


def calibration_report(y, probabilities):
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == y
    buckets = np.minimum((confidence*10).astype(int), 9)
    bins = []
    for i in range(10):
        mask = buckets == i
        if mask.any():
            bins.append({"lower": i/10, "rows": int(mask.sum()),
                         "confidence": float(confidence[mask].mean()), "accuracy": float(correct[mask].mean())})
    return {"ece": sum(b["rows"]*abs(b["confidence"]-b["accuracy"]) for b in bins)/len(y), "bins": bins}


def summarize(ledger):
    ledger = ledger.sort_values("decision_at").reset_index(drop=True)
    y = ledger.target.to_numpy(dtype=int)
    prob = ledger[list(PROB_COLS)].to_numpy()
    fitted = metrics(y, prob)
    trades = paper_ledger(ledger, **POLICY)
    paper = trade_stats(trades, len(ledger))
    comparators = {}
    for name in BASELINES:
        values = ledger[[f"{name}_{c}" for c in ("down", "tie", "up")]].to_numpy()
        comparator = ledger.copy()
        comparator[list(PROB_COLS)] = values
        comparators[name] = {"prediction": metrics(y, values),
                             "paper": trade_stats(paper_ledger(comparator, **POLICY), len(ledger))}
    best_loss = min(b["prediction"]["log_loss"] for b in comparators.values())
    best_brier = min(b["prediction"]["brier_multiclass"] for b in comparators.values())
    best_net = max(0., *(b["paper"]["net_per_opportunity"] for b in comparators.values()))
    return {"prediction": fitted, "benchmarks": comparators, "paper": paper,
            "skill_vs_best_log_loss": 1-fitted["log_loss"]/best_loss if best_loss else None,
            "brier_improvement": best_brier-fitted["brier_multiclass"],
            "net_vs_best_benchmark": paper["net_per_opportunity"]-best_net,
            "calibration": calibration_report(y, prob),
            "uncertainty": daily_bootstrap(ledger, trades),
            "by_regime": {str(name): trade_stats(trades[trades.regime == name], len(rows))
                          for name, rows in ledger.groupby("regime")},
            "routes": {str(name): int(count) for name, count in ledger.route.value_counts().items()}}, trades


def acceptance(report, minimum_trades):
    interval = report["uncertainty"]["interval_95"]
    return {"minimum_trades": report["paper"]["trades"] >= minimum_trades,
            "net_positive": report["paper"]["net_per_opportunity"] > 0,
            "beats_benchmark_net": report["net_vs_best_benchmark"] > 0,
            "beats_best_log_loss": (report["skill_vs_best_log_loss"] or 0) > 0,
            "beats_best_brier": report["brier_improvement"] > 0,
            "calibration_ece": report["calibration"]["ece"] <= MAX_CALIBRATION_ECE,
            "positive_lower_ci": interval is not None and interval[0] > 0}


def select_candidate(candidates, minimum_trades):
    for candidate in candidates:
        check = acceptance(candidate["development"], minimum_trades)
        # Fold stability is stricter than the previous aggregate-only gate.
        check["every_fold_positive_and_supported"] = all(
            f["paper"]["trades"] >= minimum_trades and f["paper"]["net_per_opportunity"] > 0
            for f in candidate["folds"])
        candidate["checks"] = check
        candidate["qualified"] = all(check.values())
    qualified = [c for c in candidates if c["qualified"]]
    return max(qualified, key=lambda c: (c["development"]["uncertainty"]["interval_95"][0],
                                        c["development"]["net_vs_best_benchmark"], -c["minutes"])) if qualified else None


def model_diagnostics(model, data):
    return {"train_rows": model["training_rows"], "calibration_rows": model["calibration_rows"],
            "last_train_label": model["last_train_label"], "last_calibration_label": model["last_calibration_label"],
            "expert_support": model["support"],
            "model_feature_drift": feature_drift(model["drift_reference"], data),
            "raw_feature_drift": feature_drift(model["raw_drift_reference"], data)}


def develop(candles, symbol, cutoff, *, folds=3, threads=2, trees=100, minimum_trades=100,
            recipes=None):
    """Explore all known development periods. Never access a prospective test."""
    cutoff = grid(cutoff)
    if symbol not in SYMBOLS or not 1 <= threads <= 8 or not 1 <= trees <= 500 or minimum_trades < 100:
        raise ValueError("Invalid adaptive research settings")
    recipes = tuple(RECIPES if recipes is None else recipes)
    if not recipes or len(set(recipes)) != len(recipes) or not set(recipes) <= set(RECIPES):
        raise ValueError("Invalid recipes")
    candles = candles_as_of(candles[candles.timestamp < cutoff], cutoff)
    features = adaptive_features(candles)
    data = common_opportunities(candles, features)
    data = data[(data.decision_at < cutoff) & (data.end_60 < cutoff)]
    if data.empty:
        raise InsufficientData("No complete common development opportunities")
    windows, calibration = development_windows(data.decision_at.min(), cutoff, folds)
    parts = {w.name: purged_window(data, w) for w in windows}
    if any(len(chunk) < n for part in parts.values() for chunk, n in zip(part, MIN_ROWS)):
        raise InsufficientData("Insufficient purged development rows")
    candidates, incomplete, selected_ledgers = [], [], {}
    for minutes in HORIZONS:
        # All candidate variants use the same baseline probabilities and opportunities.
        try:
            baseline_predictions = {}
            for w in windows:
                p = parts[w.name]
                baseline = fit_baselines(p, w, minutes, threads, trees)
                baseline_predictions[w.name] = predict_baselines(baseline, p[2])
        except InsufficientData as exc:
            incomplete.append({"minutes": minutes, "reason": str(exc)})
            continue
        for recipe in recipes:
            ledgers, reports = [], []
            try:
                for w in windows:
                    LOG.info("%s %s %dm: %s", symbol, recipe, minutes, w.name)
                    p = parts[w.name]
                    model = fit_recipe(p, w, recipe, minutes, threads, trees)
                    ledger = evaluation_ledger(p[2], model, None, w.name, baseline_predictions[w.name])
                    individual, _ = summarize(ledger)
                    reports.append({"fold": w.name, **individual, "diagnostics": model_diagnostics(model, p[2])})
                    ledgers.append(ledger)
            except InsufficientData as exc:
                incomplete.append({"recipe": recipe, "minutes": minutes, "reason": str(exc)})
                continue
            pooled = pd.concat(ledgers, ignore_index=True)
            result, _ = summarize(pooled)
            candidates.append({"recipe": recipe, "minutes": minutes, "folds": reports, "development": result})
            # Retain only the current highest-ranked qualifying ledger, not every candidate's.
            best = select_candidate(candidates, minimum_trades)
            if best is candidates[-1]:
                selected_ledgers = {(recipe, minutes): pooled}
    selected = select_candidate(candidates, minimum_trades)
    report = {"research_only": True, "input": "postgresql", "source": "twelvedata", "symbol": symbol,
              "adaptive_version": VERSION, "development_end_exclusive": cutoff.isoformat(),
              "history_start": candles.timestamp.min().isoformat(), "history_rows": len(candles),
              "common_opportunities": len(data), "policy": POLICY, "minimum_trades": minimum_trades,
              "windows": [w.as_dict() for w in windows], "candidates": candidates,
              "settings": {"threads": threads, "trees": trees, "folds": folds,
                           "recipes": {r: list(RECIPES[r]) for r in recipes},
                           "adaptive_features": list(ADAPTIVE_COLUMNS)},
              "incomplete_candidates": incomplete, "research_screen_passed": False,
              "selection": None, "note": "All development periods are previously examinable; no independent holdout claimed."}
    outputs = {}
    if selected is not None:
        recipe, minutes = selected["recipe"], selected["minutes"]
        report["selection"] = {"recipe": recipe, "minutes": minutes, "status": "development_screen_passed"}
        # Fit exactly once on pre-cutoff data; calibration also ends before cutoff.
        final_window = Window("freeze", cutoff-calibration, cutoff, cutoff+BASE_STEP)
        final_parts = purged_window(data, final_window)
        try:
            model = fit_recipe(final_parts, final_window, recipe, minutes, threads, trees)
            baseline = fit_baselines(final_parts, final_window, minutes, threads, trees)
        except InsufficientData as exc:
            report["selection"]["status"] = "freeze_unavailable"
            report["freeze_reason"] = str(exc)
        else:
            outputs = {"model": model, "baselines": baseline,
                       "ledger": selected_ledgers[(recipe, minutes)]}
    return report, outputs


def runtime_versions():
    return {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "lightgbm")} | {
        "xgboost": __import__("xgboost").__version__}


def implementation_digest():
    # Normalized text makes the lock portable across Windows/Linux line endings.
    modules = ("adaptive.py", "ftt_features.py", "ftt_backtest.py", "ftt_model.py",
               "features.py", "research.py", "twelve_data.py", "ftt.py")
    root = Path(__file__).resolve().parent
    return hashlib.sha256("".join(
        name+"\n"+(root/name).read_text(encoding="utf-8")+"\n" for name in modules).encode()).hexdigest()


def lock_times(now, cutoff, days):
    now, cutoff = utc(now), grid(cutoff)
    if cutoff > now or not 30 <= days <= 180:
        raise ValueError("Development must end in the past; forward period must be 30–180 days")
    start = now.floor("5min")+BASE_STEP
    return start, start+pd.Timedelta(days=days)


def fingerprint(candles):
    # Deterministic bytes for ordered UTC timestamps and OHLC doubles.
    stamp = candles.timestamp.astype("datetime64[ns, UTC]").astype("int64").to_numpy(dtype="<i8")
    values = candles[["open", "high", "low", "close"]].to_numpy(dtype="<f8")
    return hashlib.sha256(stamp.tobytes()+values.tobytes()).hexdigest()


def freeze(directory, report, outputs, candles, days, clock=now_utc):
    directory.mkdir(parents=True, exist_ok=False)
    if outputs:
        cutoff = grid(report["development_end_exclusive"])
        lock_times(clock(), cutoff, days)
        # This artifact intentionally does not satisfy Phase 8's registration schema.
        bundle = {"kind": "adaptive_forward_research", "adaptive_version": VERSION,
                  "symbol": report["symbol"], "source": "twelvedata", "model": outputs["model"],
                  "baselines": outputs["baselines"]}
        artifact = directory/"frozen-research.joblib"
        atomic_write(artifact, lambda p: joblib.dump(bundle, p))
        # Set the actual lock time after model serialization, before publishing the manifest.
        locked_at = utc(clock())
        start, end = lock_times(locked_at, cutoff, days)
        lock = {"adaptive_version": VERSION, "source": "twelvedata", "symbol": report["symbol"],
                "locked_at": locked_at.isoformat(), "forward_start": start.isoformat(),
                "forward_end_exclusive": end.isoformat(), "development_end_exclusive": cutoff.isoformat(),
                "history_start": report["history_start"], "history_sha256": fingerprint(candles),
                "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                "selection": report["selection"], "policy": POLICY, "minimum_trades": report["minimum_trades"],
                "versions": runtime_versions(), "implementation_sha256": implementation_digest(),
                "maximum_calibration_ece": MAX_CALIBRATION_ECE,
                "minimum_forward_coverage": MIN_FORWARD_COVERAGE}
        write_json(directory/"forward-lock.json", lock)
        report["forward_test"] = {"status": "locked", **lock}
        atomic_write(directory/"development_predictions.csv", lambda p: outputs["ledger"].to_csv(p, index=False))
    else:
        report["forward_test"] = {"status": "not_locked", "reason": "No qualifying frozen development candidate"}
    rows = [{"recipe": c["recipe"], "minutes": c["minutes"], "qualified": c["qualified"],
             "failed_checks": ",".join(k for k, v in c["checks"].items() if not v),
             "accuracy": c["development"]["prediction"]["accuracy"],
             "log_loss_skill": c["development"]["skill_vs_best_log_loss"],
             "brier_improvement": c["development"]["brier_improvement"],
             "net_vs_best_benchmark": c["development"]["net_vs_best_benchmark"],
             **c["development"]["paper"]} for c in report["candidates"]]
    atomic_write(directory/"candidate_comparison.csv", lambda p: pd.DataFrame(rows).to_csv(p, index=False))
    write_json(directory/"report.json", report)


def forward_coverage(candles, start, end):
    expected = pd.date_range(start, end, freq="5min", inclusive="left")
    expected = expected[[market_open(t) for t in expected]]
    observed = len(expected.intersection(pd.DatetimeIndex(candles.timestamp)))
    return {"expected": len(expected), "observed": observed,
            "coverage_fraction": observed/len(expected) if len(expected) else 0.}


def check_lock(lock, now):
    if (lock.get("adaptive_version") != VERSION or lock.get("source") != "twelvedata"
            or lock.get("symbol") not in SYMBOLS or lock.get("policy") != POLICY
            or lock.get("minimum_forward_coverage") != MIN_FORWARD_COVERAGE
            or lock.get("maximum_calibration_ece") != MAX_CALIBRATION_ECE
            or lock.get("minimum_trades", 0) < 100 or lock.get("versions") != runtime_versions()
            or lock.get("implementation_sha256") != implementation_digest()):
        raise ValueError("Forward lock settings/version mismatch")
    start, end = grid(lock["forward_start"]), grid(lock["forward_end_exclusive"])
    expected_start, expected_end = lock_times(lock["locked_at"], lock["development_end_exclusive"],
                                              (end-start).days)
    if start != expected_start or end != expected_end:
        raise ValueError("Forward lock boundaries are inconsistent")
    if utc(now) < end:
        raise InsufficientData(f"Forward test is not mature; wait until {end.isoformat()}")
    return start, end


def status(directory, clock=now_utc):
    directory = Path(directory)
    lock_file = directory/"forward-lock.json"
    if not lock_file.exists():
        report = json.loads((directory/"report.json").read_text())
        return report["forward_test"]
    lock = json.loads(lock_file.read_text())
    now = utc(clock())
    return {"status": ("evaluated" if (directory/"forward-report.json").exists()
                       else "mature" if now >= utc(lock["forward_end_exclusive"]) else "awaiting_data"),
            "symbol": lock["symbol"], "selection": lock["selection"],
            "forward_start": lock["forward_start"], "forward_end_exclusive": lock["forward_end_exclusive"],
            "as_of": now.isoformat(), "live_registration_supported": False}


def evaluate(directory, clock=now_utc, reader=read_candles):
    """Score only the frozen candidate after its fixed future interval matures."""
    directory = Path(directory)
    if (directory/"forward-report.json").exists():
        raise ValueError("Forward test already evaluated; review the existing report")
    lock = json.loads((directory/"forward-lock.json").read_text())
    start, end = check_lock(lock, clock())
    frame, _ = reader(lock["symbol"], end)
    candles = candles_as_of(frame, end)
    candles = candles[candles.timestamp >= utc(lock["history_start"])].reset_index(drop=True)
    old = candles[candles.timestamp < utc(lock["development_end_exclusive"])]
    if fingerprint(old) != lock["history_sha256"]:
        raise ValueError("Development history changed after locking; create a new prospective experiment")
    coverage = forward_coverage(candles, start, end)
    if coverage["coverage_fraction"] < MIN_FORWARD_COVERAGE:
        raise InsufficientData(f"Forward coverage {coverage['coverage_fraction']:.2%}; repair missing Twelve Data history first")
    raw = (directory/"frozen-research.joblib").read_bytes()
    if hashlib.sha256(raw).hexdigest() != lock["artifact_sha256"]:
        raise ValueError("Frozen artifact checksum mismatch")
    # Only load an artifact generated locally by this command; pickle is not a safe interchange format.
    bundle = joblib.load(io.BytesIO(raw))
    if (bundle["kind"] != "adaptive_forward_research" or bundle["source"] != "twelvedata"
            or bundle["symbol"] != lock["symbol"] or bundle["adaptive_version"] != VERSION
            or bundle["model"]["recipe"] != lock["selection"]["recipe"]
            or bundle["model"]["minutes"] != lock["selection"]["minutes"]):
        raise ValueError("Frozen artifact does not match lock")
    data = common_opportunities(candles, adaptive_features(candles))
    data = data[(data.decision_at >= start) & (data.decision_at < end) & (data.end_60 < end)]
    if len(data) < MIN_ROWS[2]:
        raise InsufficientData("Insufficient complete forward opportunities")
    ledger = evaluation_ledger(data, bundle["model"], bundle["baselines"], "prospective_forward")
    result, trades = summarize(ledger)
    checks = acceptance(result, lock["minimum_trades"])
    report = {"research_only": True, "source": "twelvedata", "input": "postgresql",
              "symbol": lock["symbol"], "lock": lock, "coverage": coverage,
              "forward": result, "checks": checks, "forward_screen_passed": all(checks.values()),
              "live_registration_supported": False,
              "diagnostics": model_diagnostics(bundle["model"], data)}
    atomic_write(directory/"forward_predictions.csv", lambda p: ledger.to_csv(p, index=False))
    atomic_write(directory/"forward_trades.csv", lambda p: trades.to_csv(p, index=False))
    write_json(directory/"forward-report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("develop", help="Explore known history; freeze only a qualified candidate")
    run.add_argument("--symbol", choices=SYMBOLS, required=True)
    run.add_argument("--development-end", required=True, help="Exclusive UTC cutoff of previously examined data")
    run.add_argument("--folds", type=int, default=3)
    run.add_argument("--threads", type=int, default=2)
    run.add_argument("--trees", type=int, default=100)
    run.add_argument("--minimum-trades", type=int, default=100)
    run.add_argument("--forward-days", type=int, default=60)
    run.add_argument("--output", type=Path, default=Path("artifacts/adaptive"))
    test = sub.add_parser("evaluate", help="Evaluate a trusted local lock after the future interval matures")
    test.add_argument("--run", type=Path, required=True)
    check = sub.add_parser("status", help="Show forward schedule without evaluating outcomes")
    check.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.command == "develop":
            cutoff = grid(args.development_end)
            lock_times(now_utc(), cutoff, args.forward_days)
            frame, _ = read_candles(args.symbol, cutoff)
            candles = candles_as_of(frame, cutoff)
            report, outputs = develop(candles, args.symbol, cutoff, folds=args.folds, threads=args.threads,
                                      trees=args.trees, minimum_trades=args.minimum_trades)
            directory = args.output/(now_utc().strftime("%Y%m%dT%H%M%SZ")+"-"+uuid4().hex[:8])
            freeze(directory, report, outputs, candles, args.forward_days)
            result = {"run_directory": str(directory), "report": str(directory/"report.json"),
                      "candidates": len(report["candidates"]), "selection": report["selection"],
                      "forward_test": report["forward_test"], "live_registration_supported": False}
        elif args.command == "status":
            result = status(args.run)
        else:
            result = evaluate(args.run)
            result = {"report": str(args.run/"forward-report.json"), "checks": result["checks"],
                      "forward_screen_passed": result["forward_screen_passed"], "live_registration_supported": False}
        print(json.dumps(result, indent=2, allow_nan=False))
    except psycopg.Error:
        parser.exit(1, "Adaptive research stopped: database operation failed; check local connection and schema.\n")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Adaptive research stopped: {exc}\n")


if __name__ == "__main__":
    main()
