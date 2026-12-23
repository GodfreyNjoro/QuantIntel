"""Causal adaptive feature and prospective research protocol tests."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("joblib")

from quantintel import adaptive as a
from quantintel.ftt_backtest import InsufficientData, Window, common_opportunities, purged_window
from quantintel.live import verify_bundle
from quantintel.twelve_data import market_open


def prices(days=55):
    dates = pd.date_range("2025-01-01", periods=days*288, freq="5min", tz="UTC")
    dates = dates[[market_open(t) for t in dates]]
    rng = np.random.default_rng(41)
    close = np.round(1.4 + np.cumsum(rng.choice([-2,-1,0,1,2], len(dates)))*.00001, 5)
    op = np.r_[close[0], close[:-1]]
    return pd.DataFrame({"timestamp": dates, "open": op, "close": close,
                         "high": np.maximum(op, close)+.00002, "low": np.minimum(op, close)-.00002})


@pytest.fixture(scope="module")
def candles():
    return prices()


@pytest.fixture(scope="module")
def opportunities(candles):
    return common_opportunities(candles, a.adaptive_features(candles))


def test_features_prefix_invariant_and_excludes_current_from_reference(candles):
    prefix = candles.iloc[:8000].copy()
    full = a.adaptive_features(candles)
    earlier = a.adaptive_features(prefix)
    assert earlier.ready.any()
    pd.testing.assert_frame_equal(earlier[list(a.ADAPTIVE_COLUMNS)+["ready"]],
                                  full.iloc[:len(prefix)][list(a.ADAPTIVE_COLUMNS)+["ready"]])
    col = "m5_atr_relative"
    ref = full[col].shift(1).rolling(288, min_periods=144).median()
    np.testing.assert_allclose(full[col+"_relative_to_history"], full[col]/ref, equal_nan=True)


def test_gap_blocks_range_feature_readiness(candles):
    reduced = candles.drop(index=8000).reset_index(drop=True)
    f = a.adaptive_features(reduced)
    assert not f.loc[8000:8023, "ready"].any()


def test_development_purge_and_rolling_span(opportunities):
    data = opportunities
    end = data.decision_at.max()+pd.Timedelta(hours=2)
    windows, _ = a.development_windows(data.decision_at.min(), end, 3)
    assert windows[-1].evaluation_end == end
    for w in windows:
        parts = purged_window(data, w)
        tr, cal, test = a.rolling_parts(parts, w, 5)
        assert (tr.decision_at >= w.calibration_start-pd.Timedelta(days=5)).all()
        assert (tr.end_60 < w.calibration_start).all()
        assert (cal.end_60 < w.evaluation_start).all()
        assert (test.end_60 < w.evaluation_end).all()
    assert all(left.evaluation_end == right.evaluation_start for left, right in zip(windows, windows[1:]))


def test_calibration_bins_count_all_probabilities():
    p = np.array([[.1,.2,.7], [.4,.3,.3], [0.,0.,1.], [.6,.2,.2]])
    result = a.calibration_report(np.array([2,0,2,1]), p)
    assert sum(b["rows"] for b in result["bins"]) == len(p)
    assert result["ece"] == pytest.approx((.3+.6+0+.6)/4)


def test_model_routing_support_and_probabilities(opportunities):
    d = opportunities
    w = Window("test", d.decision_at.iloc[4000], d.decision_at.iloc[5500], d.decision_at.iloc[6500])
    parts = purged_window(d, w)
    tr, cal, test = [x.copy() for x in parts]
    # Route one supported regime; unseen groups must use the pooled model.
    tr["regime_group"] = cal["regime_group"] = "trending"
    test["regime_group"] = "mixed"
    test.iloc[:100, test.columns.get_loc("regime_group")] = "trending"
    model = a.fit_recipe((tr, cal, test), w, "regime365_xgb", 30, threads=1, trees=3)
    base = a.fit_baselines((tr, cal, test), w, 30, threads=1, trees=3)
    ledger = a.evaluation_ledger(test, model, base, "test")
    assert set(model["experts"]) == {"trending"}
    assert set(ledger.route) == {"trending", "pooled"}
    assert np.allclose(ledger[list(a.PROB_COLS)].sum(axis=1), 1)
    report, trades = a.summarize(ledger)
    assert set(report["benchmarks"]) == set(a.BASELINES)
    assert (trades.decision_at.iloc[1:].reset_index(drop=True) >= trades.expiry_at.iloc[:-1].reset_index(drop=True)).all()
    json.dumps(report, allow_nan=False)


def performance(net=.01, ci=.003, trades=150):
    return {"paper": {"trades": trades, "net_per_opportunity": net},
            "uncertainty": {"interval_95": [ci,.02]}, "net_vs_best_benchmark": .005,
            "skill_vs_best_log_loss": .01, "brier_improvement": .001, "calibration": {"ece": .01}}


def candidate(name, report, folds):
    return {"recipe": name, "minutes": 30, "development": report, "folds": folds}


def test_selection_requires_uncertainty_and_every_fold():
    ok = performance()
    unstable = candidate("unstable", performance(.05), [ok, performance(-.01), ok])
    uncertain = candidate("uncertain", performance(.02, -.005), [ok]*3)
    insufficient = candidate("insufficient", performance(.02), [ok, performance(trades=99), ok])
    good = candidate("good", ok, [ok]*3)
    assert a.select_candidate([unstable, uncertain, insufficient], 100) is None
    assert a.select_candidate([unstable, uncertain, insufficient, good], 100) is good
    assert good["qualified"]
    assert not unstable["checks"]["every_fold_positive_and_supported"]
    assert not uncertain["checks"]["positive_lower_ci"]


def test_fresh_forward_window_and_no_early_evaluation(monkeypatch):
    now = pd.Timestamp("2026-12-23T10:17:00Z")
    cutoff = "2026-12-22T16:45:00Z"
    start, end = a.lock_times(now, cutoff, 60)
    assert start == pd.Timestamp("2026-12-23T10:20:00Z")
    monkeypatch.setattr(a, "runtime_versions", lambda: {"test": "1"})
    lock = {"adaptive_version": a.VERSION, "symbol": "USD/CAD", "source": "twelvedata", "policy": a.POLICY,
            "minimum_trades": 100, "minimum_forward_coverage": a.MIN_FORWARD_COVERAGE,
            "maximum_calibration_ece": a.MAX_CALIBRATION_ECE, "versions": {"test": "1"}, "implementation_sha256": a.implementation_digest(),
            "locked_at": now.isoformat(), "development_end_exclusive": cutoff,
            "forward_start": start.isoformat(), "forward_end_exclusive": end.isoformat()}
    with pytest.raises(InsufficientData, match="not mature"):
        a.check_lock(lock, end-pd.Timedelta(seconds=1))
    assert a.check_lock(lock, end) == (start, end)
    lock["forward_start"] = cutoff
    with pytest.raises(ValueError):
        a.check_lock(lock, end)


def test_forward_coverage_excludes_weekend_and_counts_missing():
    start = pd.Timestamp("2025-01-06T00:00:00Z")
    end = start+pd.Timedelta(hours=1)
    stamps = pd.date_range(start, end, freq="5min", inclusive="left")
    q = a.forward_coverage(pd.DataFrame({"timestamp": stamps[:-1]}), start, end)
    assert q == {"expected": 12, "observed": 11, "coverage_fraction": 11/12}


def test_fingerprint_changes_on_revision(candles):
    revised = candles.copy()
    revised.loc[0, "close"] += .00001
    assert a.fingerprint(candles) != a.fingerprint(revised)
    assert a.fingerprint(candles.copy()) == a.fingerprint(candles)


def test_no_qualified_model_creates_report_not_lock(tmp_path, candles):
    directory = tmp_path/"unqualified"
    report = {"candidates": [], "symbol": "USD/CAD", "source": "twelvedata"}
    a.freeze(directory, report, {}, candles, 60)
    assert (directory/"report.json").exists()
    assert not (directory/"forward-lock.json").exists()
    assert not (directory/"frozen-research.joblib").exists()
    assert report["forward_test"]["status"] == "not_locked"


def test_adaptive_model_not_live_eligible():
    with pytest.raises(ValueError):
        verify_bundle({"kind": "adaptive_forward_research", "symbol": "USD/CAD", "source": "twelvedata"}, "USD/CAD")


def test_frozen_forward_artifact_rejects_corruption_before_loading(tmp_path, monkeypatch, candles):
    end = candles.timestamp.max()+a.BASE_STEP
    start = end-pd.Timedelta(days=2)
    cutoff = start-pd.Timedelta(days=2)
    old = candles[candles.timestamp < cutoff]
    lock = {"symbol": "USD/CAD", "development_end_exclusive": cutoff.isoformat(),
            "history_start": candles.timestamp.min().isoformat(), "history_sha256": a.fingerprint(old),
            "artifact_sha256": hashlib.sha256(b"original").hexdigest()}
    (tmp_path/"forward-lock.json").write_text(json.dumps(lock))
    (tmp_path/"frozen-research.joblib").write_bytes(b"corrupted")
    monkeypatch.setattr(a, "check_lock", lambda lock, now: (start, end))
    with pytest.raises(ValueError, match="checksum"):
        a.evaluate(tmp_path, reader=lambda *_: (candles, None))


def test_develop_only_uses_pre_cutoff_opportunities(candles, monkeypatch):
    # Small real-classifier smoke run, with only one horizon/configuration.
    monkeypatch.setattr(a, "HORIZONS", (30,))
    end = candles.timestamp.iloc[-300]+a.BASE_STEP
    report, outputs = a.develop(candles, "USD/CAD", end, threads=1, trees=3, recipes=("expanding_xgb",))
    assert len(report["candidates"]) == 1
    assert len(report["candidates"][0]["folds"]) == 3
    assert report["development_end_exclusive"] == end.isoformat()
    for fold, window in zip(report["candidates"][0]["folds"], report["windows"]):
        assert pd.Timestamp(fold["diagnostics"]["last_train_label"]) < pd.Timestamp(window["calibration_start"])
        assert pd.Timestamp(fold["diagnostics"]["last_calibration_label"]) < pd.Timestamp(window["evaluation_start"])
    # Report honestly describes development only.
    assert not report["research_screen_passed"]
    assert bool(outputs) == bool(report["selection"] and report["selection"]["status"] == "development_screen_passed")


def test_frozen_prospective_evaluation_smoke(tmp_path):
    frame = prices(days=80)
    cutoff = pd.Timestamp("2025-02-17T00:00:00Z")
    train_candles = a.candles_as_of(frame[frame.timestamp < cutoff], cutoff)
    d = common_opportunities(train_candles, a.adaptive_features(train_candles))
    w = Window("freeze", cutoff-pd.Timedelta(days=10), cutoff, cutoff+a.BASE_STEP)
    parts = purged_window(d, w)
    model = a.fit_recipe(parts, w, "regime365_lgbm", 30, threads=1, trees=3)
    baselines = a.fit_baselines(parts, w, 30, threads=1, trees=3)
    # Test fixture intentionally locks a known candidate to exercise the full
    # prospective evaluation path, irrespective of random control P&L.
    selected = {"recipe": "regime365_lgbm", "minutes": 30, "status": "development_screen_passed"}
    r = {"symbol": "USD/CAD", "development_end_exclusive": cutoff.isoformat(),
         "history_start": train_candles.timestamp.min().isoformat(), "minimum_trades": 100,
         "selection": selected, "candidates": []}
    directory = tmp_path/"forward"
    a.freeze(directory, r, {"model": model, "baselines": baselines, "ledger": pd.DataFrame()},
             train_candles, 30, clock=lambda: cutoff)
    assert a.status(directory, clock=lambda: cutoff)["status"] == "awaiting_data"
    end = pd.Timestamp(r["forward_test"]["forward_end_exclusive"])
    future = frame[frame.timestamp < end]
    result = a.evaluate(directory, clock=lambda: end, reader=lambda *_: (future, None))
    assert result["coverage"]["coverage_fraction"] == 1
    assert not result["live_registration_supported"]
    assert (directory/"forward-report.json").exists()
    ledger = pd.read_csv(directory/"forward_predictions.csv")
    assert pd.to_datetime(ledger.decision_at, utc=True).min() >= pd.Timestamp(r["forward_test"]["forward_start"])
    assert a.status(directory, clock=lambda: end)["status"] == "evaluated"
    with pytest.raises(ValueError, match="already evaluated"):
        a.evaluate(directory, clock=lambda: end, reader=lambda *_: (future, None))
