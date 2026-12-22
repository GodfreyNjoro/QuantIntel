"""Controlled-data checks; these results are not real market performance."""
import json

import numpy as np
import pandas as pd
import pytest

joblib = pytest.importorskip("joblib")
pytest.importorskip("sklearn")

from quantintel.ftt import score, train_models
from quantintel.ftt_features import (
    CLASSES, FEATURE_COLUMNS, FEATURE_VERSION, HORIZONS, build_ftt_features,
    completed_candles, exact_expiry_labels,
)
from quantintel.ftt_model import (
    calibrate, paper_choice, paper_evaluate, partitions, temperature_scale,
)


def candles(size=7000):
    rng = np.random.default_rng(17)
    moves = rng.choice([-2, -1, 0, 1, 2], size=size, p=[.1,.15,.5,.15,.1])
    close = np.round(1.3 + np.cumsum(moves)*.00001, 5)
    opens = np.r_[close[0], close[:-1]]
    return pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=size, freq="5min", tz="UTC"),
        "open": opens, "high": np.maximum(opens, close)+.00002,
        "low": np.minimum(opens, close)-.00002, "close": close,
    })


def test_exact_expiry_and_tie():
    frame = candles(20)
    frame.loc[:2, ["open", "close"]] = 1.3
    frame.loc[:2, "high"] = 1.4
    frame.loc[:2, "low"] = 1.2
    label = exact_expiry_labels(frame, 5)
    assert label.target.iloc[0] == 1 and label.target.iloc[1] == 1
    assert label.label_end.iloc[0] - label.decision_at.iloc[0] == pd.Timedelta(minutes=5)
    assert pd.isna(label.target.iloc[-1])
    for horizon in HORIZONS:
        labels = exact_expiry_labels(frame, horizon)
        n = horizon//5
        expected = int(np.sign(frame.close.iloc[n]-frame.close.iloc[0])+1)
        assert labels.target.iloc[0] == expected
        assert pd.isna(labels.target.iloc[-n:]).all()


def test_label_gap_does_not_shift_expiry():
    f = candles(25).drop(index=2)
    target = exact_expiry_labels(f, 15)
    assert pd.isna(target.target.iloc[0])
    assert pd.isna(target.label_end.iloc[0])


def test_completed_bars_and_future_guard():
    f = candles(4)
    as_of = f.timestamp.iloc[-1]+pd.Timedelta(minutes=2)
    assert len(completed_candles(f, as_of)) == 3
    with pytest.raises(ValueError, match="Future"):
        completed_candles(f, f.timestamp.iloc[0])
    naive = f.assign(timestamp=f.timestamp.dt.tz_localize(None))
    with pytest.raises(ValueError, match="explicit UTC offsets"):
        completed_candles(naive, as_of)


def test_feature_prefix_invariance_and_higher_completion():
    f = candles(3400)
    cut = 3205
    prefix = build_ftt_features(f.iloc[:cut])
    full = build_ftt_features(f)
    pd.testing.assert_frame_equal(prefix, full.iloc[:cut].reset_index(drop=True))
    # Data ending before the 4-hour boundary cannot update that interval.
    ready = full.loc[full.ready]
    assert len(ready) > 0
    assert all(c not in FEATURE_COLUMNS for c in ("target", "label_end", "expiry_price", "entry_price", "decision_at"))
    a, b = full.iloc[cut], full.iloc[cut+1]
    assert a.m240_rsi == b.m240_rsi


def test_base_gap_disables_readiness():
    f = candles(3400)
    result = build_ftt_features(f.drop(index=3200))
    assert not result.loc[result.timestamp.eq(f.timestamp.iloc[3201]), "ready"].item()


def test_purged_boundaries():
    t = pd.date_range("2025-01-01", periods=20, freq="5min", tz="UTC")
    data = pd.DataFrame({"decision_at": t, "label_end": t+pd.Timedelta(minutes=15)})
    train, cal, test = partitions(data, (t[7], t[14]))
    assert train.label_end.max() < cal.decision_at.min()
    assert cal.label_end.max() < test.decision_at.min()
    assert len(train)+len(cal)+len(test) < len(data)


def test_temperature_and_calibration():
    p = np.array([[.9,.05,.05],[.1,.8,.1],[.05,.05,.9]])
    scaled = temperature_scale(p, 1)
    np.testing.assert_allclose(scaled, p)
    assert np.allclose(temperature_scale(p, 2).sum(axis=1), 1)
    assert calibrate(p, [1,0,2]) > 1
    with pytest.raises(ValueError):
        temperature_scale([[.5,.3,.3]], 1)


def test_paper_expected_value_and_ties():
    # 60% up, 30% down, 10% refund => .18 per hypothetical unit stake.
    choice = paper_choice([.3,.1,.6], .8)
    assert choice["ev_up"] == pytest.approx(.18)
    assert choice["decision"] == "UP"
    assert paper_choice([.5,0,.5], .8)["decision"] == "WAIT"
    assert paper_choice([.3,.1,.6], .8, tie_return=-1)["ev_up"] == pytest.approx(.08)
    assert paper_choice([.3,.1,.6], .8, edge=.2)["decision"] == "WAIT"


def test_paper_simulation_non_overlap():
    dates = pd.date_range("2025-01-01", periods=5, freq="5min", tz="UTC")
    test = pd.DataFrame({"decision_at": dates, "label_end": dates+pd.Timedelta(minutes=10),
                         "target": [2,0,1,0,0]})
    result = paper_evaluate(test, np.tile([.1,.1,.8], (5,1)), .8, .03, 0.)
    assert (result["wins"], result["ties"], result["losses"]) == (1,1,1)
    assert result["net_stake_units"] == pytest.approx(-.2)
    assert result["max_drawdown_stake_units"] == pytest.approx(1.)


@pytest.fixture(scope="module")
def market():
    return candles()


@pytest.mark.parametrize("algorithm", ["xgboost", "lightgbm"])
def test_train_all_horizons_and_score(algorithm, market, tmp_path):
    pytest.importorskip("xgboost" if algorithm == "xgboost" else "lightgbm")
    train = market.iloc[:6500]
    as_of = train.timestamp.iloc[-1]+pd.Timedelta(minutes=5)
    bundle, report = train_models(train, "USD/CAD", algorithm, as_of, threads=1, trees=5)
    assert set(bundle["models"]) == set(HORIZONS)
    assert not report["unavailable_horizons"]
    for h in report["horizons"].values():
        assert h["splits"]["train"]["last_label"] < h["splits"]["calibration"]["first_decision"]
        assert h["splits"]["calibration"]["last_label"] < h["splits"]["test"]["first_decision"]
        assert h["test_calibrated"]["log_loss"] >= 0
    json.dumps(report, allow_nan=False)
    path = tmp_path/"own_model.joblib"
    joblib.dump(bundle, path)
    bundle = joblib.load(path)
    new_time = market.timestamp.iloc[-1]+pd.Timedelta(minutes=5, seconds=15)
    result = score(bundle, market, new_time, require_live=False)
    assert len(result["horizons"]) == 5
    assert all(set(h["probabilities"]) == set(CLASSES) for h in result["horizons"])
    assert all(sum(h["probabilities"].values()) == pytest.approx(1) for h in result["horizons"])
    assert score(bundle, market, new_time+pd.Timedelta(minutes=10), require_live=False)["status"] == "WAIT"
    # The model must refuse to forecast from its own evaluation period.
    overlap = score(bundle, train, as_of, require_live=False)
    assert overlap["status"] == "WAIT"


def test_missing_or_bad_quality_never_predicts(market):
    bundle = {"symbol": "USD/CAD", "source": "twelvedata", "research_only": True,
              "feature_version": FEATURE_VERSION, "feature_columns": FEATURE_COLUMNS,
              "models": {}, "policy": {"payout": .8, "edge": .03, "tie_return": 0.}}
    f = market.iloc[:3200]
    now = f.timestamp.iloc[-1]+pd.Timedelta(minutes=5, seconds=15)
    assert score(bundle, f, now, require_live=True)["status"] == "WAIT"
    assert score(bundle, f, now, quality=(now, {"ready_for_research": False}), require_live=True)["status"] == "WAIT"
