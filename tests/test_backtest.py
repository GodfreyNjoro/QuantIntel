"""Phase 6 research protocol checks using controlled, non-market prices."""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("joblib")

from quantintel.backtest import forward_drift, save_results
from quantintel.ftt import now_utc
from quantintel.ftt_backtest import (
    ALGORITHMS, HORIZONS, InsufficientData, Window, choose_candidate, common_opportunities,
    daily_bootstrap, distribution_reference, feature_drift, paper_ledger,
    plan_windows, purged_window, run_backtest, trade_stats,
)
from quantintel.ftt_features import FEATURE_COLUMNS, FEATURE_VERSION, build_ftt_features


def controlled_candles(size=7000):
    rng = np.random.default_rng(17)
    changes = rng.choice([-2,-1,0,1,2],size=size,p=[.1,.15,.5,.15,.1])
    close = np.round(1.3+np.cumsum(changes)*.00001,5)
    op = np.r_[close[0],close[:-1]]
    return pd.DataFrame({"timestamp":pd.date_range("2025-01-01",periods=size,freq="5min",tz="UTC"),
                         "open":op,"high":np.maximum(op,close)+.00002,
                         "low":np.minimum(op,close)-.00002,"close":close})


def test_windows_are_chronological_and_holdout_is_fixed():
    start,end = pd.Timestamp("2025-01-01",tz="UTC"),pd.Timestamp("2025-03-01",tz="UTC")
    folds, holdout = plan_windows(start,end,3,"2025-02-15T00:00:00Z")
    assert len(folds)==3
    assert folds[-1].evaluation_end==holdout.evaluation_start
    for left,right in zip(folds[:-1],folds[1:]):
        assert left.evaluation_end==right.evaluation_start
        assert left.calibration_start<right.calibration_start
    assert holdout.evaluation_end==end
    with pytest.raises(ValueError):
        plan_windows(start,end,1)
    with pytest.raises(ValueError):
        plan_windows(start,end,3,"2025-02-15")


def test_purge_uses_longest_expiry_at_every_boundary():
    t = pd.date_range("2025-01-01",periods=80,freq="5min",tz="UTC")
    d = pd.DataFrame({"decision_at":t,"end_60":t+pd.Timedelta(hours=1)})
    w = Window("test",t[25],t[49],t[79])
    train,cal,test = purged_window(d,w)
    assert train.end_60.max()<w.calibration_start
    assert cal.end_60.max()<w.evaluation_start
    assert test.end_60.max()<w.evaluation_end
    # Equality is purged, not accidentally admitted.
    assert not train.end_60.eq(w.calibration_start).any()
    assert not cal.end_60.eq(w.evaluation_start).any()


def test_common_opportunities_remove_any_horizon_gap():
    f = controlled_candles(3500)
    f = f.drop(index=3300)
    features = build_ftt_features(f)
    common = common_opportunities(f,features)
    assert len(common)>0
    missing_bar_close = pd.Timestamp("2025-01-01",tz="UTC")+pd.Timedelta(minutes=3301*5)
    assert not ((common.decision_at<missing_bar_close)&(common.end_60>=missing_bar_close)).any()
    for h in HORIZONS:
        assert ((common[f"end_{h}"]-common.decision_at)==pd.Timedelta(minutes=h)).all()


def example_ledger():
    t = pd.date_range("2025-01-01",periods=7,freq="5min",tz="UTC")
    return pd.DataFrame({"decision_at":t,"expiry_at":t+pd.Timedelta(minutes=10),
        "regime":["mixed"]*7,"target":[2,0,0,1,0,2,2],
        "p_down":[.1]*7,"p_tie":[.1]*7,"p_up":[.8]*7,
        "prior_down":[.4]*7,"prior_tie":[.2]*7,"prior_up":[.4]*7})


def test_paper_simulation_never_overlaps_and_calculates_drawdown_streak():
    ledger = example_ledger()
    trades = paper_ledger(ledger,.8)
    assert list(trades.index)==[0,1,2,3]
    assert list(trades.outcome)==["WIN","LOSS","LOSS","WIN"]
    assert (trades.decision_at.iloc[1:].reset_index(drop=True)>=trades.expiry_at.iloc[:-1].reset_index(drop=True)).all()
    stats = trade_stats(trades,len(ledger))
    assert stats["net_stake_units"]==pytest.approx(-.4)
    assert stats["max_drawdown_stake_units"]==pytest.approx(2)
    assert stats["longest_losing_streak"]==2
    assert stats["longest_winning_streak"]==1


def test_sensitivity_recomputes_policy_and_tie_returns():
    ledger = example_ledger().iloc[:1].copy()
    ledger.loc[:,["p_down","p_tie","p_up"]]=[.45,.05,.50]
    assert paper_ledger(ledger,.8).empty
    assert len(paper_ledger(ledger,1.,edge=.01))==1
    ledger.loc[:,["p_down","p_tie","p_up"]]=[.10,.10,.80]
    ledger["target"]=1
    assert paper_ledger(ledger,.8).net.item()==0
    assert paper_ledger(ledger,.8,tie_return=-1).net.item()==-1


def test_block_bootstrap_is_reproducible_and_counts_no_trade_days():
    ledger=example_ledger().iloc[[0]*12].copy().reset_index(drop=True)
    ledger["decision_at"]=pd.date_range("2025-01-01",periods=12,freq="D",tz="UTC")
    ledger["expiry_at"]=ledger.decision_at+pd.Timedelta(minutes=5)
    trades=paper_ledger(ledger.iloc[:3])
    a=daily_bootstrap(ledger,trades,draws=80)
    b=daily_bootstrap(ledger,trades,draws=80)
    assert a==b and a["days"]==12 and len(a["interval_95"])==2
    assert daily_bootstrap(ledger.iloc[:3],trades)["interval_95"] is None


def test_drift_detects_shift_without_refitting_bins():
    reference=distribution_reference(pd.DataFrame({"x":np.linspace(0,1,100),"constant":np.zeros(100)}),
                                     columns=["x","constant"])
    assert feature_drift(reference,pd.DataFrame({"x":np.linspace(0,1,100),"constant":np.zeros(100)}))["flag_count"]==0
    shifted=feature_drift(reference,pd.DataFrame({"x":np.arange(100)+4,"constant":np.ones(100)}))
    assert set(shifted["flags"])=={"x","constant"}
    json.dumps(reference,allow_nan=False)


def candidate(name,minutes,net,trades,skill,holdout_net=0):
    return {"algorithm":name,"minutes":minutes,"validation":{"paper":{"net_per_opportunity":net,"trades":trades},
             "prediction":{"log_loss_skill":skill}},"holdout":{"net_per_opportunity":holdout_net}}


def test_selection_ignores_holdout_and_insufficient_trades():
    a=candidate("xgboost",30,.02,150,.03,-1)
    b=candidate("lightgbm",15,.99,1,.1,10)
    c=candidate("lightgbm",45,.01,150,.02,20)
    assert choose_candidate([a,b,c])["minutes"]==30
    a["holdout"]["net_per_opportunity"]=100
    assert choose_candidate([a,b,c])["minutes"]==30
    assert choose_candidate([b])["status"]=="benchmark_only"
    assert choose_candidate([]) is None


@pytest.fixture(scope="module")
def market():
    return controlled_candles()


def test_full_walk_forward_both_engines_and_outputs(market,tmp_path,monkeypatch):
    pytest.importorskip("xgboost")
    pytest.importorskip("lightgbm")
    # Instrument actual training calls to prove only the locked model is fitted on final evaluation.
    import quantintel.ftt_backtest as wf
    original=wf.fit_window
    fitted=[]
    def wrapped(parts,algorithm,minutes,window,**kwargs):
        fitted.append((window.name,algorithm,minutes))
        return original(parts,algorithm,minutes,window,**kwargs)
    monkeypatch.setattr(wf,"fit_window",wrapped)
    report,outputs=run_backtest(market,"USD/CAD",now_utc(),algorithms=ALGORITHMS,folds=2,
                                 threads=1,trees=4,minimum_trades=5)
    assert len(report["candidates"])==10
    assert report["holdout"] is not None
    assert len({(v["validation"]["prediction"]["rows"]) for v in report["candidates"]})==1
    assert sum(call[0]=="final_holdout" for call in fitted)==1
    locked=report["selection"]
    assert fitted[-1]==("final_holdout",locked["algorithm"],locked["minutes"])
    assert outputs["validation_predictions"].decision_at.max()<outputs["holdout_predictions"].decision_at.min()
    for fold in report["validation_windows"].values():
        assert fold["last_train_label"]<fold["window"]["calibration_start"]
        assert fold["last_calibration_label"]<fold["window"]["evaluation_start"]
        assert fold["last_validation_label"]<fold["window"]["evaluation_end_exclusive"]
    assert len(report["holdout"]["payout_sensitivity"])>=7
    assert report["holdout"]["prediction"]["model"]["log_loss"]>=0
    assert "prior_paper" in report["holdout"]
    assert pd.Timestamp(report["holdout"]["evaluated_through"])==market.timestamp.iloc[-1]+pd.Timedelta(minutes=5)
    assert ("bundle" in outputs)==report["research_screen_passed"]
    json.dumps(report,allow_nan=False)
    destination=tmp_path/"pair"
    save_results(destination,report,outputs)
    assert (destination/"report.json").is_file()
    assert (destination/"candidate_comparison.csv").is_file()
    assert (destination/"holdout_predictions.csv").is_file()
    assert (destination/"drift_reference.json").is_file()


def test_drift_rejects_evaluation_period(market):
    features=build_ftt_features(market)
    ref=distribution_reference(features.loc[features.ready].iloc[:200])
    reference={"symbol":"USD/CAD","source":"twelvedata","feature_version":FEATURE_VERSION,
               "reference":ref,"evaluated_through":features.decision_at.iloc[-250].isoformat()}
    with pytest.raises(ValueError,match="strictly after"):
        forward_drift(reference,market,"USD/CAD",now_utc(),reference["evaluated_through"])
    since=features.decision_at.iloc[-249]
    result=forward_drift(reference,market,"USD/CAD",now_utc(),since)
    assert result["rows"]==249
    assert set(result["drift"]["feature_psi"])==set(FEATURE_COLUMNS)


def test_empty_pair_is_reported_as_insufficient_data():
    with pytest.raises(InsufficientData, match="No candle history"):
        run_backtest(pd.DataFrame(), "USD/CAD", now_utc())
