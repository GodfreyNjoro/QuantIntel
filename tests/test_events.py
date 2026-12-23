"""Controlled tests for feed diagnostics and event-only prospective research."""
import json
import hashlib

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("joblib")

from quantintel import events as e
from quantintel.adaptive import fingerprint
from quantintel.feed_audit import audit_feed
from quantintel.ftt_backtest import InsufficientData
from quantintel.live import verify_bundle
from quantintel.twelve_data import market_open


def bars(start="2025-01-06", count=30):
    t=pd.date_range(start,periods=count,freq="5min",tz="UTC")
    c=np.full(count,1.4)
    return pd.DataFrame({"timestamp":t,"open":c,"close":c,"high":c+.001,"low":c-.001})


def test_first_close_crossings_frozen_and_wicks_not_events():
    f=bars()
    f.loc[1,"high"]=1.42  # wick crosses, close remains inside
    f.loc[3,["close","high"]]=[1.41,1.411]
    f.loc[4,["close","low"]]=[1.38,1.379]  # reversal after the first break
    labels=e.first_close_labels(f,[0],[1.39],[1.405]).iloc[0]
    assert labels.target_5==1 and labels.wick_only_5
    assert labels.target_15==2
    assert labels.target_60==2
    assert labels.break_at_15==f.timestamp.iloc[3]+e.BASE_STEP
    assert labels.end_60==f.timestamp.iloc[0]+pd.Timedelta(minutes=65)
    # Touching the boundary exactly at close is not a confirmed breakout.
    f=bars()
    f.loc[1,["close","high"]]=[1.405,1.406]
    assert e.first_close_labels(f,[0],[1.39],[1.405]).target_5.item()==1


def test_down_break_and_microsecond_timestamps():
    f=bars()
    f["timestamp"]=f.timestamp.astype("datetime64[us, UTC]")
    f.loc[1,["close","low"]]=[1.38,1.379]
    labels=e.first_close_labels(f,[0],[1.39],[1.405])
    assert labels.complete_path.item()
    assert labels.target_60.item()==0


def test_missing_late_candle_invalidates_all_horizons():
    f=bars()
    f.loc[1,["close","high"]]=[1.41,1.411]
    f=f.drop(index=9).reset_index(drop=True)
    x=e.first_close_labels(f,[0],[1.39],[1.405])
    assert not x.complete_path.item()
    assert x[[f"target_{m}" for m in e.HORIZONS]].isna().all().all()
    assert e.first_close_labels(f,[len(f)-1],[1.39],[1.405]).target_5.isna().all()


def test_sampling_is_causal_and_nonoverlapping():
    f=bars(count=40)
    eligible=np.ones(len(f),dtype=bool)
    a=e.cooldown_indices(f.timestamp,eligible)
    assert list(a)==[0,12,24,36]
    assert list(e.cooldown_indices(f.timestamp.iloc[:30],eligible[:30]))==list(a[a<30])


def test_audit_gap_no_return_across_gap_and_decimal_grid():
    f=bars(count=10).drop(index=3)
    f.loc[4,["open","close","high","low"]]=[1.41234,1.41234,1.413,1.412]
    start=f.timestamp.min();end=start+pd.Timedelta(minutes=50)
    r,valid=audit_feed(f,start,end)
    m=r["monthly"][0]
    assert m["missing_open_slots"]==1
    assert m["max_contiguous_missing_slots"]==1
    assert m["contiguous_returns"]==7
    assert m["close_on_4dp_grid"]==pytest.approx(8/9)
    assert m["close_on_5dp_grid"]==1
    assert not r["structural_errors"]
    assert len(valid)==9


def test_audit_structural_errors_and_empty_month():
    f=bars(count=10)
    f.loc[2,"high"]=1.2
    f=pd.concat([f,f.iloc[[1]]],ignore_index=True)
    r,valid=audit_feed(f,"2025-01-01T00:00:00Z","2025-03-01T00:00:00Z")
    assert r["structural_errors"]
    assert r["defects"]["invalid_ohlc"]==1
    assert r["defects"]["duplicate_rows"]==2
    assert len(valid)==8
    feb=r["monthly"][1]
    assert feb["month_utc"]=="2025-02"
    assert feb["observed_valid_slots"]==0
    assert feb["coverage_fraction"]==0
    json.dumps(r,allow_nan=False)


def test_monthly_precision_shift():
    t=pd.date_range("2025-01-01","2025-03-01",freq="5min",tz="UTC",inclusive="left")
    t=t[[market_open(x) for x in t]]
    c=np.where(t.month==1,1.4,1.40001)
    f=pd.DataFrame({"timestamp":t,"open":c,"close":c,"high":c+.001,"low":c-.001})
    r,_=audit_feed(f,"2025-01-01T00:00:00Z","2025-03-01T00:00:00Z")
    assert r["coverage_fraction"]==1
    assert any(x["kind"]=="observed_grid_shift" and x["month_utc"]=="2025-02" for x in r["flags"])


def test_score_breakout_and_conditional_direction_and_bootstrap():
    t=pd.date_range("2025-01-01",periods=120,freq="D",tz="UTC")
    y=np.tile([0,1,2],40)
    ledger=pd.DataFrame({"decision_at":t,"target":y,"wick_only":False})
    for name in e.BASELINES:
        ledger[[name+"_down",name+"_inside",name+"_up"]]=np.full((120,3),1/3)
    p=np.full((120,3),.02);p[np.arange(120),y]=.96
    ledger[["model_down","model_inside","model_up"]]=p
    r=e.summarize(ledger)
    assert r["model"]["breakout"]["rows"]==120
    assert r["model"]["direction_given_break"]["rows"]==80
    assert r["observed_breakout_fraction"]==pytest.approx(2/3)
    assert r["uncertainty"]["interval_95"][0]>0
    assert all(e.check_report(r,100).values())
    bad={**r,"multiclass_skill":-.01}
    c={"minutes":30,"development":r,"folds":[r,r,bad]}
    assert e.select([c],100) is None
    assert not c["checks"]["each_fold_supported_and_positive"]
    # Monthly subsets with no breakout must not produce bogus direction probabilities.
    only_inside = ledger[ledger.target.eq(1)].copy()
    x=e.summarize(only_inside,uncertainty=False)
    assert x["conditional_direction_skill"] is None
    assert x["model"]["direction_given_break"] is None
    json.dumps(r,allow_nan=False)


def controlled_prices(days=85):
    t=pd.date_range("2025-01-01",periods=days*288,freq="5min",tz="UTC")
    t=t[[market_open(x) for x in t]]
    rng=np.random.default_rng(41)
    c=np.round(1.4+np.cumsum(rng.choice([-2,-1,0,1,2],len(t)))*.00001,5)
    op=np.r_[c[0],c[:-1]]
    return pd.DataFrame({"timestamp":t,"open":op,"close":c,"high":np.maximum(c,op)+.00002,
                         "low":np.minimum(c,op)-.00002})


def test_real_event_features_prefix_invariance():
    f=controlled_prices()
    prefix=f.iloc[:11000].copy()
    full,_=e.event_dataset(f)
    earlier,_=e.event_dataset(prefix)
    assert len(earlier)>10
    safe=full[full.end_60<=prefix.timestamp.max()+e.BASE_STEP].reset_index(drop=True)
    pd.testing.assert_frame_equal(earlier,safe)
    assert earlier.decision_at.diff().dropna().ge(pd.Timedelta(minutes=60)).all()
    for row in earlier.iloc[:5].itertuples():
        closed=prefix[prefix.timestamp<row.decision_at].tail(e.RANGE_BARS)
        assert row.support==closed.low.min() and row.resistance==closed.high.max()


def synthetic_events():
    # Controlled, separable targets to test the complete chronological protocol;
    # these are NOT market data or performance claims.
    t=pd.date_range("2025-01-01",periods=4200,freq="4h",tz="UTC")
    rng=np.random.default_rng(12); y=rng.integers(0,3,len(t))
    d=pd.DataFrame({"decision_at":t,"end_60":t+pd.Timedelta(hours=1),
                    "support":1.3,"resistance":1.5,"entry_price":1.4,
                    "complete_path":True})
    for col in e.EVENT_COLUMNS:
        d[col]=rng.normal(size=len(t))
    d["event_range_location"]=rng.uniform(size=len(t))
    d["event_width_atr"]=y+rng.normal(scale=.1,size=len(t))
    for m in e.HORIZONS:
        d[f"target_{m}"]=y
        d[f"break_at_{m}"]=t+pd.Timedelta(minutes=5)
        d[f"wick_only_{m}"]=False
        d[f"end_{m}"]=t+pd.Timedelta(minutes=m)
    return d


def test_develop_real_classifier_smoke(monkeypatch):
    d=synthetic_events()
    cutoff=d.decision_at.max()+pd.Timedelta(hours=2)
    monkeypatch.setattr(e,"HORIZONS",(30,))
    monkeypatch.setattr(e,"event_dataset",lambda _:(d,{"complete_events":len(d)}))
    frame=bars()
    r,outputs=e.develop(frame,cutoff,threads=1,trees=5)
    assert len(r["candidates"])==2
    assert r["selection"] is not None
    for c in r["candidates"]:
        assert len(c["folds"])==3
        for f,w in zip(c["folds"],r["windows"]):
            assert pd.Timestamp(f["last_train_label"])<pd.Timestamp(w["calibration_start"])
            assert pd.Timestamp(f["last_calibration_label"])<pd.Timestamp(w["evaluation_start"])
    assert r["live_registration_supported"] is False
    assert len(outputs["ledgers"])==2


def test_lock_not_mature_and_no_live_registration(monkeypatch):
    now=pd.Timestamp("2026-12-23T18:01:00Z")
    start,end=e.lock_times(now,"2026-12-22T16:45:00Z",60)
    monkeypatch.setattr(e,"runtime_versions",lambda:{"test":"1"})
    lock={"event_version":e.VERSION,"source":"twelvedata","symbol":"USD/CAD",
          "minimum_events":100,"minimum_coverage":e.MIN_COVERAGE,"versions":{"test":"1"},
          "implementation_sha256":e.code_digest(),"locked_at":now.isoformat(),
          "development_end_exclusive":"2026-12-22T16:45:00Z",
          "forward_start":start.isoformat(),"forward_end_exclusive":end.isoformat()}
    assert start==pd.Timestamp("2026-12-23T18:05:00Z")
    with pytest.raises(InsufficientData,match="not mature"):
        e.check_lock(lock,end-pd.Timedelta(seconds=1))
    assert e.check_lock(lock,end)==(start,end)
    with pytest.raises(ValueError):
        verify_bundle({"kind":"event_research","symbol":"USD/CAD"},"USD/CAD")


def test_corrupted_frozen_artifact_rejected_before_loading(tmp_path,monkeypatch):
    f=bars(count=30)
    start=f.timestamp.iloc[15];end=f.timestamp.max()+e.BASE_STEP
    cutoff=f.timestamp.iloc[10]
    _,old=audit_feed(f,f.timestamp.min(),cutoff)
    lock={"symbol":"USD/CAD","history_start":f.timestamp.min().isoformat(),
          "development_end_exclusive":cutoff.isoformat(),"history_sha256":fingerprint(old),
          "artifact_sha256":hashlib.sha256(b"valid").hexdigest()}
    (tmp_path/"forward-lock.json").write_text(json.dumps(lock))
    (tmp_path/"frozen-event-research.joblib").write_bytes(b"invalid")
    monkeypatch.setattr(e,"check_lock",lambda lock,now:(start,end))
    with pytest.raises(ValueError,match="checksum"):
        e.evaluate(tmp_path,reader=lambda *_:(f,None))


def test_prospective_save_and_evaluate_controlled_events(tmp_path,monkeypatch):
    d=synthetic_events()
    cutoff=pd.Timestamp("2026-06-01T00:00:00Z")
    monkeypatch.setattr(e,"HORIZONS",(30,))
    monkeypatch.setattr(e,"event_dataset",lambda _:(d,{"complete_events":len(d)}))
    start=cutoff-pd.Timedelta(days=7)
    # Complete controlled OHLC for integrity/lock checks; the event feature
    # fixture above is deliberately artificial for testing the model protocol.
    frame=bars(start=start.isoformat(), count=40*288)
    frame=frame[frame.timestamp.map(market_open)].reset_index(drop=True)
    audit,old=audit_feed(frame,start,cutoff)
    report,outputs=e.develop(old,cutoff,threads=1,trees=5)
    assert "model" in outputs
    report["symbol"]="USD/CAD"
    directory=tmp_path/"locked"
    e.save_development(directory,report,outputs,old,audit,30,clock=lambda:cutoff)
    assert report["forward_test"]["status"]=="locked"
    assert (directory/"event_comparison.csv").exists()
    assert (directory/"monthly_integrity.csv").exists()
    end=pd.Timestamp(report["forward_test"]["forward_end_exclusive"])
    with pytest.raises(InsufficientData,match="not mature"):
        e.evaluate(directory,clock=lambda:cutoff,reader=lambda *_:(frame,None))
    result=e.evaluate(directory,clock=lambda:end,reader=lambda *_:(frame,None))
    assert result["coverage"]==1
    assert result["live_registration_supported"] is False
    assert (directory/"forward-event-report.json").exists()
    assert (directory/"forward-events.csv").exists()
    with pytest.raises(ValueError,match="already evaluated"):
        e.evaluate(directory,clock=lambda:end,reader=lambda *_:(frame,None))
