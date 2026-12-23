"""Phase 7.5 binary objectives, causal normalizing features and research locks."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("joblib")

from quantintel import ranges as r
from quantintel.adaptive import fingerprint
from quantintel.events import first_close_labels
from quantintel.feed_audit import audit_feed
from quantintel.ftt_backtest import InsufficientData
from quantintel.live import verify_bundle
from quantintel.twelve_data import market_open


def bars(start="2025-01-06",count=30):
    t=pd.date_range(start,periods=count,freq="5min",tz="UTC")
    c=np.full(count,1.4)
    return pd.DataFrame({"timestamp":t,"open":c,"close":c,"high":c+.001,"low":c-.001})


def test_three_objectives_distinguish_wick_close_and_conditional_direction():
    f=bars(count=50)
    f.loc[1,"high"]=1.42  # wick only at the first decision
    f.loc[13,["close","high"]]=[1.41,1.411]  # upward close breakout
    f.loc[25,["close","low"]]=[1.38,1.379]  # downward close breakout
    indices=[0,12,24,36]
    y=first_close_labels(f,indices,[1.39]*4,[1.405]*4)
    assert y.complete_path.all()
    assert list(r.task_target(y,"persistence",30))==[0,0,0,1]
    assert list(r.task_target(y,"breakout",30))==[0,1,1,0]
    direction=r.task_target(y,"direction",30)
    assert direction.isna().tolist()==[True,False,False,True]
    assert direction.dropna().tolist()==[1,0]
    # No actual breakout and no wick beyond the boundary means true recorded
    # OHLC persistence. Exactly touching the boundary is inside.
    f=bars()
    f.loc[1,"high"]=1.405
    y=first_close_labels(f,[0],[1.39],[1.405])
    assert r.task_target(y,"persistence",30).item()==1


def test_prior_normalization_excludes_current_and_future():
    x=pd.Series(np.linspace(1,5,800))
    normal=r.prior_relative(x)
    expected=np.log(x/x.shift(1).rolling(288,min_periods=144).median())
    pd.testing.assert_series_equal(normal,expected)
    mutated=x.copy();mutated.iloc[500:]*=100
    pd.testing.assert_series_equal(normal.iloc[:500],r.prior_relative(mutated).iloc[:500])


def controlled_prices(days=75):
    t=pd.date_range("2025-01-01",periods=days*288,freq="5min",tz="UTC")
    t=t[[market_open(x) for x in t]]
    rng=np.random.default_rng(41)
    c=np.round(1.4+np.cumsum(rng.choice([-2,-1,0,1,2],len(t)))*.00001,5)
    o=np.r_[c[0],c[:-1]]
    return pd.DataFrame({"timestamp":t,"open":o,"close":c,"high":np.maximum(c,o)+.00002,
                         "low":np.minimum(c,o)-.00002})


def test_real_features_and_events_prefix_invariant():
    f=controlled_prices()
    prefix=f.iloc[:10000].copy()
    full,_=r.range_dataset(f)
    shorter,_=r.range_dataset(prefix)
    assert len(shorter)>10
    expected=full[full.end_60<=prefix.timestamp.max()+r.BASE_STEP].reset_index(drop=True)
    pd.testing.assert_frame_equal(shorter,expected)
    assert shorter.decision_at.diff().dropna().ge(pd.Timedelta(minutes=60)).all()
    assert "event_width_atr" not in r.COLUMNS and "normalized_width_atr" in r.COLUMNS


def synthetic_events():
    """Learnable controlled outcome data; no simulated market performance claims."""
    t=pd.date_range("2025-01-01",periods=5000,freq="4h",tz="UTC")
    rng=np.random.default_rng(12)
    y=rng.integers(0,3,len(t))
    wick=(y==1)&(rng.random(len(y))<.35)
    d=pd.DataFrame({"decision_at":t,"end_60":t+pd.Timedelta(hours=1),"support":1.3,
                    "resistance":1.5,"entry_price":1.4,"event_width_atr":rng.uniform(1,4,len(t)),
                    "complete_path":True})
    for col in r.COLUMNS:
        d[col]=rng.normal(size=len(t))
    d["event_range_location"]=rng.uniform(size=len(t))
    d["edge_distance"]=np.minimum(d.event_range_location,1-d.event_range_location)
    # The complex features, not the geometric controls, carry the artificial signal.
    d["compression_ratio"]=(y!=1).astype(float)+rng.normal(scale=.12,size=len(t))
    d["directional_efficiency"]=(y==2).astype(float)+rng.normal(scale=.12,size=len(t))
    d["m5_rsi"]=(~((y!=1)|wick)).astype(float)+rng.normal(scale=.12,size=len(t))
    for m in r.HORIZONS:
        d[f"target_{m}"]=y
        d[f"wick_only_{m}"]=wick
        d[f"end_{m}"]=t+pd.Timedelta(minutes=m)
    return d


def test_binary_model_and_direction_predictions_on_all_events():
    d=synthetic_events()
    tr=r.labeled(d.iloc[:2000],"direction",30)
    ca=r.labeled(d.iloc[2000:3000],"direction",30)
    test=d.iloc[3000:3500]
    model=r.fit_binary(tr,ca,r.COLUMNS,"logistic",1,5)
    baseline=r.fit_benchmarks(tr,ca,1,5)
    ledger=r.ledger_for(test,"direction",30,model,baseline,"test")
    assert len(ledger)==len(test)
    assert ledger.p_model.notna().all()
    assert ledger.scored.sum()==test.target_30.ne(1).sum()
    assert ledger.loc[~ledger.scored,"target"].isna().all()
    results=r.summarize(ledger)
    assert results["opportunities"]==500
    assert results["scored_rows"]==int(test.target_30.ne(1).sum())
    assert set(results["benchmarks"])==set(r.BASELINES)
    json.dumps(results,allow_nan=False)


def test_binary_support_does_not_count_nonbreaks_as_direction():
    d=synthetic_events().iloc[:300].copy()
    d["target_30"]=1
    y=r.labeled(d,"direction",30)
    assert y.empty
    with pytest.raises(InsufficientData,match="Need"):
        r.support(y,100,10)


def test_skill_ci_and_task_specific_gate():
    t=pd.date_range("2025-01-01",periods=120,freq="D",tz="UTC")
    y=np.tile([0,1],60)
    ledger=pd.DataFrame({"decision_at":t,"target":y,"scored":True,"p_model":np.where(y,.98,.02)})
    for name in r.BASELINES:
        ledger[f"p_{name}"]=.5
    result=r.summarize(ledger)
    assert result["uncertainty"]["interval_95"][0]>0
    assert all(r.acceptance(result,100).values())
    bad={**result,"log_loss_skill":-.01}
    persistence={"task":"persistence","minutes":30,"development":result,"folds":[result]*3}
    direction={"task":"direction","minutes":30,"development":result,"folds":[result,result,bad]}
    assert set(r.select([persistence,direction],100))=={"persistence"}
    assert not direction["checks"]["each_fold_supported_and_positive"]


def test_coherence_is_diagnostic_not_silent_adjustment():
    t=pd.date_range("2025-01-01",periods=2,freq="h",tz="UTC")
    a=pd.DataFrame({"decision_at":t,"p_model":[.8,.4]})
    b=pd.DataFrame({"decision_at":t,"p_model":[.5,.4]})
    result=r.coherence({("persistence","logistic",30):a,("breakout","logistic",30):b})
    assert result[0]["incoherent_rows"]==1
    assert result[0]["max_excess"]==pytest.approx(.3)
    assert a.p_model.iloc[0]==.8


def test_develop_independent_estimators_and_purged_windows(monkeypatch):
    d=synthetic_events()
    cutoff=pd.Timestamp("2026-08-01T00:00:00Z")
    monkeypatch.setattr(r,"HORIZONS",(30,))
    monkeypatch.setattr(r,"range_dataset",lambda frame:(d[d.end_60<=frame.timestamp.max()+r.BASE_STEP].copy(),{"complete_events":len(d)}))
    # Supply completed controlled price history through the development cutoff.
    frame=bars(start="2026-07-20",count=12*288)
    report,outputs=r.develop(frame,cutoff,threads=1,trees=5)
    assert len(report["candidates"])==6
    assert len(outputs["ledgers"])==6
    assert report["live_registration_supported"] is False
    for c in report["candidates"]:
        for f,w in zip(c["folds"],report["windows"]):
            assert pd.Timestamp(f["last_train_label"])<pd.Timestamp(w["calibration_start"])
            assert pd.Timestamp(f["last_calibration_label"])<pd.Timestamp(w["evaluation_start"])
    assert len(report["coherence_diagnostics"])==2


def test_locked_forward_task_end_to_end(tmp_path,monkeypatch):
    d=synthetic_events()
    cutoff=pd.Timestamp("2026-07-01T00:00:00Z")
    start=cutoff-pd.Timedelta(days=7)
    frame=bars(start=start.isoformat(),count=40*288)
    frame=frame[frame.timestamp.map(market_open)].reset_index(drop=True)
    audit,old=audit_feed(frame,start,cutoff)
    monkeypatch.setattr(r,"HORIZONS",(30,))
    monkeypatch.setattr(r,"range_dataset",lambda f:(d[d.end_60<=f.timestamp.max()+r.BASE_STEP].copy(),{"complete_events":len(d)}))
    report,outputs=r.develop(old,cutoff,threads=1,trees=5)
    assert outputs["models"]
    report["symbol"]="USD/CAD"
    directory=tmp_path/"range-run"
    r.save(directory,report,outputs,old,audit,30,clock=lambda:cutoff)
    assert r.status(directory,clock=lambda:cutoff)
    assert (directory/"range_comparison.csv").exists()
    task=next(k for k,v in report["forward_tests"].items() if v["status"]=="locked")
    lock=report["forward_tests"][task]
    end=pd.Timestamp(lock["forward_end_exclusive"])
    with pytest.raises(InsufficientData,match="not mature"):
        r.evaluate(directory,task,clock=lambda:cutoff,reader=lambda *_:(frame,None))
    result=r.evaluate(directory,task,clock=lambda:end,reader=lambda *_:(frame,None))
    assert result["coverage"]==1
    assert result["live_registration_supported"] is False
    assert (directory/"locks"/task/"forward-events.csv").exists()
    with pytest.raises(ValueError,match="already evaluated"):
        r.evaluate(directory,task,clock=lambda:end,reader=lambda *_:(frame,None))


def test_corrupted_artifact_rejected_and_no_live_registration(tmp_path,monkeypatch):
    f=bars(count=30)
    start=f.timestamp.iloc[15];end=f.timestamp.max()+r.BASE_STEP;cutoff=f.timestamp.iloc[10]
    _,old=audit_feed(f,f.timestamp.min(),cutoff)
    lock={"symbol":"USD/CAD","history_start":f.timestamp.min().isoformat(),
          "development_end_exclusive":cutoff.isoformat(),"history_sha256":fingerprint(old),
          "artifact_sha256":hashlib.sha256(b"valid").hexdigest()}
    folder=tmp_path/"locks"/"breakout";folder.mkdir(parents=True)
    (folder/"forward-lock.json").write_text(json.dumps(lock))
    (folder/"frozen-range-research.joblib").write_bytes(b"invalid")
    monkeypatch.setattr(r,"check_lock",lambda lock,task,now:(start,end))
    with pytest.raises(ValueError,match="checksum"):
        r.evaluate(tmp_path,"breakout",reader=lambda *_:(f,None))
    with pytest.raises(ValueError):
        verify_bundle({"kind":"range_research","symbol":"USD/CAD"},"USD/CAD")
