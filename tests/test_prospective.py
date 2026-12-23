"""A prospective publication must be current, immutable and label-blind until maturity."""
import copy

import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("joblib")

from quantintel import prospective as p, dashboard as d
from quantintel.events import first_close_labels
from quantintel.ranges import task_target

DECISION=pd.Timestamp("2026-12-23T17:05:00Z")
NOW=DECISION+pd.Timedelta(seconds=30)
END=DECISION+pd.Timedelta(days=60)


def snapshot():
    base={"forward_start":DECISION.isoformat(),"forward_end":END.isoformat(),"history_verified":True,
          "artifact_verified":True,"status":"RESEARCH","decision_at":DECISION.isoformat(),"minutes":45,
          "horizon_end":(DECISION+pd.Timedelta(minutes=45)).isoformat(),
          "benchmarks":{"prior":.4,"range_location":.45,"geometry_logistic":.5}}
    return {"run":"original","symbol":"USD/CAD","research_only":True,"source":"twelvedata","status":"RESEARCH",
        "as_of":NOW.isoformat(),"served_at":NOW.isoformat(),"input_sha256":"a"*64,
        "data":{"ready":True,"latest_close":DECISION.isoformat(),"quality_observed":NOW.isoformat()},
        "market":{"ready":True,"eligible":True,"sampled":True,"decision_at":DECISION.isoformat(),"close":1.4,
                  "last_event":{"support":1.39,"resistance":1.41,"decision_at":DECISION.isoformat()}},
        "tasks":{"persistence":{**base,"probability":.35,"lock_sha256":"b"*64,"artifact_sha256":"c"*64},
                 "breakout":{**base,"probability":.4,"lock_sha256":"d"*64,"artifact_sha256":"e"*64}},
        "candles":[{"time":(DECISION-pd.Timedelta(minutes=5)).isoformat(),"open":1.4,"high":1.41,"low":1.39,"close":1.4}]}


def test_drafts_current_frozen_event_with_benchmarks():
    s=snapshot()
    rows=p.drafts(s,NOW+pd.Timedelta(seconds=10))
    assert len(rows)==2
    assert {r["task"] for r in rows}=={"persistence","breakout"}
    for row in rows:
        assert row["published_at"]==NOW+pd.Timedelta(seconds=10)
        assert row["decision_at"]==DECISION
        assert row["support"]==1.39 and row["resistance"]==1.41
        assert row["p_geometry_logistic"]==.5
    assert "target" not in rows[0]


@pytest.mark.parametrize("seconds",[-1,121,300,3600])
def test_no_retroactive_or_future_publication(seconds):
    assert p.drafts(snapshot(),DECISION+pd.Timedelta(seconds=seconds))==[]


def test_fail_closed_noneligible_unverified_and_inconsistent():
    s=snapshot();s["market"]["sampled"]=False
    assert p.drafts(s,NOW)==[]
    s=snapshot();s["tasks"]["breakout"]["history_verified"]=False
    with pytest.raises(ValueError,match="Unverified"):p.drafts(s,NOW)
    s=snapshot();s["tasks"]["persistence"]["probability"]=.8
    with pytest.raises(ValueError,match="Inconsistent"):p.drafts(s,NOW)
    s=snapshot();s["tasks"]["breakout"]["probability"]=float("nan")
    with pytest.raises(ValueError,match="probability"):p.drafts(s,NOW)


def test_wait_has_no_publications():
    s=snapshot();s["status"]="WAIT"
    assert p.drafts(s,NOW)==[]


def future():
    return pd.DataFrame({"timestamp":pd.date_range(DECISION,periods=12,freq="5min"),"open":1.4,
        "high":1.405,"low":1.395,"close":1.4})


@pytest.mark.parametrize("case,task,expected",[
    ("inside","persistence",1),("wick","persistence",0),("wick","breakout",0),
    ("up","breakout",1),("up","direction",1),("down","direction",0),("inside","direction",None),
    ("touch","persistence",1),("late","breakout",0)
])
def test_outcomes_match_original_phase75_labels(case,task,expected):
    f=future()
    if case=="wick":f.loc[0,"high"]=1.42
    if case=="up":f.loc[0,["high","close"]]=[1.42,1.415]
    if case=="down":f.loc[0,["low","close"]]=[1.38,1.385]
    if case=="touch":f.loc[0,["high","low"]]=[1.41,1.39]
    if case=="late":f.loc[11,["high","close"]]=[1.42,1.415]
    row=p.drafts(snapshot(),NOW)[0];row["task"]=task
    out=p.outcome(row,f,END)
    assert out["target"]==expected
    assert out["status"]==("not_applicable" if expected is None else "resolved")
    prev=f.iloc[:1].copy()
    prev["timestamp"]=DECISION-pd.Timedelta(minutes=5)
    labels=first_close_labels(pd.concat([prev,f],ignore_index=True),[0],[1.39],[1.41])
    old=task_target(labels,task,45).iloc[0]
    assert pd.isna(old) if expected is None else old==expected


def test_no_early_outcomes_and_missing_common_path():
    row=p.drafts(snapshot(),NOW)[0];f=future()
    with pytest.raises(ValueError,match="not mature"):p.outcome(row,f,END-pd.Timedelta(seconds=1))
    assert p.outcome(row,f.iloc[:-1],END) is None
    bad=f.copy();bad.loc[11,"timestamp"]+=pd.Timedelta(minutes=5)
    assert p.outcome(row,bad,END) is None


def test_lock_hash_canonical_and_unrecorded_withheld():
    assert p.lock_hash({"a":1,"b":2})==p.lock_hash({"b":2,"a":1})
    s=snapshot();original=copy.deepcopy(s)
    d.withhold_unrecorded(s,"Ledger unavailable")
    assert s["status"]=="WAIT" and all(t["probability"] is None for t in s["tasks"].values())
    assert original["tasks"]["breakout"]["probability"]==.4


def test_operational_alerts_not_false_alarm_between_normal_polls():
    result={"data":{"market_open":True,"age_seconds":173,"fresh":False},"budget":{}}
    assert d.operational_alerts(result,False)==[]
    result["data"]["age_seconds"]=361
    assert "overdue" in d.operational_alerts(result,False)[0]
