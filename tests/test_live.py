"""Phase 8 safety and lifecycle tests; no provider or broker requests."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import joblib
import pytest

from quantintel import live
from quantintel.ftt_features import FEATURE_COLUMNS, FEATURE_VERSION

UTC = timezone.utc
SLOT = datetime(2025, 12, 1, 12, tzinfo=UTC)
PUBLISHED = SLOT+timedelta(seconds=60)
SHA = "a"*64


def approved_bundle():
    boundary = (SLOT-timedelta(days=1)).isoformat()
    policy = {"payout":.8,"edge":.03,"tie_return":0.}
    report = {"symbol":"USD/CAD","source":"twelvedata","input":"postgresql",
              "research_only":True,"feature_version":FEATURE_VERSION,
              "research_screen_passed":True,"policy":policy,
              "selection":{"status":"validation_screen_passed","algorithm":"xgboost","minutes":5},
              "holdout":{"algorithm":"xgboost","minutes":5,"evaluated_through":boundary}}
    return {"symbol":"USD/CAD","source":"twelvedata","research_only":True,
            "algorithm":"xgboost","feature_version":FEATURE_VERSION,
            "feature_columns":FEATURE_COLUMNS,"models":{5:SimpleNamespace(evaluated_through=boundary,minutes=5,algorithm="xgboost")},
            "policy":policy,"report":report}


def forecast(side="UP"):
    return {"symbol":"USD/CAD","source":"twelvedata","research_only":True,
            "status":"WAIT" if side=="WAIT" else "RESEARCH",
            "decision_at":SLOT.isoformat(),"entry_price_proxy":1.4,
            "policy":{"payout":.8,"edge":.03,"tie_return":0.},
            "horizons":[{"minutes":5,"expiry_at":(SLOT+timedelta(minutes=5)).isoformat(),
                         "probabilities":{"DOWN":.2,"TIE":.05,"UP":.75},"decision":side},
                        {"minutes":15,"decision":"WAIT"}]}


@pytest.mark.parametrize("change", [
    lambda b:b["report"].update(research_screen_passed=False),
    lambda b:b["report"].update(input="user_supplied_csv"),
    lambda b:b["report"]["selection"].update(status="benchmark_only"),
    lambda b:b["models"].update({15:b["models"][5]}),
    lambda b:b["report"]["holdout"].update(minutes=15),
    lambda b:b["report"]["holdout"].update(evaluated_through=SLOT.isoformat()),
    lambda b:b.update(source="other"),
])
def test_ineligible_bundle_rejected(change):
    bundle = approved_bundle()
    change(bundle)
    with pytest.raises(ValueError):
        live.verify_bundle(bundle,"USD/CAD")


def test_registry_relative_path_and_tamper_detection(tmp_path,monkeypatch):
    registry = tmp_path/"live-models.json"
    model = tmp_path/"own-model.joblib"
    joblib.dump(approved_bundle(),model)
    registration = live.register(registry,"USD/CAD",model)
    assert registration["file"] == "own-model.joblib"
    _, digest = live.load_registered(registry,"USD/CAD")
    assert digest == registration["sha256"]
    model.write_bytes(b"changed data")
    monkeypatch.setattr(live.joblib,"load",lambda _:pytest.fail("Checksum must be verified before load"))
    with pytest.raises(ValueError,match="checksum"):
        live.load_registered(registry,"USD/CAD")


def test_registry_rejects_outside_artifact_directory(tmp_path):
    root = tmp_path/"artifacts"
    root.mkdir()
    model = tmp_path/"model.joblib"
    joblib.dump(approved_bundle(),model)
    with pytest.raises(ValueError):
        live.register(root/"registry.json","USD/CAD",model)


def test_scheduler_uses_next_slot_not_replay():
    assert live.scheduled_tick(SLOT,60)==PUBLISHED
    assert live.scheduled_tick(PUBLISHED,60)==PUBLISHED+timedelta(minutes=5)
    with pytest.raises(ValueError):
        live.scheduled_tick(SLOT,121)


def test_missing_model_wait_without_reading_market_data(tmp_path):
    slot,published,digest,result = live.evaluate_cycle(
        "USD/CAD",tmp_path/"absent.json",clock=lambda:PUBLISHED,
        reader=lambda *a,**kw:pytest.fail("Do not read full history without an eligible bundle"))
    assert slot==SLOT and published==PUBLISHED and digest is None
    assert result["status"]=="WAIT" and len(result["horizons"])==5
    assert live.forecast_rows(result,slot,published,digest)==[]


def test_stale_slot_and_late_model_cannot_emit(monkeypatch):
    result = forecast()
    monkeypatch.setattr(live,"score",lambda *a,**kw:result)
    clock = iter([PUBLISHED,SLOT+timedelta(seconds=121)])
    _,_,_,late = live.evaluate_cycle("USD/CAD","unused",clock=lambda:next(clock),
        reader=lambda *a,**kw:(None,None),loader=lambda *a:(approved_bundle(),SHA))
    assert late["reason"]=="Publication window expired"
    result["decision_at"]=(SLOT-timedelta(minutes=5)).isoformat()
    _,_,_,stale = live.evaluate_cycle("USD/CAD","unused",clock=lambda:PUBLISHED,
        reader=lambda *a,**kw:(None,None),loader=lambda *a:(approved_bundle(),SHA))
    assert stale["status"]=="WAIT" and "slot" in stale["reason"]


def test_model_failure_is_safe_wait_and_does_not_expose_secret(tmp_path):
    def loader(*a):
        raise RuntimeError("TEST_SECRET")
    _,_,_,result = live.evaluate_cycle("USD/CAD",tmp_path/"registry.json",
                                      clock=lambda:PUBLISHED,loader=loader)
    assert result["status"]=="WAIT" and "TEST_SECRET" not in str(result)


def test_probability_abstention_still_has_evaluable_forecast():
    records = live.forecast_rows(forecast("WAIT"),SLOT,PUBLISHED,SHA)
    assert len(records)==1 and records[0][0]==5 and records[0][7]=="WAIT"
    with pytest.raises(ValueError):
        live.forecast_rows(forecast(),SLOT,SLOT+timedelta(seconds=121),SHA)


@pytest.mark.parametrize("price,side,expected,net",[(1.5,"UP","UP",.8),(1.3,"UP","DOWN",-1.),
                                                     (1.4,"UP","TIE",0.),(1.5,"WAIT","UP",None)])
def test_exact_expiry_outcomes(price,side,expected,net):
    expiry = SLOT+timedelta(minutes=5)
    result = live.outcome(SLOT,expiry,1.4,side,.8,0.,[(SLOT,price)],expiry+live.PUBLISH_GRACE)
    assert result==("settled",expected,price,net)


def test_no_early_expiry_or_gap_imputation():
    expiry = SLOT+timedelta(minutes=15)
    observed = [(SLOT,1.4),(SLOT+timedelta(minutes=10),1.5)]
    assert live.outcome(SLOT,expiry,1.4,"UP",.8,0.,observed,expiry) is None
    assert live.outcome(SLOT,expiry,1.4,"UP",.8,0.,observed,expiry+timedelta(minutes=5)) is None
    assert live.outcome(SLOT,expiry,1.4,"UP",.8,0.,observed,expiry+live.GAP_GRACE)==("missing_data",None,None,None)
    observed.insert(1,(SLOT+timedelta(minutes=5),1.43))
    assert live.outcome(SLOT,expiry,1.4,"UP",.8,0.,observed,expiry+timedelta(minutes=5))[1]=="UP"
