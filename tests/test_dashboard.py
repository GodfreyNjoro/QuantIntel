"""Phase 7.6 monitor: no future labeling, no provider requests, fail-closed display."""
import hashlib
import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
joblib = pytest.importorskip("joblib")

from quantintel import dashboard as d, ranges
from quantintel.adaptive import fingerprint, runtime_versions
from quantintel.ftt_backtest import distribution_reference


NOW = pd.Timestamp("2026-12-21T04:00:30Z")
START = pd.Timestamp("2026-12-21T02:00:00Z")
CUTOFF = START-pd.Timedelta(minutes=5)
HISTORY = START-pd.Timedelta(hours=2)


class FixedEstimator:
    def predict_proba(self, features):
        return np.tile([.5, .5], (len(features), 1))


def controlled():
    times = pd.date_range(HISTORY, NOW.floor("5min"), freq="5min", inclusive="left")
    return pd.DataFrame({"timestamp":times,"open":1.4,"high":1.41,"low":1.39,"close":1.4})


def feature_frame(candles):
    f = pd.DataFrame({k: np.ones(len(candles)) for k in ranges.COLUMNS})
    f["decision_at"] = candles.timestamp+d.BASE_STEP
    f["entry_price"], f["support"], f["resistance"] = candles.close, candles.low, candles.high
    f["event_width_atr"] = 1.
    f["ready"], f["eligible"], f["regime"] = True, False, "consolidating"
    f.loc[len(f)-1, "eligible"] = True
    return f


def live_quality(frame, now=NOW):
    return now, {"ready_for_research":True, "fresh":True, "last":frame.timestamp.iloc[-1].isoformat()}


def frozen(tmp, frame, probabilities=None):
    if probabilities is None:
        probabilities = {"persistence":.35,"breakout":.40}
    report = {"source":"twelvedata","research_only":True,"symbol":"USD/CAD","forward_tests":{}}
    old = frame[frame.timestamp<CUTOFF]
    ref = distribution_reference(feature_frame(frame), (*ranges.COLUMNS,"event_width_atr"))
    for task,p in probabilities.items():
        folder = tmp/"locks"/task
        folder.mkdir(parents=True)
        sel = {"task":task,"minutes":45,"algorithm":"xgboost","status":"development_screen_passed"}
        model = {"columns":list(ranges.COLUMNS),"estimator":FixedEstimator(),"fallback":p}
        bundle = {"kind":"range_research","range_version":ranges.VERSION,"symbol":"USD/CAD","selection":sel,
                  "reference":ref,"model":model}
        artifact = folder/"frozen-range-research.joblib"
        joblib.dump(bundle,artifact)
        lock = {"range_version":ranges.VERSION,"source":"twelvedata","symbol":"USD/CAD",
                "history_start":HISTORY.isoformat(),"development_end_exclusive":CUTOFF.isoformat(),
                "locked_at":CUTOFF.isoformat(),"forward_start":START.isoformat(),"forward_end_exclusive":(START+pd.Timedelta(days=60)).isoformat(),
                "history_sha256":fingerprint(old),"implementation_sha256":ranges.code_digest(),"versions":runtime_versions(),
                "minimum_events":100,"minimum_coverage":ranges.MIN_COVERAGE,"selection":sel,
                "artifact_sha256":hashlib.sha256(artifact.read_bytes()).hexdigest()}
        (folder/"forward-lock.json").write_text(json.dumps(lock))
        report["forward_tests"][task] = {"status":"locked",**lock}
    (tmp/"range_report.json").write_text(json.dumps(report))
    return tmp


def run(tmp, frame, quality=None, clock=lambda:NOW):
    return d.snapshot("USD/CAD",tmp,clock=clock,reader=lambda *_:(frame,quality,{}))


@pytest.fixture
def features(monkeypatch):
    monkeypatch.setattr(ranges,"range_features",feature_frame)


def test_fresh_eligible_research_and_no_forward_outcomes(tmp_path, features, monkeypatch):
    frame = controlled()
    path = frozen(tmp_path,frame)
    def forbidden(*_a,**_k):
        pytest.fail("Dashboard must not label or evaluate outcomes")
    monkeypatch.setattr(ranges,"evaluate",forbidden)
    monkeypatch.setattr(ranges,"range_dataset",forbidden)
    before = {p:p.read_bytes() for p in path.rglob("*") if p.is_file()}
    result = run(path,frame,live_quality(frame))
    assert result["status"] == "RESEARCH"
    assert result["tasks"]["persistence"]["probability"] == .35
    assert result["tasks"]["breakout"]["probability"] == .4
    assert result["tasks"]["direction"]["probability"] is None
    assert result["tasks"]["breakout"]["coverage"]["coverage_fraction"] == 1
    assert result["tasks"]["breakout"]["forward_state"] == "collecting"
    assert result["tasks"]["breakout"]["drift"] is None
    assert result["live_registration_supported"] is False
    assert before == {p:p.read_bytes() for p in path.rglob("*") if p.is_file()}
    json.dumps(result,allow_nan=False)


@pytest.mark.parametrize("kind",["stale","missing_quality","bad_quality","wrong_report_bar","cooldown"])
def test_wait_for_ineligible_or_stale_data(tmp_path,features,monkeypatch,kind):
    frame=controlled();path=frozen(tmp_path,frame);quality=live_quality(frame)
    if kind=="stale":
        frame=frame.iloc[:-1]
    elif kind=="missing_quality":
        quality=None
    elif kind=="bad_quality":
        quality[1]["ready_for_research"]=False
    elif kind=="wrong_report_bar":
        quality[1]["last"]=(frame.timestamp.iloc[-1]-d.BASE_STEP).isoformat()
    else:
        def cooled(f):
            b=feature_frame(f);b.loc[len(b)-2,"eligible"]=True;return b
        monkeypatch.setattr(ranges,"range_features",cooled)
    result=run(path,frame,quality)
    assert result["status"]=="WAIT"
    assert all(v["probability"] is None for v in result["tasks"].values())


def test_incoherent_pair_withheld_not_rescaled(tmp_path,features):
    frame=controlled();path=frozen(tmp_path,frame,{"persistence":.8,"breakout":.4})
    result=run(path,frame,live_quality(frame))
    assert result["coherent"] is False
    assert result["status"]=="WAIT"
    assert all(t["probability"] is None for t in result["tasks"].values())


def test_original_history_changed_blocks_model(tmp_path,features):
    frame=controlled();path=frozen(tmp_path,frame)
    frame.loc[0,"close"]=1.405
    result=run(path,frame,live_quality(frame))
    assert not result["tasks"]["persistence"]["history_verified"]
    assert result["tasks"]["persistence"]["probability"] is None


def test_artifact_hash_checked_before_deserialization(tmp_path,features,monkeypatch):
    frame=controlled();path=frozen(tmp_path,frame,{"breakout":.4})
    (path/"locks/breakout/frozen-range-research.joblib").write_bytes(b"changed")
    monkeypatch.setattr(joblib,"load",lambda *_:pytest.fail("Should not deserialize altered bytes"))
    out=run(path,frame,live_quality(frame))
    assert not out["tasks"]["breakout"]["artifact_verified"]
    assert out["tasks"]["breakout"]["probability"] is None


def test_manifest_version_or_report_mismatch_fails_closed(tmp_path,features):
    frame=controlled();path=frozen(tmp_path,frame,{"breakout":.4})
    file=path/"locks/breakout/forward-lock.json"
    lock=json.loads(file.read_text())
    lock["versions"]["numpy"]="0.0.0"
    file.write_text(json.dumps(lock))
    report=json.loads((path/"range_report.json").read_text())
    report["forward_tests"]["breakout"]={"status":"locked",**lock}
    (path/"range_report.json").write_text(json.dumps(report))
    out=run(path,frame,live_quality(frame))
    assert out["tasks"]["breakout"]["probability"] is None
    assert "version" in out["tasks"]["breakout"]["reason"]


def test_expired_snapshot_and_publication_window(tmp_path,features):
    frame=controlled();path=frozen(tmp_path,frame)
    result=run(path,frame,live_quality(frame))
    expired=d.expire(result,NOW+pd.Timedelta(seconds=100))
    assert expired["status"]=="WAIT"
    assert expired["tasks"]["breakout"]["probability"] is None
    assert result["tasks"]["breakout"]["probability"]==.4
    stamps=iter([NOW,NOW+pd.Timedelta(seconds=100)])
    delayed=run(path,frame,live_quality(frame),clock=lambda:next(stamps))
    assert delayed["tasks"]["breakout"]["probability"] is None


def test_future_and_unfinished_candles():
    frame=controlled()
    tail=frame.iloc[[-1]].copy()
    tail["timestamp"]=NOW.floor("5min")
    combined=pd.concat([frame,tail])
    assert len(d.completed(combined,NOW))==len(frame)
    tail["timestamp"]=NOW.ceil("5min")
    with pytest.raises(ValueError,match="Future"):
        d.completed(pd.concat([frame,tail]),NOW)


def test_completed_matches_audit_session_and_history_hash():
    from quantintel.feed_audit import audit_feed
    t=pd.date_range("2026-12-18T00:00Z","2026-12-21T00:00Z",freq="5min",inclusive="left")
    f=pd.DataFrame({"timestamp":t,"open":1.4,"high":1.41,"low":1.39,"close":1.4})
    end=t[-1]+d.BASE_STEP
    _,expected=audit_feed(f,t[0],end)
    actual=d.completed(f,end)
    assert fingerprint(expected)==fingerprint(actual)


def test_chart_only_explicit_no_run(features):
    frame=controlled()
    result=run(None,frame,live_quality(frame))
    assert result["status"]=="WAIT"
    assert result["candles"][-1]["close"]==1.4
    assert all(x["probability"] is None for x in result["tasks"].values())


def test_http_static_snapshot_and_no_arbitrary_files():
    class Fixture:
        def read(self):
            return d.unavailable("USD/CAD")
    server=d.ThreadingHTTPServer(("127.0.0.1",0),d.handler(Fixture()))
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    address=f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(address+"/api/snapshot") as resp:
            assert json.load(resp)["research_only"] is True
            assert resp.headers["Cache-Control"]=="no-store"
        with urlopen(address+"/") as resp:
            assert b"Market overview" in resp.read()
            assert "frame-ancestors 'none'" in resp.headers["Content-Security-Policy"]
        with pytest.raises(HTTPError) as missing:
            urlopen(address+"/.env")
        assert missing.value.code==404
        with pytest.raises(HTTPError) as forbidden:
            urlopen(Request(address+"/api/snapshot",headers={"Host":"external.test"}))
        assert forbidden.value.code==403
    finally:
        server.shutdown();server.server_close();thread.join()

def test_feature_cache_reuses_only_identical_full_history(monkeypatch):
    frame = controlled()
    calls = []
    def build(f):
        calls.append(len(f))
        return feature_frame(f)
    monkeypatch.setattr(ranges, "range_features", build)
    cache = d.FeatureCache()
    cache.read(frame)
    cache.read(frame.copy())
    assert len(calls) == 1
    frame.loc[0, "close"] += .001
    cache.read(frame)
    assert len(calls) == 2
    cache.read(frame.iloc[:-1])
    assert len(calls) == 3

def test_revision_diagnostics_do_not_confuse_feed_freshness_and_quality(tmp_path,features):
    frame=controlled()
    path=frozen(tmp_path,frame)
    quality=live_quality(frame)
    quality[1].update(quality_policy="immutable-latest-v2",
                      quality_gate_reason="prior_revisions_preserved",
                      prior_conflicting_existing_candles=3,latest_candle_matches_stored=True)
    result=run(path,frame,quality)
    assert result["data"]["fresh"] and result["data"]["quality_ready"]
    assert result["data"]["prior_revisions"]==3
    assert result["status"]=="RESEARCH"
    assert not d.operational_alerts(result,False)
    quality[1].update(ready_for_research=False,quality_gate_reason="latest_candle_conflict",
                      latest_candle_matches_stored=False)
    result=run(path,frame,quality)
    assert result["data"]["fresh"] and not result["data"]["quality_ready"]
    assert result["status"]=="WAIT"
    assert "conflicts" in result["reason"]
    assert all(task["probability"] is None for task in result["tasks"].values())
    assert any("conflicts" in message for message in d.operational_alerts(result,False))
