"""Operations is separate from feature/model evaluation and external calls are mocked."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
import json
import subprocess

import pytest

from quantintel import operations as o, backup as b, local_supervisor as supervisor

NOW=datetime(2026,12,23,18,25,40,tzinfo=timezone.utc)
SLOT=NOW.replace(second=0)


def data():
    return dict(now=NOW,latest=SLOT,market_open=True,
        quality={"observed_at":SLOT+timedelta(seconds=15),"report":{"ready_for_research":True}},
        capture={"observed_at":NOW,"status":"WAIT","reason":"No currently eligible research forecast"},
        budget={"utc_day":NOW.date(),"daily_used":220,"blocked":False},cooldown=None,
        forecasts=[],daily=0,recovery=0)


def test_normal_wait_is_not_an_incident():
    assert not any(o.health_flags(data(),800).values())
    d=data()
    d["now"]=SLOT+timedelta(seconds=240)
    d["capture"]["observed_at"]=d["now"]
    assert not any(o.health_flags(d,800).values())


def test_alerts_separate_missing_data_quality_heartbeat_and_quota():
    d=data()
    d.update(latest=NOW-timedelta(seconds=361),capture=None)
    d["quality"]["report"]["ready_for_research"]=False
    d["budget"]["daily_used"]=800
    d["cooldown"]={"cooldown_until":NOW+timedelta(seconds=60)}
    assert all(o.health_flags(d,800).values())
    d["market_open"]=False
    assert not o.health_flags(d,800)["feed_overdue"]
    assert not o.health_flags(d,800)["quality_blocked"]
    assert o.health_flags(d,800)["recorder_stale"]


def test_database_failure_and_recovery_deduplicated(tmp_path,monkeypatch):
    sent=[]
    monkeypatch.setattr(o,"telegram_call",lambda *a:sent.append(a[-1]["text"]))
    config={"token":"12:abc","chat_id":"42"}
    state=o.State(tmp_path/"state.sqlite")
    def broken(*_):raise RuntimeError("secret")
    for _ in range(2):
        assert o.cycle(state,"run:pair","run","USD/CAD","dsn",config,800,NOW,
                       clock=lambda:NOW,reader=broken) is None
    assert len(sent)==1 and "unavailable" in sent[0] and "secret" not in sent[0]
    state.close()
    state=o.State(tmp_path/"state.sqlite")
    o.cycle(state,"run:pair","run","USD/CAD","dsn",config,800,NOW,
            clock=lambda:NOW+timedelta(seconds=1),reader=lambda *_:data())
    assert len(sent)==3 # recovery and one daily operational summary
    assert "RECOVERED" in sent[1] and "Counts only" in sent[2]
    state.close()


def test_current_recorded_estimates_only_once_and_no_replay(tmp_path,monkeypatch):
    sent=[]
    monkeypatch.setattr(o,"telegram_call",lambda *a:sent.append(a[-1]["text"]))
    config={"token":"12:abc","chat_id":"42"}
    d=data()
    valid={"id":1,"task":"persistence","decision_at":SLOT,"published_at":SLOT+timedelta(seconds=20),
           "horizon_minutes":45,"probability":.63}
    old={**valid,"id":2,"decision_at":SLOT-timedelta(minutes=5),"published_at":SLOT-timedelta(minutes=4)}
    pre_start={**valid,"id":3,"published_at":SLOT+timedelta(seconds=5)}
    d["forecasts"]=[valid,old,pre_start]
    path=tmp_path/"state.sqlite"
    for _ in range(2):
        state=o.State(path)
        o.cycle(state,"run:pair","run","USD/CAD","dsn",config,800,SLOT+timedelta(seconds=10),
                clock=lambda:NOW,reader=lambda *_:d)
        state.close()
    predictions=[m for m in sent if "Research estimate" in m]
    assert len(predictions)==1 and "63.0%" in predictions[0] and "not a trading signal" in predictions[0]
    assert len([m for m in sent if "daily operations snapshot" in m])==1


def test_uncertain_delivery_not_retried_and_secret_not_logged(tmp_path,monkeypatch,caplog):
    calls=[]
    def error(*a):
        calls.append(a)
        raise RuntimeError("secret token")
    monkeypatch.setattr(o,"telegram_call",error)
    config={"token":"12:abc","chat_id":"42"}
    state=o.State(tmp_path/"state.sqlite")
    o.deliver(state,"x","safe message",NOW,config)
    o.deliver(state,"x","safe message",NOW,config)
    assert len(calls)==1 and "secret token" not in caplog.text
    assert state.conn.execute("SELECT status FROM notices").fetchone()==("delivery_uncertain",)
    state.close()


def test_telegram_form_and_error_redaction():
    seen=[]
    class Response:
        def __enter__(self):return self
        def __exit__(self,*_):pass
        def read(self,*_):return b'{"ok":true,"result":{}}'
    def fake(req,timeout):
        seen.append(req)
        assert timeout==10
        return Response()
    assert o.telegram_call("12:abc","sendMessage",{"chat_id":"42","text":"Hello"},request=fake)=={}
    assert seen[0].data==b"chat_id=42&text=Hello"
    def bad(req,timeout):raise Exception(req.full_url)
    with pytest.raises(RuntimeError,match="^Telegram request failed$") as error:
        o.telegram_call("12:abc","sendMessage",{},request=bad)
    assert "12:abc" not in str(error.value)


def original_run(tmp_path):
    run=tmp_path/"origin"
    folder=run/"locks"/"breakout"
    folder.mkdir(parents=True)
    artifact=folder/"frozen-range-research.joblib"
    artifact.write_bytes(b"not deserialized")
    lock=dict(symbol="USD/CAD",development_end_exclusive="2026-12-22T16:45:00+00:00",
              artifact_sha256=b.digest(artifact))
    (folder/"forward-lock.json").write_text(json.dumps(lock))
    (run/"range_report.json").write_text(json.dumps({"symbol":"USD/CAD","source":"twelvedata","research_only":True,
        "forward_tests":{"breakout":{"status":"locked",**lock}}}))
    return run


def test_backup_verifies_archive_and_artifact_hashes_without_touching_original(tmp_path):
    run=original_run(tmp_path)
    calls=[]
    def execute(command,**kwargs):
        calls.append(command)
        if "pg_dump" in command:
            kwargs["stdout"].write(b"archive")
        else:
            assert kwargs["stdin"].read()==b"archive"
    result=b.make_backup(run,tmp_path/"backups","dsn","docker",execute=execute,clock=lambda:NOW)
    m=json.loads((result/"manifest.json").read_text())
    assert len(calls)==3 and "--list" in calls[1] and "--file=-" in calls[2]
    assert m["run"]==run.name and m["sha256"]["database.dump"]==b.digest(result/"database.dump")
    assert b.lock_files(result/"original-run"/run.name)==b.lock_files(run)
    assert (run/"locks"/"breakout"/"frozen-range-research.joblib").read_bytes()==b"not deserialized"


def test_backup_failure_cleans_partial_and_refuses_tampered_artifact(tmp_path):
    run=original_run(tmp_path)
    dest=tmp_path/"backups"
    def fail(*args,**kwargs):raise subprocess.CalledProcessError(1,["unsafe"])
    with pytest.raises(subprocess.CalledProcessError):
        b.make_backup(run,dest,"dsn",execute=fail)
    assert not list(dest.iterdir())
    (run/"locks"/"breakout"/"frozen-range-research.joblib").write_bytes(b"tampered")
    with pytest.raises(ValueError,match="checksum"):
        b.make_backup(run,dest,"dsn",execute=fail)


def test_native_backup_avoids_password_in_args():
    dump,restore,env=b.commands("native","host=localhost dbname=test user=quantintel password=topsecret")
    assert "topsecret" not in " ".join(dump+restore)
    assert env["PGPASSWORD"]=="topsecret"


def test_supervisor_requires_continuous_overlay_and_preserves_port_override(tmp_path):
    (tmp_path/"compose.override.yaml").touch()
    args=supervisor.compose_files(tmp_path)
    assert args[-2:]==["-f",str(tmp_path/"compose.continuous.yaml")]
    assert str(tmp_path/"compose.override.yaml") in args
    (tmp_path/"compose.override.yml").touch()
    with pytest.raises(ValueError,match="Ambiguous"):
        supervisor.compose_files(tmp_path)
