"""Opt-in integration tests. Use a dedicated PostgreSQL test database."""
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import psycopg
from psycopg.conninfo import make_conninfo
from psycopg import sql
import pytest

from quantintel.twelve_data import Batch, Candle, QuotaExceeded, STEP
from quantintel.twelve_store import PostgresBudget, PostgresStore

START = datetime(2025, 12, 1, tzinfo=timezone.utc)


class RedactedDSN(str):
    """Connect normally, but never display a connection string in pytest arguments."""
    def __repr__(self):
        return "<redacted PostgreSQL DSN>"


@pytest.fixture
def dsn():
    base = os.getenv("TEST_DATABASE_URL")
    if not base:
        pytest.skip("TEST_DATABASE_URL not configured")
    schema = "qi_test_" + uuid4().hex
    with psycopg.connect(base) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    isolated = make_conninfo(base, options=f"-c search_path={schema}")
    try:
        with psycopg.connect(isolated) as conn:
            for name in ("schema.sql", "twelve_data.sql"):
                conn.execute((Path(__file__).parents[1] / "sql" / name).read_text())
        with psycopg.connect(isolated, autocommit=True) as conn:
            for name in ("rate_limits.sql","live_predictions.sql","range_prospective.sql"):
                conn.execute((Path(__file__).parents[1] / "sql" / name).read_text())
        yield RedactedDSN(isolated)
    finally:
        with psycopg.connect(base) as conn:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def test_postgres_credit_limits_and_reset(dsn):
    now = [START]
    def sleep(seconds):
        now[0] += timedelta(seconds=seconds)
    budget = PostgresBudget(dsn, daily=3, per_minute=2, clock=lambda: now[0], sleep=sleep)
    budget.reserve()
    budget.reserve()
    budget.reserve()
    assert now[0] == START+timedelta(minutes=1)
    with pytest.raises(QuotaExceeded):
        budget.reserve()
    now[0] += timedelta(days=1)
    budget.reserve()
    budget.block_today()
    with pytest.raises(QuotaExceeded):
        budget.reserve()
    now[0] += timedelta(days=1)
    budget.reserve()
    with psycopg.connect(dsn) as conn:
        assert conn.execute("SELECT daily_used,minute_used,blocked FROM twelve_data_budget").fetchone() == (1, 1, False)


def test_postgres_checkpoint_upsert_and_aggregation(dsn):
    store = PostgresStore(dsn)
    end, middle = START+3*STEP, START+2*STEP
    assert store.checkpoint("USD/CAD", START, end) == START
    candles = [Candle(START+i*STEP, 1, 2+i, .5, 1.5) for i in range(3)]
    store.save("USD/CAD", Batch(candles[:2]), "historical", {}, (START,end,START,middle))
    assert store.checkpoint("USD/CAD", START, end) == middle
    store.save("USD/CAD", Batch(candles[2:]), "historical", {}, (START,end,middle,end))
    store.save("USD/CAD", Batch(candles), "live", {})
    with psycopg.connect(dsn) as conn:
        assert conn.execute("SELECT count(*) FROM candles").fetchone() == (4,)
        assert conn.execute("SELECT high FROM candles WHERE timeframe_minutes=15").fetchone() == (4.0,)
        assert conn.execute("SELECT count(*) FROM twelve_data_quality").fetchone() == (3,)
    assert store.checkpoint("USD/CAD", START, end) == end


def test_checkpoint_rolls_back_on_bad_insert(dsn):
    store = PostgresStore(dsn)
    end = START+STEP
    store.checkpoint("USD/CAD", START, end)
    with pytest.raises(psycopg.errors.CheckViolation):
        store.save("USD/CAD", Batch([Candle(START,-1,2,.5,1)]), "historical",
                   {}, (START,end,START,end))
    assert store.checkpoint("USD/CAD", START, end) == START


def test_twelvedata_only_ingestion_audit_and_model_read(dsn, monkeypatch):
    from quantintel.phase7 import audit
    from quantintel.ftt import read_candles

    store = PostgresStore(dsn)
    initial = [Candle(START + i*STEP, 1.4, 1.42, 1.39, 1.41) for i in range(3)]
    store.save("USD/CAD", Batch(initial), "historical", {})
    store.save("USD/CAD", Batch(initial), "live", {})
    with psycopg.connect(dsn) as conn:
        # A deliberately retained legacy row must not satisfy the current feed's gap
        # or enter a training dataset. The migration does not delete old data.
        extra = START+3*STEP
        conn.execute("""INSERT INTO candles
            (source,symbol,timeframe_minutes,candle_time,open,high,low,close)
            VALUES ('legacy_provider','USDCAD',5,%s,1.4,1.42,1.39,1.41)""", (extra,))
        assert conn.execute("SELECT count(*) FROM candles WHERE source='twelvedata'").fetchone() == (4,)
    result = audit(dsn, ["USD/CAD"], START, START+4*STEP)["pairs"][0]
    assert set(result) == {"symbol","twelvedata"}
    assert result["twelvedata"]["candles"] == 3
    assert result["twelvedata"]["missing_open_session_slots"] == 1
    assert store.missing_ranges("USD/CAD", START, START+4*STEP) == [(extra,START+4*STEP)]
    monkeypatch.setenv("DATABASE_URL", str(dsn))
    frame, _ = read_candles("USD/CAD", START+4*STEP)
    assert len(frame) == 3


def test_connection_fixture_repr_does_not_reveal_credentials():
    from _pytest._io.saferepr import saferepr
    dsn = RedactedDSN("user=fixture password=TEST_SECRET")
    assert "TEST_SECRET" not in repr(dsn)
    assert "TEST_SECRET" not in saferepr(dsn)


def test_shared_rolling_window_across_midnight_and_cooldown(dsn):
    now = [START-timedelta(seconds=1)]
    def sleep(seconds):
        now[0] += timedelta(seconds=seconds)
    live = PostgresBudget(dsn, per_minute=2, clock=lambda:now[0], sleep=sleep)
    history = PostgresBudget(dsn, per_minute=2, clock=lambda:now[0], sleep=sleep)
    live.reserve()
    now[0] = START
    history.reserve()
    history.reserve()
    assert now[0] == START+timedelta(seconds=59)
    until = history.cooldown_for(65)
    live.reserve()
    assert now[0] >= until
    with psycopg.connect(dsn) as conn:
        assert conn.execute("SELECT daily_used,blocked FROM twelve_data_budget").fetchone() == (3,False)


def test_rate_migration_preserves_existing_block(dsn):
    # Emulate the old schema state before the additive upgrade.
    with psycopg.connect(dsn) as conn:
        conn.execute("DELETE FROM twelve_data_rate_state")
        conn.execute("INSERT INTO twelve_data_budget VALUES (1,%s,%s,61,8,true)",(START.date(),START))
    migration = (Path(__file__).parents[1] / "sql" / "rate_limits.sql").read_text()
    with psycopg.connect(dsn,autocommit=True) as conn:
        conn.execute(migration)
        conn.execute(migration)
        assert conn.execute("SELECT daily_used,blocked FROM twelve_data_budget").fetchone() == (61,True)
        assert conn.execute("SELECT cooldown_until FROM twelve_data_rate_state").fetchone() == (START+timedelta(minutes=2),)
    now = [START]
    budget = PostgresBudget(dsn,clock=lambda:now[0])
    with pytest.raises(QuotaExceeded):
        budget.reserve()
    now[0] += timedelta(days=1)
    budget.reserve()
    with psycopg.connect(dsn) as conn:
        assert conn.execute("SELECT daily_used,blocked FROM twelve_data_budget").fetchone() == (1,False)


def test_historical_reservation_respects_live_priority(dsn):
    from quantintel.twelve_store import BackfillSchedule
    now = [START+timedelta(hours=7)]
    budget = PostgresBudget(dsn,clock=lambda:now[0],backfill_schedule=BackfillSchedule())
    with pytest.raises(QuotaExceeded) as exc:
        budget.reserve()
    assert exc.value.resume_at == START+timedelta(hours=18)
    with psycopg.connect(dsn) as conn:
        assert conn.execute("SELECT count(*) FROM twelve_data_budget").fetchone() == (0,)
    now[0] = START+timedelta(hours=18)
    budget.reserve()
    with psycopg.connect(dsn) as conn:
        assert conn.execute("SELECT daily_used FROM twelve_data_budget").fetchone() == (1,)


def test_live_prediction_cycle_idempotency_and_exact_settlement(dsn):
    from quantintel.live import record_cycle, settle_due, summary, latest, wait_payload
    slot = START+5*STEP
    published = slot+timedelta(seconds=60)
    expiry = slot+STEP
    result = {"symbol":"USD/CAD","source":"twelvedata","research_only":True,"status":"RESEARCH",
              "decision_at":slot.isoformat(),"entry_price_proxy":1.4,
              "policy":{"payout":.8,"edge":.03,"tie_return":0.},
              "horizons":[{"minutes":5,"decision":"UP","expiry_at":expiry.isoformat(),
                           "probabilities":{"DOWN":.2,"TIE":.05,"UP":.75}}]}
    assert record_cycle(dsn,"USD/CAD",slot,published,"a"*64,result)
    assert not record_cycle(dsn,"USD/CAD",slot,published,None,wait_payload("USD/CAD","late",published))
    assert settle_due(dsn,expiry)["settled"]==0
    # A different-source price cannot settle the forecast.
    with psycopg.connect(dsn) as conn:
        conn.execute("""INSERT INTO candles (source,symbol,timeframe_minutes,candle_time,open,high,low,close)
                        VALUES ('legacy','USDCAD',5,%s,1.4,1.5,1.3,1.5)""",(slot,))
    due = expiry+timedelta(seconds=15)
    assert settle_due(dsn,due)["pending_gaps"]==1
    PostgresStore(dsn).save("USD/CAD",Batch([Candle(slot,1.4,1.5,1.3,1.5)]),"historical",{})
    assert settle_due(dsn,due)["settled"]==1
    assert settle_due(dsn,due)["settled"]==0
    metrics = summary(dsn)["metrics"][0]
    assert metrics["forecasts"]==metrics["settled"]==metrics["directional_wins"]==1
    assert metrics["hypothetical_net_units"]==pytest.approx(.8)
    assert latest(dsn,["USD/CAD"])["predictions"][0]["result"]["status"]=="RESEARCH"


def test_wait_cycle_has_no_forecast_and_missing_data_is_explicit(dsn):
    from quantintel.live import record_cycle,summary,settle_due,wait_payload,GAP_GRACE
    slot = START+5*STEP
    published = slot+timedelta(seconds=60)
    assert record_cycle(dsn,"USD/CAD",slot,published,None,wait_payload("USD/CAD","no model",published))
    assert summary(dsn)["metrics"]==[]
    slot += STEP
    published += STEP
    expiry = slot+STEP
    result = {"symbol":"USD/CAD","source":"twelvedata","research_only":True,"status":"WAIT",
              "decision_at":slot.isoformat(),"entry_price_proxy":1.4,
              "policy":{"payout":.8,"edge":.03,"tie_return":0.},
              "horizons":[{"minutes":5,"decision":"WAIT","expiry_at":expiry.isoformat(),
                           "probabilities":{"DOWN":.33,"TIE":.34,"UP":.33}}]}
    assert record_cycle(dsn,"USD/CAD",slot,published,"a"*64,result)
    assert settle_due(dsn,expiry+GAP_GRACE)["missing_data"]==1
    metrics = summary(dsn)["metrics"][0]
    assert metrics["missing_data"]==1 and metrics["accuracy"] is None
    assert metrics["hypothetical_net_units"] is None


def test_dashboard_read_only_source_budget_and_quality(dsn, monkeypatch):
    """Use the actual collector schema and ensure dashboard reads only its source."""
    import pandas as pd
    pytest.importorskip("sklearn")
    from quantintel.dashboard import read_database

    now = START+3*STEP+timedelta(seconds=30)
    candles = [Candle(START+i*STEP,1.4,1.42,1.39,1.41) for i in range(4)]
    store = PostgresStore(dsn)
    store.save("USD/CAD",Batch(candles),"live",{"fresh":True,"ready_for_research":True})
    store.save("EUR/USD",Batch(candles),"live",{})
    with psycopg.connect(dsn) as conn:
        conn.execute("UPDATE twelve_data_quality SET observed_at=%s",(now,))
        conn.execute("""INSERT INTO candles VALUES ('other','USDCAD',5,%s,1,2,.5,1.5)""",(START,))
        conn.execute("INSERT INTO twelve_data_budget VALUES (1,%s,%s,7,2,false)",(now.date(),now.replace(second=0)))
        conn.execute("INSERT INTO twelve_data_rate_events(attempted_at) VALUES (%s),(%s)",(now,now-timedelta(seconds=65)))
        before = conn.execute("SELECT count(*) FROM candles").fetchone()
    monkeypatch.setenv("DATABASE_URL",dsn)
    frame,quality,budget=read_database("USD/CAD",pd.Timestamp(START),pd.Timestamp(now))
    assert len(frame)==3  # current unfinished candle excluded
    assert frame.close.tolist()==[1.41]*3
    assert quality[1]["ready_for_research"] is True
    assert budget["daily_used"]==7 and budget["rolling_used"]==1 and not budget["blocked"]
    with psycopg.connect(dsn) as conn:
        assert conn.execute("SELECT count(*) FROM candles").fetchone()==before
        assert conn.execute("SELECT daily_used FROM twelve_data_budget").fetchone()==(7,)

def test_continuous_insert_only_and_recovery_retry(dsn):
    from quantintel.continuous import ContinuousStore
    old=PostgresStore(dsn)
    old.save("USD/CAD",Batch([Candle(START,1.4,1.42,1.39,1.41),
                             Candle(START+STEP,1.4,1.42,1.39,1.41)]),"historical",{})
    store=ContinuousStore(dsn,START+STEP)
    changed=[Candle(START,1.5,1.52,1.49,1.51),Candle(START+STEP,1.5,1.52,1.49,1.51),
             Candle(START+3*STEP,1.4,1.42,1.39,1.41)]
    # An older revision never cures missing current history.
    from quantintel.twelve_data import quality_report
    q = quality_report(Batch(changed), now=START+4*STEP+timedelta(seconds=15))
    q["ready_for_research"] = False
    assert store.save("USD/CAD",Batch(changed),"live",q)==1
    with psycopg.connect(dsn) as conn:
        assert conn.execute("SELECT close FROM candles WHERE timeframe_minutes=5 ORDER BY candle_time").fetchall()==[(1.41,)]*3
        q=conn.execute("SELECT report FROM twelve_data_quality WHERE kind='live'").fetchone()[0]
        assert q["conflicting_existing_candles"]==2 and q["ready_for_research"] is False
        assert q["pre_cutoff_conflicting_existing_candles"]==1
        assert q["quality_gate_reason"]=="missing_slots"
    now=START+timedelta(hours=4)
    claim=store.claim_recovery("USD/CAD",START+4*STEP,now)
    assert claim[1:]==(START+2*STEP,START+3*STEP)
    store.finish_recovery(claim[0],"partial",0,now)
    assert store.claim_recovery("USD/CAD",START+4*STEP,now+STEP) is None
    assert store.claim_recovery("USD/CAD",START+4*STEP,now+timedelta(days=1)) is not None


def test_revision_aware_quality_persists_and_logs_identical_decisions(dsn, caplog):
    import json
    import logging
    from types import SimpleNamespace
    from quantintel.collect import poll_once
    from quantintel.continuous import ContinuousStore, QUALITY_POLICY

    old = PostgresStore(dsn)
    original = [Candle(START+i*STEP,1.4,1.42,1.39,1.41) for i in range(4)]
    old.save("USD/CAD",Batch(original[:3]),"historical",{})
    store = ContinuousStore(dsn,START+STEP)
    now = START+4*STEP+timedelta(seconds=15)
    changed = Candle(START+STEP,1.4,1.425,1.39,1.415)
    frozen_changed = Candle(START,1.4,1.43,1.39,1.415)
    batch = Batch([frozen_changed,changed,*original[2:]])
    client = SimpleNamespace(fetch=lambda _:batch, clock=lambda:now)

    def latest_report():
        with psycopg.connect(dsn) as conn:
            return conn.execute("SELECT report FROM twelve_data_quality WHERE kind='live' ORDER BY id DESC LIMIT 1").fetchone()[0]

    with caplog.at_level(logging.INFO):
        poll_once(client,store,["USD/CAD"],now)
    q = latest_report()
    assert q["fresh"] and q["ready_for_research"]
    assert q["quality_policy"] == QUALITY_POLICY
    assert q["quality_gate_reason"] == "prior_revisions_preserved"
    assert q["latest_candle_matches_stored"] is True
    assert q["conflicting_existing_candles"] == q["prior_conflicting_existing_candles"] == 2
    assert q["pre_cutoff_conflicting_existing_candles"] == 1
    detail = q["candle_revisions"][1]
    assert detail["candle_time"] == changed.timestamp.isoformat()
    assert detail["stored"]["close"] == 1.41 and detail["returned"]["close"] == 1.415
    assert detail["changed_fields"] == ["high","close"] and detail["scope"] == "prior"
    log = next(r.getMessage() for r in caplog.records if r.name=="quantintel.collect" and r.levelno==logging.INFO)
    assert json.loads(log.split(": ",1)[1]) == q

    # A conflict at the latest completed timestamp remains blocking even
    # when every other structural check is good.
    batch.candles[-1] = Candle(original[-1].timestamp,1.4,1.42,1.39,1.416)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        poll_once(client,store,["USD/CAD"],now)
    blocked = latest_report()
    assert blocked["fresh"] is True and blocked["ready_for_research"] is False
    assert blocked["latest_candle_matches_stored"] is False
    assert blocked["quality_gate_reason"] == "latest_candle_conflict"
    assert blocked["candle_revisions"][-1]["scope"] == "latest"
    log = next(r.getMessage() for r in caplog.records if r.name=="quantintel.collect" and r.levelno==logging.INFO)
    assert json.loads(log.split(": ",1)[1]) == blocked
    with psycopg.connect(dsn) as conn:
        values = conn.execute("SELECT candle_time,open,high,low,close FROM candles WHERE timeframe_minutes=5 ORDER BY candle_time").fetchall()
        assert [Candle(*v) for v in values] == original
        # No retroactive edits to prior reports or re-aggregations of the
        # protected 15-minute candle spanning the pre-cutoff boundary.
        assert conn.execute("SELECT report FROM twelve_data_quality WHERE kind='live' ORDER BY id LIMIT 1").fetchone()[0] == q
        assert conn.execute("SELECT high FROM candles WHERE timeframe_minutes=15 AND candle_time=%s",(START,)).fetchone()==(1.42,)


@pytest.mark.parametrize("mode,reason",[
    ("stale","stale"),("outside","outside_session"),("missing","missing_slots"),
    ("provider_error","provider_error"),("empty","no_completed_candle"),("pre_cutoff","before_cutoff"),
])
def test_revision_policy_does_not_override_other_quality_failures(dsn,mode,reason):
    from quantintel.continuous import ContinuousStore
    from quantintel.twelve_data import quality_report
    old = [Candle(START+i*STEP,1.4,1.42,1.39,1.41) for i in range(4)]
    PostgresStore(dsn).save("USD/CAD",Batch(old),"historical",{})
    changed = Candle(START+STEP,1.4,1.43,1.39,1.41)
    batch = Batch([old[0],changed,*old[2:]])
    now = START+4*STEP+timedelta(seconds=15)
    if mode=="stale":
        now += timedelta(minutes=5)
    elif mode=="outside":
        batch.outside_session = 1
    elif mode=="missing":
        batch.candles.pop(2)
    elif mode in ("empty","provider_error"):
        batch.candles.clear()
    elif mode=="pre_cutoff":
        batch.candles = [old[0]]
        now = START+STEP+timedelta(seconds=15)
    report = quality_report(batch,now=now)
    report["ready_for_research"] = bool(report["fresh"] and not report["missing_open_session_slots"] and not report["outside_session"] and batch.candles)
    if mode=="provider_error":
        report["error"] = "Provider rejected request"
    ContinuousStore(dsn,START+STEP).save("USD/CAD",batch,"live",report)
    assert report["ready_for_research"] is False
    assert report["quality_gate_reason"] == reason
    with psycopg.connect(dsn) as conn:
        assert conn.execute("SELECT report FROM twelve_data_quality WHERE kind='live'").fetchone()[0] == report


def test_revision_quality_transaction_rolls_back_and_consistent_poll_passes(dsn):
    from quantintel.continuous import ContinuousStore
    from quantintel.twelve_data import quality_report
    store=ContinuousStore(dsn,START)
    batch=Batch([Candle(START,1.4,1.42,1.39,1.41)])
    report=quality_report(batch,now=START+STEP+timedelta(seconds=15))
    report["ready_for_research"]=True
    original=dict(report)
    with psycopg.connect(dsn) as conn:
        conn.execute("ALTER TABLE twelve_data_quality ADD CONSTRAINT fail_test CHECK (report->>'quality_policy' IS DISTINCT FROM 'immutable-latest-v2')")
    with pytest.raises(psycopg.errors.CheckViolation):
        store.save("USD/CAD",batch,"live",report)
    assert report==original
    with psycopg.connect(dsn) as conn:
        assert conn.execute("SELECT count(*) FROM candles").fetchone()==(0,)
        assert conn.execute("SELECT count(*) FROM twelve_data_quality").fetchone()==(0,)
        conn.execute("ALTER TABLE twelve_data_quality DROP CONSTRAINT fail_test")
    assert store.save("USD/CAD",batch,"live",report)==1
    assert report["ready_for_research"] is True
    assert report["quality_gate_reason"]=="consistent"
    assert report["candle_revisions"]==[]


def test_prospective_publication_idempotence_and_maturity(dsn,monkeypatch,tmp_path):
    pytest.importorskip("sklearn")
    from quantintel import prospective as p, dashboard as d
    from test_prospective import snapshot,DECISION,NOW,END
    s=snapshot()
    run=tmp_path/"original"
    locks={}
    for task in ("persistence","breakout"):
        lock={"artifact_sha256":s["tasks"][task]["artifact_sha256"],
              "selection":{"task":task,"minutes":45},"forward_start":DECISION.isoformat(),
              "forward_end_exclusive":END.isoformat()}
        locks[task]=(lock,run)
        s["tasks"][task]["lock_sha256"]=p.lock_hash(lock)
    monkeypatch.setattr(d,"read_report",lambda *_:{})
    monkeypatch.setattr(d,"lock_specs",lambda *_:(locks,{}))
    monkeypatch.setattr(p,"database_now",lambda _:NOW.to_pydatetime())
    initial=Candle((DECISION-STEP).to_pydatetime(),1.4,1.41,1.39,1.4)
    from quantintel.continuous import ContinuousStore
    from quantintel.twelve_data import quality_report
    batch=Batch([initial])
    report=quality_report(batch,now=NOW.to_pydatetime())
    report["ready_for_research"]=True
    ContinuousStore(dsn,initial.timestamp).save("USD/CAD",batch,"live",report)
    assert report["ready_for_research"] is True
    with psycopg.connect(dsn) as conn:
        conn.execute("UPDATE twelve_data_quality SET observed_at=%s",(NOW.to_pydatetime(),))
    assert p.record_snapshot(dsn,s)["inserted"]==2
    assert p.record_snapshot(dsn,s)["inserted"]==0
    assert p.summary(dsn,"original","USD/CAD")["published"]==2
    with psycopg.connect(dsn) as conn:
        assert conn.execute("""SELECT q.report->>'quality_policy',count(*)
            FROM range_prospective_forecasts f JOIN twelve_data_quality q
            ON q.symbol=f.symbol AND q.kind='live' AND q.observed_at=f.quality_observed_at
            GROUP BY 1""").fetchall()==[("immutable-latest-v2",2)]
    with pytest.raises(ValueError,match="not mature"):p.settle(dsn,run,"USD/CAD")
    s["input_sha256"]="f"*64
    assert not p.record_snapshot(dsn,s)["accepted"]
    # Supply a fully observed future path only for the explicit mature test.
    future=[Candle((DECISION+i*STEP).to_pydatetime(),1.4,1.405,1.395,1.4) for i in range(12)]
    PostgresStore(dsn).save("USD/CAD",Batch(future),"historical",{})
    monkeypatch.setattr(p,"database_now",lambda _:END.to_pydatetime())
    assert p.settle(dsn,run,"USD/CAD")["settled"]==2
    assert p.settle(dsn,run,"USD/CAD")["settled"]==0
    report=p.summary(dsn,"original","USD/CAD")
    assert all(g["mature"] and g["resolved"]==1 for g in report["groups"])
    assert all(g["metrics"]["minimum_support_met"] is False for g in report["groups"])


def test_operations_observes_live_data_and_heartbeat_without_outcomes(dsn):
    from quantintel.operations import read_health, health_flags
    from quantintel.twelve_data import floor_time
    with psycopg.connect(dsn) as conn:
        now=conn.execute("SELECT clock_timestamp()").fetchone()[0]
        slot=floor_time(now)
        conn.execute("DROP TABLE range_prospective_outcomes")
        conn.execute("""INSERT INTO range_capture_state(run_id,symbol,observed_at,status,reason)
            VALUES ('original','USD/CAD',%s,'WAIT','No eligible event')""",(now,))
    PostgresStore(dsn).save("USD/CAD",Batch([Candle(slot-STEP,1.4,1.42,1.39,1.41)]),"live",
                            {"ready_for_research":True,"fresh":True})
    result=read_health(dsn,"original","USD/CAD")
    assert result["latest"]==slot
    assert result["capture"]["status"]=="WAIT"
    assert result["forecasts"]==[] and result["daily"]==0
    assert not health_flags(result,800)["recorder_stale"]
