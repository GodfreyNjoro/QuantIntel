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
            conn.execute((Path(__file__).parents[1] / "sql" / "rate_limits.sql").read_text())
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
