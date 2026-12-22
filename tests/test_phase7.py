from datetime import datetime, timedelta, timezone
import sys

import pytest

from quantintel.phase7 import coverage, credit_plan, fetch_history, window
from quantintel.twelve_data import Candle

UTC = timezone.utc
START = datetime(2026, 1, 5, tzinfo=UTC)
END = START + timedelta(days=1)
ROW = [1.4, 1.41, 1.39, 1.405]


def test_credit_plan_reserves_live_budget():
    report = credit_plan(START, START + timedelta(days=28), 5, historical_pairs=1)
    assert report["scheduled_live_credits_per_full_day"] == 720
    assert report["remaining_before_retries_or_external_usage"] == 80
    assert report["historical_requests_before_retries"] == 2
    assert report["minimum_full_days_at_residual_capacity"] == 1
    over = credit_plan(START, END, 5, 0, 24)
    assert not over["schedule_within_limit"]
    assert over["minimum_full_days_at_residual_capacity"] is None


def test_window_rejects_future_and_reversed_dates():
    with pytest.raises(ValueError):
        window("2026-01-05", "2026-01-06", START)
    with pytest.raises(ValueError):
        window("2026-01-06", "2026-01-05", END)


def test_coverage_does_not_fill_missing_candles():
    c = Candle(START, *ROW)
    report = coverage([c], START, START + timedelta(minutes=15))
    assert report["candles"] == 1
    assert report["missing_open_session_slots"] == 2
    assert report["coverage_fraction"] == pytest.approx(1/3)


def test_empty_readiness_has_no_fake_observations():
    report = coverage([], START, END, features=True)
    assert report["ready_feature_rows"] == 0
    assert report["complete_common_label_rows"] == 0


def test_audit_query_fixes_market_source():
    class Cursor:
        def execute(self, query, params):
            assert "source='twelvedata'" in query
            assert params == ("USDCAD", START, END)
        def fetchall(self):
            return [(START,*ROW)]
    assert fetch_history(Cursor(),"USD/CAD",START,END) == [Candle(START,*ROW)]


@pytest.mark.parametrize("module,args", [
    ("quantintel.ftt", ["train","--symbol","USD/CAD","--csv","market.csv"]),
    ("quantintel.ftt", ["predict","--symbol","USD/CAD","--bundle","model.joblib","--csv","market.csv"]),
    ("quantintel.backtest", ["run","--symbols","USD/CAD","--csv","market.csv"]),
    ("quantintel.backtest", ["drift","--symbol","USD/CAD","--reference","ref.json","--since","2026-01-01T00:00:00Z","--csv","market.csv"]),
])
def test_model_cli_rejects_unverified_csv(module,args,monkeypatch):
    import importlib
    monkeypatch.setattr(sys,"argv",[module,*args])
    with pytest.raises(SystemExit) as exc:
        importlib.import_module(module).main()
    assert exc.value.code == 2


@pytest.mark.parametrize("module", ["quantintel.download","quantintel.ingest"])
def test_legacy_market_writers_retired(module):
    import importlib
    with pytest.raises(SystemExit,match="Twelve Data"):
        importlib.import_module(module).main()


def test_model_reader_uses_fixed_source(monkeypatch):
    from quantintel import ftt

    class Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute(self, query, params):
            assert "source=%s" in query and params == ("twelvedata","USDCAD",END)

        def fetchall(self):
            return [(START,*ROW)]

    class Conn(Cursor):
        def cursor(self):
            return Cursor()

        def execute(self, query):
            assert "READ ONLY" in query

    monkeypatch.setenv("DATABASE_URL", "test-dsn")
    monkeypatch.setattr(ftt.psycopg,"connect",lambda _: Conn())
    frame, quality = ftt.read_candles("USD/CAD",END)
    assert len(frame) == 1 and quality is None


def test_legacy_csv_model_bundle_is_refused(monkeypatch,capsys):
    from quantintel import ftt
    monkeypatch.setattr(sys,"argv",["ftt","predict","--symbol","USD/CAD","--bundle","old.joblib"])
    monkeypatch.setattr(ftt,"read_candles",lambda *a,**kw:(None,None))
    monkeypatch.setattr(ftt.joblib,"load",lambda _: {"symbol":"USD/CAD","report":{"input":"user_supplied_csv"}})
    with pytest.raises(SystemExit) as exc:
        ftt.main()
    assert exc.value.code == 1
    assert "database provenance" in capsys.readouterr().err
