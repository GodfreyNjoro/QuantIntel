import io
import json
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse

import pytest

from quantintel.collect import backfill, poll_once
from quantintel.twelve_data import (
    Batch, Candle, ProviderError, QuotaExceeded, STEP, TwelveDataClient,
    aggregate_candles, market_open, parse_response, quality_report,
)

UTC = timezone.utc
START = datetime(2025, 12, 1, tzinfo=UTC)
NOW = START + timedelta(hours=5)


def raw(stamp, **changes):
    return dict(datetime=stamp.strftime("%Y-%m-%d %H:%M:%S"),
                open="1.4", high="1.5", low="1.3", close="1.45") | changes


def response(*values):
    return {"meta": {"symbol": "USD/CAD", "interval": "5min"},
            "status": "ok", "values": list(values)}


class Budget:
    count = 0
    blocked = False

    def reserve(self):
        self.count += 1

    def block_today(self):
        self.blocked = True


def test_validation_and_sorting():
    batch = parse_response(response(raw(START+STEP), raw(START), raw(START)), "USD/CAD", NOW)
    assert [c.timestamp for c in batch.candles] == [START, START+STEP]
    assert batch.duplicates == 1
    assert batch.candles[0].timestamp.tzinfo == UTC


@pytest.mark.parametrize("item", [
    raw(START, high="1.2"), raw(START, close="nan"),
    raw(START+timedelta(minutes=1)), raw(NOW+STEP), raw(START, low="0"),
])
def test_invalid_bar_rejected(item):
    with pytest.raises(ProviderError):
        parse_response(response(item), "USD/CAD", NOW)


def test_open_candle_not_ingested():
    now = START + timedelta(minutes=7)
    batch = parse_response(response(raw(START), raw(START+STEP)), "USD/CAD", now)
    assert len(batch.candles) == 1
    assert batch.incomplete == 1


def test_duplicate_conflict():
    with pytest.raises(ProviderError):
        parse_response(response(raw(START), raw(START, close="1.41")), "USD/CAD", NOW)


def test_weekend_and_dst():
    assert not market_open(datetime(2025, 12, 6, 10, tzinfo=UTC))
    assert market_open(datetime(2025, 12, 7, 22, tzinfo=UTC))
    assert not market_open(datetime(2025, 7, 6, 20, tzinfo=UTC))
    assert market_open(datetime(2025, 7, 6, 21, tzinfo=UTC))
    saturday = datetime(2025, 11, 29, 10, tzinfo=UTC)
    batch = parse_response(response(raw(saturday), raw(START)), "USD/CAD", NOW)
    assert batch.outside_session == 1 and len(batch.candles) == 1


def test_gap_and_age():
    batch = parse_response(response(raw(START), raw(START+2*STEP)), "USD/CAD", NOW)
    assert quality_report(batch, START, START+4*STEP)["missing_open_session_slots"] == 2
    assert not quality_report(batch, now=NOW)["fresh"]
    assert quality_report(batch, now=START+3*STEP+timedelta(seconds=20))["fresh"]


def test_complete_aggregation_only():
    rows = [Candle(START+i*STEP, 1+i, 2+i, .5+i, 1.5+i) for i in range(12)]
    assert aggregate_candles(rows, 60) == [Candle(START, 1, 13, .5, 12.5)]
    assert not aggregate_candles(rows[:-1], 60)
    assert len(aggregate_candles(rows[:3]+rows[4:], 15)) == 3


def test_request_explicit_utc_and_secret_header():
    budget = Budget()
    def request(req, timeout):
        params = parse_qs(urlparse(req.full_url).query)
        assert req.get_header("Authorization") == "apikey test-secret"
        assert "test-secret" not in req.full_url
        assert params["timezone"] == ["UTC"]
        assert params["end_date"] == ["2025-12-01 00:05:00"]
        assert params["start_date"] == ["2025-12-01 00:00:00"]
        return io.BytesIO(json.dumps(response(raw(START))).encode())
    client = TwelveDataClient("test-secret", budget, request=request, clock=lambda: NOW)
    assert len(client.fetch("USD/CAD", start=START, end=START+2*STEP).candles) == 1
    assert budget.count == 1


def test_retry_budget_counts_every_attempt():
    budget = Budget()
    def request(req, timeout):
        if budget.count < 3:
            raise URLError("connection")
        return io.BytesIO(json.dumps(response(raw(START))).encode())
    client = TwelveDataClient("secret", budget, request=request, clock=lambda: NOW, sleep=lambda _: None)
    assert client.fetch("USD/CAD").candles
    assert budget.count == 3


@pytest.mark.parametrize("http", [False, True])
def test_quota_stops_without_retry(http):
    budget = Budget()
    def request(req, timeout):
        if http:
            raise HTTPError(req.full_url, 429, "limit", {}, None)
        return io.BytesIO(b'{"status":"error","code":429}')
    client = TwelveDataClient("secret", budget, request=request, clock=lambda: NOW)
    with pytest.raises(QuotaExceeded):
        client.fetch("USD/CAD")
    assert budget.count == 1 and budget.blocked


def test_wrong_symbol_or_date():
    with pytest.raises(ProviderError):
        parse_response(response(raw(START)), "EUR/USD", NOW)
    with pytest.raises(ProviderError):
        parse_response(response(raw(START)), "USD/CAD", NOW, START+STEP, NOW)


class Store:
    def __init__(self, progress):
        self.progress = progress
        self.saved = []
    def checkpoint(self, symbol, start, end):
        return self.progress
    def save(self, symbol, batch, kind, report, checkpoint=None):
        self.saved.append((symbol, batch, kind, report, checkpoint))
        if checkpoint:
            self.progress = checkpoint[-1]


def test_restart_resumes_and_limits_page_size():
    end = START + timedelta(days=35)
    store = Store(START+timedelta(days=14))
    class Client:
        def fetch(self, symbol, start, end, outputsize):
            assert end-start <= timedelta(days=14)
            assert outputsize == 5000
            stamp = start
            while not market_open(stamp):
                stamp += STEP
            return Batch([Candle(stamp, 1, 2, .5, 1)])
    backfill(Client(), store, "USD/CAD", START, end)
    assert len(store.saved) == 2 and store.progress == end
    assert store.saved[0][-1][2] == START+timedelta(days=14)


def test_empty_history_does_not_advance():
    store = Store(START)
    class Client:
        def fetch(self, *args, **kwargs):
            return Batch([])
    with pytest.raises(ProviderError):
        backfill(Client(), store, "USD/CAD", START, START+timedelta(days=1))
    assert store.progress == START


def test_poll_records_stale_status():
    store = Store(START)
    class Client:
        def fetch(self, *args):
            return Batch([Candle(START, 1, 2, .5, 1)])
        def clock(self):
            return NOW
    poll_once(Client(), store, ["USD/CAD"], NOW)
    assert not store.saved[0][3]["ready_for_research"]
