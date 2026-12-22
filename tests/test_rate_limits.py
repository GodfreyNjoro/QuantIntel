"""Rate-limit and repair regressions using synthetic timelines/provider replies."""
import io
import json
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError

import pytest

from quantintel.collect import plan_repairs, repair_history, run_history, poll_once
from quantintel.twelve_data import (
    Batch, Candle, MinuteQuotaExceeded, QuotaExceeded, STEP, TwelveDataClient,
    gap_ranges, quota_error, retry_after_seconds,
)
from quantintel.twelve_store import BackfillSchedule, reservation_delay

UTC = timezone.utc
START = datetime(2025, 12, 1, tzinfo=UTC)
NOW = START+timedelta(hours=12)


class Budget:
    def __init__(self):
        self.count = 0
        self.blocked = False
        self.cooldowns = []

    def reserve(self):
        self.count += 1

    def block_today(self):
        self.blocked = True

    def cooldown_for(self, seconds):
        self.cooldowns.append(seconds)
        return NOW+timedelta(seconds=seconds)


def ok():
    return io.BytesIO(json.dumps({"status":"ok","meta":{"symbol":"USD/CAD","interval":"5min"},
        "values":[{"datetime":START.strftime("%Y-%m-%d %H:%M:%S"),"open":"1.4",
                   "high":"1.42","low":"1.39","close":"1.41"}]}).encode())


@pytest.mark.parametrize("message", ["out of API credits for the current minute", "per-minute limit exceeded", "minute quota exceeded"])
def test_explicit_minute_classification(message):
    assert isinstance(quota_error(message, NOW), MinuteQuotaExceeded)


@pytest.mark.parametrize("message", ["rate limit exceeded", None, "daily credit limit exceeded",
                                    "daily limit exceeded; per-minute plan is 8"])
def test_daily_and_unspecified_remain_day_blocks(message):
    error = quota_error(message, NOW)
    assert isinstance(error, QuotaExceeded)
    assert not isinstance(error, MinuteQuotaExceeded)
    assert error.resume_at == START+timedelta(days=1)


def test_retry_after_handled_without_secret_output():
    assert retry_after_seconds("90", NOW) == 90
    assert retry_after_seconds("10", NOW) == 65
    assert retry_after_seconds("not a header", NOW) == 65
    assert retry_after_seconds("Mon, 01 Dec 2025 12:02:00 GMT", NOW) == 120


@pytest.mark.parametrize("http", [False, True])
def test_history_retries_confirmed_minute_only(http):
    budget = Budget()
    def request(req, timeout):
        if budget.count == 1:
            body = b'{"status":"error","code":429,"message":"out of credits for the current minute; SECRET"}'
            if http:
                raise HTTPError(req.full_url, 429, "SECRET", {"Retry-After":"90"}, io.BytesIO(body))
            return io.BytesIO(body)
        return ok()
    client = TwelveDataClient("secret", budget, request=request, clock=lambda: NOW)
    assert client.fetch("USD/CAD", start=START, end=START+STEP).candles
    assert budget.count == 2 and not budget.blocked
    assert budget.cooldowns == ([90] if http else [65])


def test_live_minute_error_skips_retry_and_does_not_block_day():
    budget = Budget()
    client = TwelveDataClient("secret", budget,
        request=lambda *_args, **_kw: io.BytesIO(b'{"status":"error","code":429,"message":"current minute SECRET"}'),
        clock=lambda: NOW)
    with pytest.raises(MinuteQuotaExceeded) as exc:
        client.fetch("USD/CAD")
    assert "SECRET" not in str(exc.value)
    assert budget.count == 1 and budget.cooldowns == [65] and not budget.blocked


def test_repeated_minute_rejection_is_bounded():
    budget = Budget()
    client = TwelveDataClient("secret", budget,
        request=lambda *_args, **_kw: io.BytesIO(b'{"status":"error","code":429,"message":"current minute"}'),
        clock=lambda: NOW)
    with pytest.raises(MinuteQuotaExceeded):
        client.fetch("USD/CAD", start=START, end=START+STEP)
    assert budget.count == 3 and budget.cooldowns == [65]*3


def test_rolling_window_crosses_clock_minute_and_midnight():
    now = START+timedelta(seconds=1)
    times = [now-timedelta(seconds=s) for s in (10, 9, 8, 7)]
    # All prior attempts are in the previous UTC day; none may be ignored.
    assert reservation_delay(now, times, 4) == 50
    assert reservation_delay(now+timedelta(seconds=50), times, 4) == 0
    assert reservation_delay(now, times, 2) == 52


def test_pacing_and_shared_cooldown():
    assert reservation_delay(NOW, [NOW-timedelta(seconds=3)], 4, spacing=16) == 13
    assert reservation_delay(NOW, [], 8, cooldown_until=NOW+timedelta(seconds=40)) == 40
    assert reservation_delay(NOW, [], 4) == 0


def test_live_priority_before_during_after():
    schedule = BackfillSchedule()
    assert schedule.allowance(START, 800) == (80, START+timedelta(hours=18))
    with pytest.raises(QuotaExceeded) as exc:
        schedule.allowance(NOW, 800)
    assert exc.value.resume_at == START+timedelta(hours=18)
    assert schedule.allowance(START+timedelta(hours=18), 800)[0] == 800
    assert schedule.allowance(START, 700)[0] == 0


def test_resume_after_quota_without_restarting_completed_chunks():
    now = [NOW]
    end = START+timedelta(days=28)
    class Store:
        progress = START
        def checkpoint(self, *args):
            return self.progress
        def save(self, symbol, batch, kind, report, checkpoint):
            self.progress = checkpoint[-1]
    store = Store()
    seen = []
    class Client:
        def fetch(self, symbol, start, end, outputsize):
            seen.append(start)
            if len(seen) == 2:
                raise QuotaExceeded("test pause", now[0]+timedelta(seconds=10))
            return Batch([Candle(start, 1, 2, .5, 1)])
    def sleep(seconds):
        now[0] += timedelta(seconds=seconds)
    run_history(Client(), store, "USD/CAD", START, end, True, clock=lambda:now[0], sleep=sleep)
    assert seen == [START, START+timedelta(days=14), START+timedelta(days=14)]
    assert store.progress == end


def test_gap_plan_excludes_weekends_and_caps_windows():
    friday = datetime(2025,12,5,21,55,tzinfo=UTC)
    sunday = datetime(2025,12,7,22,tzinfo=UTC)
    # Friday preceding close plus Sunday opening; weekend is not a gap.
    assert list(gap_ranges([friday], friday, sunday+STEP)) == [(sunday,sunday+STEP)]
    class Store:
        def missing_ranges(self,*args):
            return [(START, START+STEP),(START+3*STEP,START+4*STEP)]
    windows,count = plan_repairs(Store(),"USD/CAD",START,START+5*STEP,1)
    assert count == 2 and windows == [(START,START+STEP)]


def test_repair_does_not_change_checkpoint():
    class Store:
        saved = []
        def save(self,*args):
            self.saved.append(args)
    class Client:
        def fetch(self,symbol,start,end,outputsize):
            assert outputsize == 1
            return Batch([Candle(start,1,2,.5,1)])
    store = Store()
    repair_history(Client(),store,"USD/CAD",[(START,START+STEP)])
    assert store.saved[0][2] == "historical" and len(store.saved[0]) == 4


def test_ambiguous_http_with_retry_header_does_not_bypass_daily_block():
    budget = Budget()
    def request(req, timeout):
        raise HTTPError(req.full_url, 429, "SECRET", {"Retry-After":"30"},
                        io.BytesIO(b'{"status":"error","code":429,"message":"credit limit reached"}'))
    client = TwelveDataClient("secret",budget,request=request, clock=lambda:NOW)
    with pytest.raises(QuotaExceeded) as exc:
        client.fetch("USD/CAD",start=START,end=START+STEP)
    assert not isinstance(exc.value,MinuteQuotaExceeded)
    assert budget.blocked and budget.count == 1 and not budget.cooldowns


def test_poll_records_confirmed_minute_error_as_not_ready():
    class Client:
        def fetch(self,*args):
            raise MinuteQuotaExceeded()
    class Store:
        saved = []
        def save(self,*args):
            self.saved.append(args)
    store = Store()
    with pytest.raises(MinuteQuotaExceeded):
        poll_once(Client(),store,["USD/CAD"],NOW)
    assert store.saved[0][2] == "live"
    assert not store.saved[0][3]["ready_for_research"]


def test_retry_exhaustion_does_not_wait_indefinitely():
    class Store:
        def checkpoint(self,*args):
            return START
    class Client:
        def fetch(self,*args,**kwargs):
            raise MinuteQuotaExceeded()
    def fail_sleep(_):
        pytest.fail("Repeated minute rejection should stop and retain checkpoint")
    with pytest.raises(MinuteQuotaExceeded):
        run_history(Client(),Store(),"USD/CAD",START,START+STEP,True,sleep=fail_sleep)
