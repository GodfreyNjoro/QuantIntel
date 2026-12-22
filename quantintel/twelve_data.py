"""Twelve Data forex ingestion. All candle timestamps represent UTC opens."""
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import pandas as pd

UTC = timezone.utc
STEP = timedelta(minutes=5)
SYMBOLS = ("EUR/USD", "USD/CAD", "USD/CHF", "GBP/USD", "USD/JPY")
TIMEFRAMES = (15, 30, 60, 240)
PRICE_COLUMNS = ["open", "high", "low", "close"]
ENDPOINT = "https://api.twelvedata.com/time_series"


class ProviderError(RuntimeError):
    """Safe error message: never includes a request URL or API credentials."""


class QuotaExceeded(ProviderError):
    pass


def utc_now():
    return datetime.now(UTC)


def floor_time(value, minutes=5):
    value = value.astimezone(UTC)
    return value.replace(minute=value.minute - value.minute % minutes,
                         second=0, microsecond=0) if minutes <= 60 else (
        value.replace(hour=value.hour - value.hour % (minutes // 60),
                      minute=0, second=0, microsecond=0)
    )


def market_open(value):
    """Conventional FX week (NY Sunday 17:00 to Friday 17:00).

    This is a screening assumption, not a provider-specific holiday calendar.
    """
    local = value.astimezone(ZoneInfo("America/New_York"))
    day, hour = local.weekday(), local.hour
    return day < 4 or (day == 4 and hour < 17) or (day == 6 and hour >= 17)


def parse_time(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    # The request explicitly sets timezone=UTC.
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    return stamp.astimezone(UTC)


@dataclass(frozen=True)
class Candle:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float


@dataclass
class Batch:
    candles: list
    duplicates: int = 0
    incomplete: int = 0
    outside_session: int = 0


def parse_response(payload, symbol, now, start=None, end=None):
    if payload.get("status") != "ok":
        code = str(payload.get("code", ""))
        if code == "429":
            raise QuotaExceeded("Provider credit limit reached")
        raise ProviderError("Provider rejected request" + (f" (HTTP {code})" if code.isdigit() else ""))
    meta = payload.get("meta", {})
    if meta.get("symbol") != symbol or meta.get("interval") != "5min":
        raise ProviderError("Unexpected instrument or timeframe")
    values = payload.get("values")
    if not isinstance(values, list):
        raise ProviderError("Missing candle array")
    if len(values) > 5000:
        raise ProviderError("Oversized candle response")
    batch = Batch([])
    seen = {}
    try:
        for item in values:
            stamp = parse_time(item["datetime"])
            prices = [float(item[key]) for key in PRICE_COLUMNS]
            if stamp != floor_time(stamp) or stamp > now:
                raise ValueError("Off-grid or future timestamp")
            op, hi, lo, cl = prices
            if not all(math.isfinite(x) and x > 0 for x in prices) or hi < max(prices) or lo > min(prices):
                raise ValueError("Invalid OHLC")
            if (start is not None and stamp < start) or (end is not None and stamp >= end):
                raise ValueError("Candle outside requested window")
            if stamp + STEP > now:
                batch.incomplete += 1
                continue
            candle = Candle(stamp, *prices)
            if stamp in seen:
                if seen[stamp] != candle:
                    raise ValueError("Conflicting duplicate timestamp")
                batch.duplicates += 1
                continue
            seen[stamp] = candle
            if not market_open(stamp):
                batch.outside_session += 1
                continue
            batch.candles.append(candle)
    except (KeyError, TypeError, ValueError, OverflowError):
        raise ProviderError("Invalid candle data; batch rejected") from None
    batch.candles.sort(key=lambda c: c.timestamp)
    return batch


def quality_report(batch, start=None, end=None, now=None):
    times = {c.timestamp for c in batch.candles}
    first = min(times) if times else None
    last = max(times) if times else None
    cursor = start if start is not None else first
    boundary = end if end is not None else (last + STEP if last else None)
    missing = 0
    while cursor is not None and boundary is not None and cursor < boundary:
        if market_open(cursor) and cursor not in times:
            missing += 1
        cursor += STEP
    age = (now - last - STEP).total_seconds() if now and last else None
    return {
        "candles": len(times), "duplicates": batch.duplicates,
        "incomplete": batch.incomplete, "outside_session": batch.outside_session,
        "missing_open_session_slots": missing,
        "first": first.isoformat() if first else None,
        "last": last.isoformat() if last else None,
        "latest_close_age_seconds": age,
        "fresh": age is not None and 0 <= age <= 120,
    }


def aggregate_candles(candles, minutes):
    """Only produce full, contiguous higher-timeframe bars."""
    if minutes not in TIMEFRAMES:
        raise ValueError("Unsupported timeframe")
    groups = {}
    for candle in candles:
        groups.setdefault(floor_time(candle.timestamp, minutes), []).append(candle)
    result = []
    for start, rows in sorted(groups.items()):
        rows.sort(key=lambda c: c.timestamp)
        if [c.timestamp for c in rows] != [
            start + i * STEP for i in range(minutes // 5)
        ]:
            continue
        result.append(Candle(start, rows[0].open, max(c.high for c in rows),
                             min(c.low for c in rows), rows[-1].close))
    return result


class TwelveDataClient:
    def __init__(self, token, budget, request=urlopen, clock=utc_now, sleep=time.sleep):
        if not token or not token.strip():
            raise ValueError("Set TWELVE_DATA_API_KEY in the environment")
        self.token, self.budget, self.request = token, budget, request
        self.clock, self.sleep = clock, sleep

    def fetch(self, symbol, *, start=None, end=None, outputsize=24):
        if symbol not in SYMBOLS or not 1 <= outputsize <= 5000:
            raise ValueError("Invalid symbol or output size")
        params = {"symbol": symbol, "interval": "5min", "timezone": "UTC",
                  "outputsize": outputsize}
        if (start is None) != (end is None):
            raise ValueError("Both historical bounds must be specified")
        if start is not None:
            if (start.tzinfo is None or end.tzinfo is None or start != floor_time(start)
                    or end != floor_time(end) or not start < end
                    or end > floor_time(self.clock()) or end-start > 5000*STEP):
                raise ValueError("Invalid historical window")
            params.update(start_date=start.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S"),
                          end_date=(end-STEP).astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S"))
        req = Request(ENDPOINT + "?" + urlencode(params),
                      headers={"Authorization": "apikey " + self.token})
        for attempt in range(3):
            self.budget.reserve()
            try:
                with self.request(req, timeout=30) as response:
                    payload = json.load(response)
                if not isinstance(payload, dict):
                    raise ProviderError("Unexpected response format")
                return parse_response(payload, symbol, self.clock(), start, end)
            except QuotaExceeded:
                self.budget.block_today()
                raise
            except HTTPError as exc:
                if exc.code == 429:
                    self.budget.block_today()
                    raise QuotaExceeded("Provider credit limit reached") from None
                if exc.code < 500:
                    raise ProviderError(f"HTTP {exc.code}; check account and permissions") from None
            except (URLError, TimeoutError, json.JSONDecodeError):
                pass
            if attempt < 2:
                self.sleep(2 ** attempt)
        raise ProviderError("Provider connection failed after three attempts")


def frame_from_candles(candles):
    return pd.DataFrame(
        [(c.timestamp, c.open, c.high, c.low, c.close) for c in candles],
        columns=["timestamp", *PRICE_COLUMNS],
    )
