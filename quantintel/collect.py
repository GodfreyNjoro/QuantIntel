"""Commands for historical backfill and five-minute forex polling."""
import argparse
import json
import logging
import os
import time
from datetime import datetime, timedelta

from quantintel.twelve_data import (
    SYMBOLS, STEP, UTC, Batch, ProviderError, QuotaExceeded, TwelveDataClient,
    floor_time, market_open, quality_report, utc_now,
)
from quantintel.twelve_store import PostgresBudget, PostgresStore

LOG = logging.getLogger(__name__)


def backfill(client, store, symbol, start, end):
    cursor = store.checkpoint(symbol, start, end)
    while cursor < end:
        # 14 calendar days contain at most 4,032 five-minute bars.
        boundary = min(cursor + timedelta(days=14), end)
        batch = client.fetch(symbol, start=cursor, end=boundary, outputsize=5000)
        report = quality_report(batch, cursor, boundary)
        if not batch.candles and report["missing_open_session_slots"]:
            raise ProviderError("No open-session candles; checkpoint retained")
        store.save(symbol, batch, "historical", report, (start, end, cursor, boundary))
        LOG.info("%s %s to %s: %s", symbol, cursor, boundary, json.dumps(report))
        cursor = boundary


def poll_once(client, store, symbols, now=None):
    now = now or utc_now()
    if not market_open(floor_time(now)-STEP):
        return
    for symbol in symbols:
        try:
            batch = client.fetch(symbol)
            report = quality_report(batch, now=client.clock())
            # Quality is informational; stale observations never become predictions.
            report["ready_for_research"] = bool(
                report["fresh"] and not report["missing_open_session_slots"]
                and not report["outside_session"] and batch.candles
            )
            store.save(symbol, batch, "live", report)
            LOG.info("%s: %s", symbol, json.dumps(report))
        except QuotaExceeded:
            raise
        except ProviderError as exc:
            LOG.warning("%s: %s", symbol, exc)
            store.save(symbol, Batch([]), "live",
                       {"fresh": False, "ready_for_research": False, "error": str(exc)})


def live_loop(client, store, symbols, start_hour=6, end_hour=18):
    if not 0 <= start_hour < end_hour <= 24:
        raise ValueError("UTC hours must be an increasing interval in 0..24")
    if len(symbols) * (end_hour-start_hour) * 12 > 800:
        raise ValueError("Polling schedule alone exceeds Basic plan daily quota")
    while True:
        now = utc_now()
        # Poll slightly after every candle boundary to allow publication.
        next_poll = floor_time(now) + timedelta(seconds=15)
        if next_poll <= now:
            next_poll += STEP
        time.sleep(max(0, (next_poll-utc_now()).total_seconds()))
        if start_hour <= utc_now().hour < end_hour:
            try:
                poll_once(client, store, symbols)
            except QuotaExceeded as exc:
                LOG.warning("%s; polling pauses until next UTC day", exc)
                tomorrow = (utc_now() + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
                time.sleep(max(0, (tomorrow-utc_now()).total_seconds()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    history = sub.add_parser("backfill")
    history.add_argument("--start", required=True, help="UTC date inclusive (YYYY-MM-DD)")
    history.add_argument("--end", required=True, help="UTC date exclusive (YYYY-MM-DD)")
    history.add_argument("--symbols", nargs="+", choices=SYMBOLS, default=list(SYMBOLS))
    live = sub.add_parser("live")
    live.add_argument("--symbols", nargs="+", choices=SYMBOLS, default=list(SYMBOLS))
    live.add_argument("--start-hour", type=int, default=6)
    live.add_argument("--end-hour", type=int, default=18)
    live.add_argument("--once", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        dsn = os.environ["DATABASE_URL"]
        budget = PostgresBudget(dsn, daily=int(os.getenv("TWELVE_DATA_DAILY_LIMIT", "800")),
                                per_minute=int(os.getenv("TWELVE_DATA_MINUTE_LIMIT", "8")))
        store = PostgresStore(dsn)
        client = TwelveDataClient(os.environ["TWELVE_DATA_API_KEY"], budget)
        symbols = list(dict.fromkeys(args.symbols))
        if args.command == "backfill":
            start, end = (datetime.strptime(v, "%Y-%m-%d").replace(tzinfo=UTC)
                          for v in (args.start, args.end))
            if not start < end <= floor_time(utc_now()):
                parser.error("Require start < end <= current UTC time")
            for symbol in symbols:
                backfill(client, store, symbol, start, end)
        elif args.once:
            poll_once(client, store, symbols)
        else:
            live_loop(client, store, symbols, args.start_hour, args.end_hour)
    except (KeyError, ProviderError, ValueError) as exc:
        parser.exit(1, f"Collection stopped: {exc}\n")


if __name__ == "__main__":
    main()
