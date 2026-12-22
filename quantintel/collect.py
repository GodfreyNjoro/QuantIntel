"""Commands for historical backfill and five-minute forex polling."""
import argparse
import json
import logging
import os
import time
from datetime import datetime, timedelta

from quantintel.twelve_data import (
    SYMBOLS, STEP, UTC, Batch, MinuteQuotaExceeded, ProviderError, QuotaExceeded, TwelveDataClient,
    floor_time, market_open, next_utc_day, quality_report, utc_now,
)
from quantintel.twelve_store import BackfillSchedule, PostgresBudget, PostgresStore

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
        except MinuteQuotaExceeded as exc:
            LOG.warning("%s: %s; retry next scheduled cycle", symbol, exc)
            store.save(symbol, Batch([]), "live",
                       {"fresh": False, "ready_for_research": False, "error": str(exc)})
            raise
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
            except MinuteQuotaExceeded as exc:
                LOG.warning("%s; polling resumes next scheduled cycle subject to shared cooldown", exc)
            except QuotaExceeded as exc:
                resume_at = exc.resume_at or next_utc_day(utc_now())
                LOG.warning("%s; polling paused until %s", exc, resume_at)
                time.sleep(max(0, (resume_at-utc_now()).total_seconds()))


def run_history(client, store, symbol, start, end, wait_for_budget=False,
                clock=utc_now, sleep=time.sleep):
    """Resume the exact checkpoint following a controlled quota/window pause."""
    while True:
        try:
            backfill(client, store, symbol, start, end)
            return
        except MinuteQuotaExceeded:
            # Repeated confirmed minute rejections already exhausted the bounded
            # in-fetch retries; stop and leave the checkpoint for inspection.
            raise
        except QuotaExceeded as exc:
            if not wait_for_budget:
                raise
            resume_at = exc.resume_at or next_utc_day(clock())
            LOG.warning("%s; checkpoint retained, resuming at %s", exc, resume_at)
            sleep(max(1, (resume_at-clock()).total_seconds()+1))


def plan_repairs(store, symbol, start, end, max_windows=3):
    if not 1 <= max_windows <= 20:
        raise ValueError("Repair request window limit must be between 1 and 20")
    ranges = store.missing_ranges(symbol, start, end)
    windows = []
    for left, right in ranges:
        while left < right:
            if len(windows) >= max_windows:
                return windows, len(ranges)
            boundary = min(right, left+timedelta(days=14))
            windows.append((left, boundary))
            left = boundary
    return windows, len(ranges)


def repair_history(client, store, symbol, windows):
    """Refetch only the planned open-session gaps, without resetting checkpoints."""
    for left, right in windows:
        batch = client.fetch(symbol, start=left, end=right,
                             outputsize=int((right-left)/STEP))
        report = quality_report(batch, left, right)
        store.save(symbol, batch, "historical", report)
        LOG.info("%s repair %s to %s: %s", symbol, left, right, json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    history = sub.add_parser("backfill")
    history.add_argument("--start", required=True, help="UTC date inclusive (YYYY-MM-DD)")
    history.add_argument("--end", required=True, help="UTC date exclusive (YYYY-MM-DD)")
    history.add_argument("--wait-for-budget", action="store_true",
                         help="Wait for deferred collection window or quota reset, then resume")
    history.add_argument("--allow-during-live", action="store_true",
                         help="Only use if live collection is deliberately stopped; still enforces quotas")
    history.add_argument("--symbols", nargs="+", choices=SYMBOLS, default=list(SYMBOLS))
    repair = sub.add_parser("repair", help="Plan or explicitly refetch bounded missing ranges")
    repair.add_argument("--symbol", choices=SYMBOLS, required=True)
    repair.add_argument("--start", required=True)
    repair.add_argument("--end", required=True)
    repair.add_argument("--max-windows", type=int, default=3)
    repair.add_argument("--commit", action="store_true", help="Consume API credits; default plans only")
    repair.add_argument("--allow-during-live", action="store_true",
                        help="Only use if live collection is deliberately stopped")
    live = sub.add_parser("live")
    live.add_argument("--symbols", nargs="+", choices=SYMBOLS, default=list(SYMBOLS))
    live.add_argument("--start-hour", type=int, default=int(os.getenv("TWELVE_DATA_LIVE_START_HOUR", "6")))
    live.add_argument("--end-hour", type=int, default=int(os.getenv("TWELVE_DATA_LIVE_END_HOUR", "18")))
    live.add_argument("--once", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        dsn = os.environ["DATABASE_URL"]
        daily = int(os.getenv("TWELVE_DATA_DAILY_LIMIT", "800"))
        per_minute = int(os.getenv("TWELVE_DATA_MINUTE_LIMIT", "8"))
        if args.command in ("backfill", "repair"):
            schedule = None if args.allow_during_live else BackfillSchedule(
                int(os.getenv("TWELVE_DATA_LIVE_START_HOUR", "6")),
                int(os.getenv("TWELVE_DATA_LIVE_END_HOUR", "18")),
                int(os.getenv("TWELVE_DATA_LIVE_PAIRS", "5")))
            if not 1 <= per_minute <= 8:
                raise ValueError("Minute limit must be between 1 and 8")
            budget = PostgresBudget(dsn, daily=daily, per_minute=min(4, per_minute),
                                    spacing=16, backfill_schedule=schedule)
        else:
            budget = PostgresBudget(dsn, daily=daily, per_minute=per_minute, interrupt_on_cooldown=True)
        store = PostgresStore(dsn)
        if args.command == "repair":
            start, end = (datetime.strptime(v, "%Y-%m-%d").replace(tzinfo=UTC)
                          for v in (args.start, args.end))
            if not start < end <= floor_time(utc_now()):
                parser.error("Require start < end <= current UTC time")
            windows, total = plan_repairs(store, args.symbol, start, end, args.max_windows)
            print(json.dumps({"symbol": args.symbol, "total_gap_ranges": total,
                              "planned_windows": [{"start": a.isoformat(), "end": b.isoformat()}
                                                  for a, b in windows],
                              "dry_run": not args.commit,
                              "note": "Conventional FX gaps can be holidays; review before committing."},
                             indent=2))
            if args.commit:
                client = TwelveDataClient(os.environ["TWELVE_DATA_API_KEY"], budget)
                repair_history(client, store, args.symbol, windows)
            return
        client = TwelveDataClient(os.environ["TWELVE_DATA_API_KEY"], budget)
        symbols = list(dict.fromkeys(args.symbols))
        if args.command == "backfill":
            start, end = (datetime.strptime(v, "%Y-%m-%d").replace(tzinfo=UTC)
                          for v in (args.start, args.end))
            if not start < end <= floor_time(utc_now()):
                parser.error("Require start < end <= current UTC time")
            for symbol in symbols:
                run_history(client, store, symbol, start, end, args.wait_for_budget)
        elif args.once:
            poll_once(client, store, symbols)
        else:
            live_loop(client, store, symbols, args.start_hour, args.end_hour)
    except QuotaExceeded as exc:
        when = f"; resume after {exc.resume_at.isoformat()}" if exc.resume_at else ""
        parser.exit(1, f"Collection stopped: {exc}{when}\n")
    except (KeyError, ProviderError, ValueError) as exc:
        parser.exit(1, f"Collection stopped: {exc}\n")


if __name__ == "__main__":
    main()
