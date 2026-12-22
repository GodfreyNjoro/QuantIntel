"""Twelve Data historical coverage and daily quota planning."""
import argparse
import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd

from quantintel.ftt_features import HORIZONS, build_ftt_features, completed_candles, exact_expiry_labels
from quantintel.twelve_data import (
    Batch, Candle, SYMBOLS, UTC, market_open, quality_report, utc_now,
)


def window(start, end, now=None):
    def parse(value):
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)
    first, last = parse(start), parse(end)
    if not first < last <= (now or utc_now()):
        raise ValueError("Require an increasing, completed UTC date range")
    return first, last


def credit_plan(start, end, pairs, start_hour=6, end_hour=18, daily=800, historical_pairs=None):
    if not start < end or not 1 <= pairs <= len(SYMBOLS):
        raise ValueError("Invalid date range or pair count")
    if not 0 <= start_hour < end_hour <= 24 or not 1 <= daily <= 800:
        raise ValueError("Invalid UTC polling hours or daily limit")
    scheduled = pairs * 12 * (end_hour - start_hour)
    historical_pairs = pairs if historical_pairs is None else historical_pairs
    if not 1 <= historical_pairs <= len(SYMBOLS):
        raise ValueError("Invalid historical pair count")
    chunks = math.ceil((end-start) / timedelta(days=14)) * historical_pairs
    remaining = max(0, daily-scheduled)
    return {
        "live_pairs": pairs, "historical_pairs": historical_pairs, "scheduled_live_credits_per_full_day": scheduled,
        "daily_limit": daily, "schedule_within_limit": scheduled <= daily,
        "remaining_before_retries_or_external_usage": remaining,
        "historical_requests_before_retries": chunks,
        "minimum_full_days_at_residual_capacity": math.ceil(chunks/remaining) if remaining else None,
        "note": "Estimates only; collector's shared PostgreSQL ledger enforces actual attempts. "
                "Other use, retries, provider limits, holidays and partial days may change capacity.",
    }


def connect(dsn):
    import psycopg
    return psycopg.connect(dsn)


def fetch_history(cur, symbol, start, end):
    cur.execute("""
        SELECT candle_time,open,high,low,close FROM candles
        WHERE source='twelvedata' AND symbol=%s AND timeframe_minutes=5
          AND candle_time >= %s AND candle_time < %s ORDER BY candle_time
    """, (symbol.replace("/", ""), start, end))
    return [Candle(*row) for row in cur.fetchall()]


def coverage(rows, start, end, features=False):
    valid = [c for c in rows if market_open(c.timestamp)]
    report = quality_report(Batch(valid, outside_session=len(rows)-len(valid)), start, end)
    expected = report["candles"] + report["missing_open_session_slots"]
    report["coverage_fraction"] = report["candles"]/expected if expected else None
    if features:
        report["ready_feature_rows"] = 0
        report["complete_common_label_rows"] = 0
        report["common_class_counts"] = {}
        if valid:
            frame = pd.DataFrame([vars(c) for c in valid])
            frame = completed_candles(frame, end)
            if not frame.empty:
                f = build_ftt_features(frame)
                labels = {m: exact_expiry_labels(frame, m).target for m in HORIZONS}
                mask = f.ready.copy()
                for target in labels.values():
                    mask &= target.notna()
                report["ready_feature_rows"] = int(f.ready.sum())
                report["complete_common_label_rows"] = int(mask.sum())
                report["common_class_counts"] = {
                    str(m): {name: int((target[mask] == i).sum())
                             for i, name in enumerate(("DOWN", "TIE", "UP"))}
                    for m, target in labels.items()
                }
    return report


def audit(dsn, symbols, start, end, features=False):
    results = []
    with connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        for symbol in symbols:
            rows = fetch_history(cur, symbol, start, end)
            results.append({"symbol": symbol, "twelvedata": coverage(rows, start, end, features)})
    return {"research_only": True, "start": start.isoformat(), "end_exclusive": end.isoformat(),
            "pairs": results,
            "note": "Conventional FX calendar; missing slots can include holidays. "
                    "Feature/label counts do not guarantee sufficient samples in every purged fold."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    check = sub.add_parser("audit")
    for command in (plan, check):
        command.add_argument("--start", required=True)
        command.add_argument("--end", required=True)
    for command in (plan, check):
        command.add_argument("--symbols", nargs="+", choices=SYMBOLS, default=["USD/CAD"])
    plan.add_argument("--start-hour", type=int, default=6)
    plan.add_argument("--end-hour", type=int, default=18)
    plan.add_argument("--live-pairs", type=int, default=5)
    plan.add_argument("--daily", type=int, default=800)
    check.add_argument("--features", action="store_true", help="Calculate readiness and shared label coverage")
    args = parser.parse_args()
    try:
        start, end = window(args.start, args.end)
        if args.command == "plan":
            if len(set(args.symbols)) != len(args.symbols):
                raise ValueError("Duplicate pair in plan")
            result = credit_plan(start, end, args.live_pairs, args.start_hour, args.end_hour, args.daily,
                                 historical_pairs=len(args.symbols))
        else:
            result = audit(os.environ["DATABASE_URL"], args.symbols, start, end, args.features)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (KeyError, ValueError) as exc:
        parser.exit(1, f"Phase 7 stopped: {exc}\n")


if __name__ == "__main__":
    main()
