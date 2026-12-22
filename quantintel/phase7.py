"""Historical coverage, provider-separated import and daily quota planning."""
import argparse
import json
import math
import os
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from quantintel.ftt_features import HORIZONS, build_ftt_features, completed_candles, exact_expiry_labels
from quantintel.twelve_data import (
    Batch, Candle, PRICE_COLUMNS, STEP, SYMBOLS, TIMEFRAMES, UTC,
    aggregate_candles, floor_time, market_open, quality_report, utc_now,
)

SOURCES = ("twelvedata", "dukascopy")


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


def read_history(path, start, end):
    """Require a normalized, authorized five-minute CSV with explicit offsets."""
    raw = pd.read_csv(path)
    needed = {"timestamp", *PRICE_COLUMNS}
    if not needed.issubset(raw.columns):
        raise ValueError("Expected timestamp, open, high, low, close columns")
    if raw.empty:
        raise ValueError("Empty historical file")
    if not raw.timestamp.astype(str).str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True).all():
        raise ValueError("Every timestamp must include an explicit UTC offset")
    raw["timestamp"] = pd.to_datetime(raw.timestamp, format="mixed", utc=True, errors="raise")
    if raw.timestamp.isna().any() or not raw.timestamp.eq(raw.timestamp.dt.floor("5min")).all():
        raise ValueError("Invalid or off-grid five-minute timestamp")
    raw[PRICE_COLUMNS] = raw[PRICE_COLUMNS].apply(pd.to_numeric, errors="raise")
    seen = {}
    batch = Batch([])
    for row in raw[["timestamp", *PRICE_COLUMNS]].itertuples(index=False, name=None):
        stamp = row[0].to_pydatetime()
        values = tuple(float(v) for v in row[1:])
        if not start <= stamp < end or stamp != floor_time(stamp):
            raise ValueError("Candle outside requested range or off five-minute grid")
        if not all(math.isfinite(v) and v > 0 for v in values) or values[1] < max(values) or values[2] > min(values):
            raise ValueError("Invalid OHLC prices")
        candle = Candle(stamp, *values)
        if stamp in seen:
            if seen[stamp] != candle:
                raise ValueError("Conflicting duplicate timestamps")
            batch.duplicates += 1
            continue
        seen[stamp] = candle
        if not market_open(stamp):
            batch.outside_session += 1
            continue
        batch.candles.append(candle)
    batch.candles.sort(key=lambda c: c.timestamp)
    if not batch.candles:
        raise ValueError("No conventional open-session candles in file")
    return batch


def month_batches(candles):
    groups = defaultdict(list)
    for candle in candles:
        groups[candle.timestamp.strftime("%Y-%m")].append(candle)
    return [groups[key] for key in sorted(groups)]


def connect(dsn):
    import psycopg
    return psycopg.connect(dsn)


def save_month(dsn, symbol, rows):
    """Commit one month at a time; reruns verify existing prices, never overwrite them."""
    key = symbol.replace("/", "")
    begin = floor_time(rows[0].timestamp, 240)
    finish = floor_time(rows[-1].timestamp, 240) + timedelta(hours=4)
    stmt = """
        INSERT INTO candles (source,symbol,timeframe_minutes,candle_time,open,high,low,close)
        VALUES ('dukascopy',%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT DO NOTHING
    """
    with connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("dukascopy:" + key,))
        cur.executemany(stmt, [(key, 5, c.timestamp, c.open, c.high, c.low, c.close) for c in rows])
        cur.execute("""
            SELECT candle_time,open,high,low,close FROM candles
            WHERE source='dukascopy' AND symbol=%s AND timeframe_minutes=5
              AND candle_time >= %s AND candle_time < %s ORDER BY candle_time
        """, (key, begin, finish))
        base = [Candle(*r) for r in cur.fetchall()]
        stored = {c.timestamp: c for c in base}
        if any(stored.get(c.timestamp) != c for c in rows):
            raise ValueError("Existing Dukascopy prices conflict; month rolled back")
        # Derived bars are deterministic from the current same-source base history.
        for minutes in TIMEFRAMES:
            derived = aggregate_candles(base, minutes)
            cur.executemany(stmt.replace("DO NOTHING", """DO UPDATE SET
                open=EXCLUDED.open,high=EXCLUDED.high,low=EXCLUDED.low,close=EXCLUDED.close"""),
                [(key, minutes, c.timestamp, c.open, c.high, c.low, c.close) for c in derived])


def fetch_history(cur, source, symbol, start, end):
    cur.execute("""
        SELECT candle_time,open,high,low,close FROM candles
        WHERE source=%s AND symbol=%s AND timeframe_minutes=5
          AND candle_time >= %s AND candle_time < %s ORDER BY candle_time
    """, (source, symbol.replace("/", ""), start, end))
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


def compare_sources(live, external):
    primary = {c.timestamp: c.close for c in live}
    secondary = {c.timestamp: c.close for c in external}
    common = sorted(primary.keys() & secondary.keys())
    diff = pd.Series([abs(primary[t]-secondary[t])/primary[t]*10000 for t in common], dtype=float)
    return {"matched_candle_opens": len(common),
            "median_absolute_close_difference_bps": float(diff.median()) if common else None,
            "p95_absolute_close_difference_bps": float(diff.quantile(.95)) if common else None,
            "note": "Overlap diagnostics only. No feeds are merged and no platform quote equivalence is implied."}


def audit(dsn, symbols, start, end, features=False):
    results = []
    with connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        for symbol in symbols:
            live, external = (fetch_history(cur, s, symbol, start, end) for s in SOURCES)
            results.append({"symbol": symbol, "twelvedata": coverage(live, start, end, features),
                            "dukascopy": coverage(external, start, end),
                            "feed_comparison": compare_sources(live, external)})
    return {"research_only": True, "start": start.isoformat(), "end_exclusive": end.isoformat(),
            "pairs": results,
            "note": "Conventional FX calendar; missing slots can include holidays. "
                    "Feature/label counts do not guarantee sufficient samples in every purged fold."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    check = sub.add_parser("audit")
    load = sub.add_parser("import-dukascopy")
    for command in (plan, check, load):
        command.add_argument("--start", required=True)
        command.add_argument("--end", required=True)
    for command in (plan, check):
        command.add_argument("--symbols", nargs="+", choices=SYMBOLS, default=["USD/CAD"])
    plan.add_argument("--start-hour", type=int, default=6)
    plan.add_argument("--end-hour", type=int, default=18)
    plan.add_argument("--live-pairs", type=int, default=5)
    plan.add_argument("--daily", type=int, default=800)
    check.add_argument("--features", action="store_true", help="Calculate readiness and shared label coverage")
    load.add_argument("--symbol", choices=SYMBOLS, required=True)
    load.add_argument("--csv", type=Path, required=True)
    load.add_argument("--commit", action="store_true", help="Write month batches; default is dry run")
    args = parser.parse_args()
    try:
        start, end = window(args.start, args.end)
        if args.command == "plan":
            if len(set(args.symbols)) != len(args.symbols):
                raise ValueError("Duplicate pair in plan")
            result = credit_plan(start, end, args.live_pairs, args.start_hour, args.end_hour, args.daily,
                                 historical_pairs=len(args.symbols))
        elif args.command == "audit":
            result = audit(os.environ["DATABASE_URL"], args.symbols, start, end, args.features)
        else:
            batch = read_history(args.csv, start, end)
            months = month_batches(batch.candles)
            result = {"source": "dukascopy", "symbol": args.symbol, "dry_run": not args.commit,
                      "months": len(months), "quality": quality_report(batch, start, end)}
            if args.commit:
                for rows in months:
                    save_month(os.environ["DATABASE_URL"], args.symbol, rows)
                result["committed"] = True
        print(json.dumps(result, indent=2, allow_nan=False))
    except (KeyError, ValueError) as exc:
        parser.exit(1, f"Phase 7 stopped: {exc}\n")


if __name__ == "__main__":
    main()
