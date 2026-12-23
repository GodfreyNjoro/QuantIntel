"""Single-pair 24-hour Twelve Data collection and bounded insert-only gap recovery."""
import argparse
import logging
import os
import time
from dataclasses import dataclass
from datetime import timedelta
from urllib.request import urlopen

import psycopg
from psycopg.types.json import Jsonb

from quantintel.collect import poll_once
from quantintel.twelve_data import (
    SYMBOLS, STEP, UTC, Batch, Candle, ProviderError, QuotaExceeded, MinuteQuotaExceeded,
    TwelveDataClient, aggregate_candles, floor_time, gap_ranges, market_open, next_utc_day,
    parse_time, quality_report, utc_now, TIMEFRAMES, PRICE_COLUMNS,
)
from quantintel.twelve_store import PostgresBudget, PostgresStore, UPSERT

LOG = logging.getLogger(__name__)
QUALITY_POLICY = "immutable-latest-v2"
MAX_WINDOWS_PER_DAY = 12
RETRY_RESERVE = 32
RECOVERY_OFFSET = timedelta(seconds=150)
RECOVERY_LAST = timedelta(seconds=210)
RECOVERY_LAG = timedelta(hours=2)
MAX_WINDOW = timedelta(days=14)
RETRY_DELAY = timedelta(hours=24)
INSERT_ONLY = UPSERT.replace(
    "DO UPDATE SET open=EXCLUDED.open, high=EXCLUDED.high, low=EXCLUDED.low, close=EXCLUDED.close",
    "DO NOTHING",
)


@dataclass(frozen=True)
class RecoveryAllowance:
    """Used inside the existing shared-budget advisory transaction for EVERY attempt."""
    def allowance(self, now, daily):
        slot = floor_time(now)
        if not RECOVERY_OFFSET <= now-slot <= RECOVERY_LAST:
            resume = slot+RECOVERY_OFFSET if now-slot < RECOVERY_OFFSET else slot+STEP+RECOVERY_OFFSET
            raise QuotaExceeded("Recovery deferred outside safe inter-poll window", resume)
        # Reserve every remaining five-minute slot even on weekends, and
        # extra credits for retries. More conservative than counting FX hours.
        remaining = int((next_utc_day(now)-(slot+STEP))/STEP)
        return max(0, daily-remaining-RETRY_RESERVE), next_utc_day(now)


def next_window(missing, blocked):
    """Subtract recently tried time spans; avoid repeatedly spending on holidays."""
    for left, right in missing:
        for a, b in sorted(blocked):
            if b <= left or a >= right:
                continue
            if a > left:
                return left, min(a, left+MAX_WINDOW)
            left = max(left, b)
            if left >= right:
                break
        if left < right:
            return left, min(right, left+MAX_WINDOW)
    return None


class ContinuousStore(PostgresStore):
    """Never overwrite a completed base candle or touch the pre-cutoff history."""
    def __init__(self, dsn, cutoff):
        super().__init__(dsn)
        self.cutoff = cutoff

    def save(self, symbol, batch, kind, report, checkpoint=None):
        if checkpoint is not None or kind not in ("live", "historical"):
            raise ValueError("Continuous store does not modify backfill checkpoints")
        symbol_key = symbol.replace("/", "")
        rows = [c for c in batch.candles if c.timestamp >= self.cutoff]
        # The quality row is the append-only audit record for this observation.
        # Preserve the caller's report until the entire transaction commits.
        assessed = dict(report)
        inserted = 0
        existing = {}
        with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("twelvedata:"+symbol_key,))
            if rows:
                cur.executemany(INSERT_ONLY, [(symbol_key,5,c.timestamp,c.open,c.high,c.low,c.close) for c in rows])
                inserted = cur.rowcount
            if batch.candles:
                # Read protected history too, solely to diagnose reobservations.
                begin = floor_time(min(c.timestamp for c in batch.candles),240)
                end = floor_time(max(c.timestamp for c in batch.candles),240)+timedelta(hours=4)
                cur.execute("""
                    SELECT candle_time,open,high,low,close FROM candles
                    WHERE source='twelvedata' AND symbol=%s AND timeframe_minutes=5
                    AND candle_time >= %s AND candle_time < %s ORDER BY candle_time
                """,(symbol_key,begin,end))
                base = [Candle(*record) for record in cur.fetchall()]
                existing = {c.timestamp:c for c in base}
                if rows:
                    affected = floor_time(min(c.timestamp for c in rows),240)
                    for minutes in TIMEFRAMES:
                        derived = [c for c in aggregate_candles(base,minutes)
                                   if c.timestamp >= max(affected,self.cutoff)]
                        cur.executemany(UPSERT,[(symbol_key,minutes,c.timestamp,c.open,c.high,c.low,c.close) for c in derived])
            latest = max(batch.candles, key=lambda c:c.timestamp, default=None)
            revisions = []
            for candle in sorted(batch.candles, key=lambda c:c.timestamp):
                original = existing.get(candle.timestamp)
                if original is None or original == candle:
                    continue
                revisions.append({
                    "candle_time": candle.timestamp.isoformat(),
                    "scope": "latest" if candle.timestamp == latest.timestamp else "prior",
                    "before_cutoff": candle.timestamp < self.cutoff,
                    "stored": {k:getattr(original,k) for k in PRICE_COLUMNS},
                    "returned": {k:getattr(candle,k) for k in PRICE_COLUMNS},
                    "changed_fields": [k for k in PRICE_COLUMNS if getattr(original,k)!=getattr(candle,k)],
                })
            matches = existing.get(latest.timestamp)==latest if latest is not None else None
            assessed.update(
                quality_policy=QUALITY_POLICY, inserted_rows=inserted,
                conflicting_existing_candles=len(revisions),
                prior_conflicting_existing_candles=sum(r["scope"]=="prior" for r in revisions),
                pre_cutoff_conflicting_existing_candles=sum(r["before_cutoff"] for r in revisions),
                latest_candle_matches_stored=matches, candle_revisions=revisions,
            )
            if kind=="live":
                assessed["provider_ready_for_research"] = report.get("ready_for_research") is True
                if report.get("error"):
                    reason = "provider_error"
                elif latest is None:
                    reason = "no_completed_candle"
                elif latest.timestamp < self.cutoff:
                    reason = "before_cutoff"
                elif matches is not True:
                    reason = "latest_candle_conflict"
                elif report.get("missing_open_session_slots") != 0:
                    reason = "missing_slots"
                elif report.get("outside_session") != 0:
                    reason = "outside_session"
                elif report.get("fresh") is not True:
                    reason = "stale"
                elif (report.get("ready_for_research") is not True
                      or report.get("last") != latest.timestamp.isoformat()):
                    reason = "provider_quality_failed"
                else:
                    reason = "prior_revisions_preserved" if revisions else "consistent"
                assessed.update(quality_gate_reason=reason,
                                ready_for_research=reason in ("consistent","prior_revisions_preserved"))
            cur.execute("INSERT INTO twelve_data_quality(symbol,kind,report) VALUES (%s,%s,%s)",
                        (symbol,kind,Jsonb(assessed)))
        # poll_once logs this same dictionary after save returns. Publishing
        # the final assessment here prevents a misleading pre-save ready=true.
        report.update(assessed)
        if revisions:
            LOG.warning("%s: %s existing candles differed; originals preserved (latest matches=%s, gate=%s)",
                        symbol,len(revisions),matches,assessed.get("quality_gate_reason","historical"))
        return inserted

    def claim_recovery(self, symbol, end, now):
        if end <= self.cutoff:
            return None
        missing = self.missing_ranges(symbol,self.cutoff,end)
        with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("range-recovery:"+symbol,))
            cur.execute("SELECT count(*) FROM range_recovery_attempts WHERE symbol=%s AND attempted_at >= %s",
                        (symbol,now.replace(hour=0,minute=0,second=0,microsecond=0)))
            if cur.fetchone()[0] >= MAX_WINDOWS_PER_DAY:
                return None
            cur.execute("""SELECT start_at,end_at FROM range_recovery_attempts
                           WHERE symbol=%s AND next_retry_at>%s""",(symbol,now))
            window = next_window(missing,cur.fetchall())
            if window is None:
                return None
            left,right=window
            cur.execute("""
                INSERT INTO range_recovery_attempts(symbol,start_at,end_at,attempted_at,next_retry_at,status)
                VALUES (%s,%s,%s,%s,%s,'claimed') RETURNING id
            """,(symbol,left,right,now,now+RETRY_DELAY))
            return cur.fetchone()[0],left,right

    def finish_recovery(self, ident, status, inserted, now):
        pause = timedelta(minutes=15) if status=="deferred" else RETRY_DELAY
        with psycopg.connect(self.dsn) as conn:
            conn.execute("""
                UPDATE range_recovery_attempts SET status=%s,inserted_rows=%s,next_retry_at=%s
                WHERE id=%s AND status='claimed'
            """,(status,inserted,now+pause,ident))


def recover_once(client, store, symbol, clock=utc_now):
    now=clock()
    # Recent gaps can be recovered free of additional requests by the regular
    # 24-bar live response. Repair only older open-session gaps.
    if not RECOVERY_OFFSET <= now-floor_time(now) <= RECOVERY_LAST:
        return False
    claim=store.claim_recovery(symbol,floor_time(now)-RECOVERY_LAG,now)
    if claim is None:
        return False
    ident,start,end=claim
    inserted=0
    status="error"
    try:
        batch=client.fetch(symbol,start=start,end=end,outputsize=int((end-start)/STEP))
        report=quality_report(batch,start,end)
        inserted=store.save(symbol,batch,"historical",report)
        status="partial" if store.missing_ranges(symbol,start,end) else "complete"
        LOG.info("%s recovery %s to %s: %s, inserted=%s",symbol,start,end,status,inserted)
    except QuotaExceeded:
        status="deferred"
        LOG.info("Recovery yielded to shared quota, cooldown or live priority")
    except ProviderError:
        LOG.warning("Recovery request failed; retry delayed")
    finally:
        store.finish_recovery(ident,status,inserted,clock())
    return True


def short_request(req, timeout):
    # Recovery runs serially between live polls; a shorter socket timeout and
    # allowance recheck on every retry limit disruption of scheduled polling.
    return urlopen(req, timeout=min(timeout,15))


def run_loop(live, repair, store, symbol, lease, clock=utc_now, sleep=time.sleep):
    while True:
        now=clock()
        tick=floor_time(now)+timedelta(seconds=15)
        if tick<=now:
            tick+=STEP
        sleep(max(0,(tick-clock()).total_seconds()))
        lease.execute("SELECT 1")  # lost advisory-lock session => stop, not duplicate
        slot=floor_time(tick)
        if floor_time(clock())!=slot:
            continue
        try:
            poll_once(live,store,[symbol],clock())
        except MinuteQuotaExceeded:
            LOG.warning("Live minute cooldown; skip recovery this slot")
            continue
        except QuotaExceeded:
            LOG.warning("Shared daily budget unavailable; skip recovery this slot")
            continue
        remaining=(slot+RECOVERY_OFFSET-clock()).total_seconds()
        if remaining>0:
            sleep(remaining)
        if floor_time(clock())==slot:
            lease.execute("SELECT 1")
            recover_once(repair,store,symbol,clock)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol",choices=SYMBOLS,default="USD/CAD")
    parser.add_argument("--start",default=os.getenv("QUANTINTEL_RECOVERY_START"),
                        help="Original development end (exclusive), explicit UTC timestamp")
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    try:
        if not args.start or not args.start.endswith(("Z","+00:00")):
            raise ValueError("Require explicit UTC cutoff")
        cutoff=parse_time(args.start)
        if cutoff!=floor_time(cutoff) or cutoff>floor_time(utc_now()):
            raise ValueError("Invalid cutoff")
        dsn=os.environ["DATABASE_URL"]
        daily=int(os.getenv("TWELVE_DATA_DAILY_LIMIT","800"))
        minute=int(os.getenv("TWELVE_DATA_MINUTE_LIMIT","8"))
        if daily<288:
            raise ValueError("Single-pair 24h schedule needs at least 288 daily credits")
        live_budget=PostgresBudget(dsn,daily,minute,interrupt_on_cooldown=True)
        recovery_budget=PostgresBudget(dsn,daily,min(minute,4),spacing=16,
                                       backfill_schedule=RecoveryAllowance(),interrupt_on_cooldown=True)
        token=os.environ["TWELVE_DATA_API_KEY"]
        live=TwelveDataClient(token,live_budget)
        repair=TwelveDataClient(token,recovery_budget,request=short_request)
        store=ContinuousStore(dsn,cutoff)
        # Session-level lease prevents two Phase 7.7 collectors for one pair.
        # Stop/replace the legacy collector rather than running it in parallel.
        with psycopg.connect(dsn,autocommit=True) as lease:
            if not lease.execute("SELECT pg_try_advisory_lock(hashtext(%s))",
                                 ("continuous:"+args.symbol,)).fetchone()[0]:
                raise ValueError("Continuous collector already running")
            lease.execute("SELECT 1 FROM range_recovery_attempts LIMIT 1")
            LOG.info("Continuous %s collection; insert-only after %s; quality policy=%s",args.symbol,cutoff,QUALITY_POLICY)
            run_loop(live,repair,store,args.symbol,lease)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        LOG.error("Continuous collector stopped (%s); check cutoff, migration, credentials and Docker logs",type(exc).__name__)
        raise SystemExit(1) from None


if __name__=="__main__":
    main()
