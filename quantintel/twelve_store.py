"""PostgreSQL storage, durable credit accounting and backfill checkpoints."""
import time
from datetime import timedelta
from dataclasses import dataclass

import psycopg
from psycopg.types.json import Jsonb

from quantintel.twelve_data import (
    Candle, MinuteQuotaExceeded, QuotaExceeded, STEP, TIMEFRAMES, aggregate_candles, floor_time, gap_ranges, next_utc_day, utc_now,
)

UPSERT = """
INSERT INTO candles (source, symbol, timeframe_minutes, candle_time, open, high, low, close)
VALUES ('twelvedata', %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (source, symbol, timeframe_minutes, candle_time)
DO UPDATE SET open=EXCLUDED.open, high=EXCLUDED.high, low=EXCLUDED.low, close=EXCLUDED.close
"""


@dataclass(frozen=True)
class BackfillSchedule:
    """Reserve the default full live-session budget before it begins."""
    start_hour: int = 6
    end_hour: int = 18
    live_pairs: int = 5

    def __post_init__(self):
        if not 0 <= self.start_hour < self.end_hour <= 24 or not 1 <= self.live_pairs <= 5:
            raise ValueError("Invalid live priority schedule")

    def live_credits(self):
        return (self.end_hour-self.start_hour)*12*self.live_pairs

    def allowance(self, now, daily):
        start = now.replace(hour=self.start_hour, minute=0, second=0, microsecond=0)
        end = start + timedelta(hours=self.end_hour-self.start_hour)
        if start <= now < end:
            raise QuotaExceeded("Backfill deferred during live collection window", end)
        if now < start:
            return max(0, daily-self.live_credits()), end
        return daily, next_utc_day(now)


def reservation_delay(now, times, limit, spacing=0, cooldown_until=None):
    """Rolling-window and pacing decisions; no database or network side effects."""
    cutoff = now-timedelta(seconds=60)
    recent = sorted(stamp for stamp in times if stamp > cutoff)
    waits = [0.]
    if len(recent) >= limit:
        # A lower limit on a backfill process must wait for enough existing
        # attempts to expire, not merely the oldest attempt.
        waits.append((recent[-limit]+timedelta(seconds=60)-now).total_seconds())
    if recent and spacing:
        waits.append((recent[-1]+timedelta(seconds=spacing)-now).total_seconds())
    if cooldown_until is not None:
        waits.append((cooldown_until-now).total_seconds())
    delay = max(waits)
    return max(.1, delay) if delay > 0 else 0.


class PostgresBudget:
    """One shared quota per database/API key; counts every attempted request."""

    def __init__(self, dsn, daily=800, per_minute=8, clock=utc_now, sleep=time.sleep,
                 spacing=0, backfill_schedule=None, interrupt_on_cooldown=False):
        if not 0 < daily <= 800 or not 0 < per_minute <= 8 or not 0 <= spacing <= 60:
            raise ValueError("Budget must be inside Basic plan limits")
        self.dsn, self.daily, self.per_minute = dsn, daily, per_minute
        self.clock, self.sleep = clock, sleep
        self.spacing, self.backfill_schedule = spacing, backfill_schedule
        self.interrupt_on_cooldown = interrupt_on_cooldown

    def _update(self, block=False, cooldown_seconds=None):
        with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
            # Use one transaction and lock for live/history/retries; never
            # hold the database lock during sleep or an HTTP request.
            cur.execute("SELECT pg_advisory_xact_lock(83750021)")
            now = self.clock()
            minute = now.replace(second=0, microsecond=0)
            cur.execute("""
                SELECT utc_day, utc_minute, daily_used, minute_used, blocked
                FROM twelve_data_budget WHERE id=1
            """)
            row = cur.fetchone()
            same_day = row and row[0] == now.date()
            daily_used = row[2] if same_day else 0
            minute_used = row[3] if row and row[1] == minute else 0
            blocked = bool(same_day and row[4])
            if cooldown_seconds is not None:
                until = now+timedelta(seconds=cooldown_seconds)
                cur.execute("""
                    INSERT INTO twelve_data_rate_state (id,cooldown_until) VALUES (1,%s)
                    ON CONFLICT (id) DO UPDATE SET cooldown_until=
                        greatest(twelve_data_rate_state.cooldown_until, EXCLUDED.cooldown_until)
                    RETURNING cooldown_until
                """, (until,))
                return cur.fetchone()[0]
            if block:
                blocked = True
            else:
                if blocked or daily_used >= self.daily:
                    raise QuotaExceeded("Daily credit budget exhausted or blocked; resets at midnight UTC",
                                        next_utc_day(now))
                if self.backfill_schedule:
                    allowance, resume_at = self.backfill_schedule.allowance(now, self.daily)
                    if daily_used >= allowance:
                        raise QuotaExceeded("Backfill deferred to preserve scheduled live credits", resume_at)
                # Retain cross-midnight requests for the rolling window.
                cur.execute("DELETE FROM twelve_data_rate_events WHERE attempted_at <= %s",
                            (now-timedelta(seconds=60),))
                cur.execute("SELECT attempted_at FROM twelve_data_rate_events ORDER BY attempted_at")
                attempts = [r[0] for r in cur.fetchall()]
                cur.execute("SELECT cooldown_until FROM twelve_data_rate_state WHERE id=1")
                state = cur.fetchone()
                cooldown = state[0] if state else None
                if self.interrupt_on_cooldown and cooldown and cooldown > now:
                    raise MinuteQuotaExceeded(resume_at=cooldown)
                delay = reservation_delay(now, attempts, self.per_minute, self.spacing, cooldown)
                if delay:
                    return delay
                cur.execute("INSERT INTO twelve_data_rate_events (attempted_at) VALUES (%s)", (now,))
                daily_used += 1
                minute_used += 1
            cur.execute("""
                INSERT INTO twelve_data_budget (id,utc_day,utc_minute,daily_used,minute_used,blocked)
                VALUES (1,%s,%s,%s,%s,%s)
                ON CONFLICT (id) DO UPDATE SET utc_day=EXCLUDED.utc_day,
                  utc_minute=EXCLUDED.utc_minute, daily_used=EXCLUDED.daily_used,
                  minute_used=EXCLUDED.minute_used, blocked=EXCLUDED.blocked
            """, (now.date(), minute, daily_used, minute_used, blocked))
            return 0

    def reserve(self):
        while (delay := self._update()) > 0:
            self.sleep(delay)

    def block_today(self):
        self._update(block=True)

    def cooldown_for(self, seconds):
        return self._update(cooldown_seconds=seconds)


class PostgresStore:
    def __init__(self, dsn):
        self.dsn = dsn

    def missing_ranges(self, symbol, start, end):
        with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
            cur.execute("""
                SELECT candle_time FROM candles WHERE source='twelvedata'
                  AND symbol=%s AND timeframe_minutes=5
                  AND candle_time >= %s AND candle_time < %s
            """, (symbol.replace("/", ""), start, end))
            stamps = [r[0] for r in cur.fetchall()]
        return list(gap_ranges(stamps, start, end))

    def checkpoint(self, symbol, start, end):
        with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
            cur.execute("""
                INSERT INTO twelve_data_backfill VALUES (%s,%s,%s,%s)
                ON CONFLICT DO NOTHING
            """, (symbol, start, end, start))
            cur.execute("""
                SELECT next_at FROM twelve_data_backfill
                WHERE symbol=%s AND start_at=%s AND end_at=%s
            """, (symbol, start, end))
            return cur.fetchone()[0]

    def save(self, symbol, batch, kind, report, checkpoint=None):
        symbol_key = symbol.replace("/", "")
        with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
            # Serialize writes for a given pair, including overlapping live/history.
            cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("twelvedata:" + symbol_key,))
            if checkpoint:
                start, end, cursor, boundary = checkpoint
                cur.execute("""
                    UPDATE twelve_data_backfill SET next_at=%s
                    WHERE symbol=%s AND start_at=%s AND end_at=%s AND next_at=%s
                """, (boundary, symbol, start, end, cursor))
                if cur.rowcount != 1:
                    raise RuntimeError("Backfill checkpoint changed; restart to resume")
            rows = batch.candles
            if rows:
                cur.executemany(UPSERT, [(symbol_key, 5, c.timestamp, c.open, c.high, c.low, c.close) for c in rows])
                # Read neighboring base candles to build complete bars across batch boundaries.
                begin = floor_time(rows[0].timestamp, 240)
                finish = floor_time(rows[-1].timestamp, 240) + timedelta(hours=4)
                cur.execute("""
                    SELECT candle_time, open, high, low, close FROM candles
                    WHERE source='twelvedata' AND symbol=%s AND timeframe_minutes=5
                    AND candle_time >= %s AND candle_time < %s ORDER BY candle_time
                """, (symbol_key, begin, finish))
                base = [Candle(*record) for record in cur.fetchall()]
                for minutes in TIMEFRAMES:
                    derived = aggregate_candles(base, minutes)
                    cur.executemany(UPSERT, [
                        (symbol_key, minutes, c.timestamp, c.open, c.high, c.low, c.close)
                        for c in derived
                    ])
            cur.execute("INSERT INTO twelve_data_quality (symbol,kind,report) VALUES (%s,%s,%s)",
                        (symbol, kind, Jsonb(report)))
