"""PostgreSQL storage, durable credit accounting and backfill checkpoints."""
import time
from datetime import timedelta

import psycopg
from psycopg.types.json import Jsonb

from quantintel.twelve_data import (
    Candle, QuotaExceeded, STEP, TIMEFRAMES, aggregate_candles, floor_time, utc_now,
)

UPSERT = """
INSERT INTO candles (source, symbol, timeframe_minutes, candle_time, open, high, low, close)
VALUES ('twelvedata', %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (source, symbol, timeframe_minutes, candle_time)
DO UPDATE SET open=EXCLUDED.open, high=EXCLUDED.high, low=EXCLUDED.low, close=EXCLUDED.close
"""


class PostgresBudget:
    """One shared quota per database/API key; counts every attempted request."""

    def __init__(self, dsn, daily=800, per_minute=8, clock=utc_now, sleep=time.sleep):
        if not 0 < daily <= 800 or not 0 < per_minute <= 8:
            raise ValueError("Budget must be inside Basic plan limits")
        self.dsn, self.daily, self.per_minute = dsn, daily, per_minute
        self.clock, self.sleep = clock, sleep

    def _update(self, block=False):
        with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
            # Transactional lock serializes concurrent poll/backfill processes.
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
            minute_used = row[3] if same_day and row[1] == minute else 0
            blocked = bool(same_day and row[4])
            if block:
                blocked = True
            elif blocked or daily_used >= self.daily:
                raise QuotaExceeded("Daily credit budget exhausted; resets at midnight UTC")
            elif minute_used >= self.per_minute:
                return max(0.1, (minute + timedelta(minutes=1) - now).total_seconds())
            else:
                daily_used += 1
                minute_used += 1
            cur.execute("""
                INSERT INTO twelve_data_budget VALUES (1,%s,%s,%s,%s,%s)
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


class PostgresStore:
    def __init__(self, dsn):
        self.dsn = dsn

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
