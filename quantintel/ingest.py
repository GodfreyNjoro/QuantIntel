import argparse
import os

import psycopg

from quantintel.market_data import load_candles


def main():
    parser = argparse.ArgumentParser(description="Import completed market candles")
    parser.add_argument("csv")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--minutes", type=int, default=15)
    args = parser.parse_args()
    if args.minutes <= 0:
        parser.error("Timeframe must be positive")
    candles = load_candles(args.csv)
    rows = [(args.source, args.symbol.upper(), args.minutes, row.timestamp.to_pydatetime(),
             float(row.open), float(row.high), float(row.low), float(row.close))
            for row in candles.itertuples(index=False)]
    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        with connection.cursor() as cursor:
            cursor.executemany("""
                INSERT INTO candles (source, symbol, timeframe_minutes, candle_time, open, high, low, close)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (source, symbol, timeframe_minutes, candle_time)
                DO UPDATE SET open=EXCLUDED.open, high=EXCLUDED.high,
                              low=EXCLUDED.low, close=EXCLUDED.close
            """, rows)
    print(f"Imported {len(rows)} candles")


if __name__ == "__main__":
    main()
