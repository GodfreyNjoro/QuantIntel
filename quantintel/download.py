import argparse
import csv
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import json

SYMBOLS = {'EURUSD':'EUR_USD','GBPUSD':'GBP_USD','XAUUSD':'XAU_USD'}


def download(symbol, start, end, output, token, request=urlopen):
    if symbol not in SYMBOLS or not start < end or end > datetime.now(timezone.utc):
        raise ValueError('Invalid symbol or date range')
    from datetime import timedelta
    cursor = start
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.part')
    try:
        with temporary.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['timestamp','open','high','low','close','tick_volume'])
            while cursor < end:
                boundary = min(cursor + timedelta(days=30), end)
                query = urlencode({'from':cursor.isoformat(),'to':boundary.isoformat(),'granularity':'M15','price':'M'})
                url = f'https://api-fxpractice.oanda.com/v3/instruments/{SYMBOLS[symbol]}/candles?{query}'
                with request(Request(url, headers={'Authorization':f'Bearer {token}'}), timeout=30) as response:
                    candles = json.load(response)['candles']
                for candle in candles:
                    stamp = datetime.fromisoformat(candle['time'].replace('Z','+00:00'))
                    if candle['complete'] and cursor <= stamp < boundary:
                        writer.writerow([candle['time'], *[candle['mid'][key] for key in ('o','h','l','c')], candle['volume']])
                cursor = boundary
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--symbol', choices=SYMBOLS, required=True)
    parser.add_argument('--start', required=True)
    parser.add_argument('--end', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    parse = lambda value: datetime.strptime(value, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    download(args.symbol, parse(args.start), parse(args.end), args.output, os.environ['OANDA_TOKEN'])


if __name__ == '__main__':
    main()
