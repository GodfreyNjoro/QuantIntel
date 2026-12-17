# Historical market research

The downloader uses the OANDA practice API as an alternative to the initially proposed Dukascopy feed. An authorized practice token is required; instrument availability depends on account access. Quotes are midpoint prices, not executable bid/ask prices.

Set OANDA_TOKEN in your shell (never commit credentials).

    python -m quantintel.download --symbol EURUSD --start 2021-12-01 --end 2026-12-01 --output data/eurusd.csv
    python -m quantintel.research data/eurusd.csv --output reports/eurusd

Repeat for GBPUSD and XAUUSD. Date ranges are UTC, end-exclusive. The downloader requests 30-day windows and skips incomplete candles. The research command produces complete hourly and four-hour candles and a JSON quality report. Aggregated timestamps denote interval starts; features become available only at interval end.

Gap counts include scheduled market closures and are not estimates of missing tradable candles. UTC hour buckets are fixed, not daylight-saving-adjusted exchange sessions. Compression is a descriptive rolling range statistic, not a trading signal. No live API or real historical dataset has been validated yet. Four local unit tests passed using controlled fixtures, including a mocked API response.