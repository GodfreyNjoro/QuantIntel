import numpy as np
import pandas as pd

PRICE_COLUMNS = ["open", "high", "low", "close"]


def load_candles(path):
    """Read a CSV of completed candles with UTC timestamps."""
    candles = pd.read_csv(path)
    required = {"timestamp", *PRICE_COLUMNS}
    missing = required.difference(candles.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    candles["timestamp"] = pd.to_datetime(candles["timestamp"], utc=True, errors="raise")
    candles[PRICE_COLUMNS] = candles[PRICE_COLUMNS].apply(pd.to_numeric, errors="raise")
    prices = candles[PRICE_COLUMNS]
    if candles.empty or candles["timestamp"].isna().any() or not np.isfinite(prices).all().all():
        raise ValueError("Empty data or invalid timestamp/price")
    if (prices <= 0).any().any() or (candles.high < prices.max(axis=1)).any() or (candles.low > prices.min(axis=1)).any():
        raise ValueError("Invalid OHLC range")
    if candles.timestamp.duplicated().any():
        raise ValueError("Duplicate candle timestamps")
    return candles.sort_values("timestamp").reset_index(drop=True)
