import pytest
from quantintel.market_data import load_candles


def test_orders_candles(tmp_path):
    path = tmp_path / "candles.csv"
    path.write_text("timestamp,open,high,low,close\n2025-01-01T00:15:00Z,1,2,1,2\n2025-01-01T00:00:00Z,1,2,1,1\n")
    assert load_candles(path).timestamp.is_monotonic_increasing


def test_rejects_invalid_range(tmp_path):
    path = tmp_path / "candles.csv"
    path.write_text("timestamp,open,high,low,close\n2025-01-01T00:00:00Z,2,1,1,2\n")
    with pytest.raises(ValueError):
        load_candles(path)


def test_rejects_duplicates(tmp_path):
    path = tmp_path / "candles.csv"
    row = "2025-01-01T00:00:00Z,1,2,1,2\n"
    path.write_text("timestamp,open,high,low,close\n" + row * 2)
    with pytest.raises(ValueError):
        load_candles(path)
