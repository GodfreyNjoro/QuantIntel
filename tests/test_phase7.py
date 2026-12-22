from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from quantintel.phase7 import (
    compare_sources, coverage, credit_plan, month_batches, read_history, window,
)
from quantintel.twelve_data import Candle

UTC = timezone.utc
START = datetime(2026, 1, 5, tzinfo=UTC)
END = START + timedelta(days=1)
ROW = [1.4, 1.41, 1.39, 1.405]


def csv(tmp_path, rows):
    path = tmp_path / "historical.csv"
    pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close"]).to_csv(path, index=False)
    return path


def test_credit_plan_reserves_live_budget():
    report = credit_plan(START, START + timedelta(days=28), 5, historical_pairs=1)
    assert report["scheduled_live_credits_per_full_day"] == 720
    assert report["remaining_before_retries_or_external_usage"] == 80
    assert report["historical_requests_before_retries"] == 2
    assert report["minimum_full_days_at_residual_capacity"] == 1
    over = credit_plan(START, END, 5, 0, 24)
    assert not over["schedule_within_limit"]
    assert over["minimum_full_days_at_residual_capacity"] is None


def test_window_rejects_future_and_reversed_dates():
    with pytest.raises(ValueError):
        window("2026-01-05", "2026-01-06", START)
    with pytest.raises(ValueError):
        window("2026-01-06", "2026-01-05", END)


def test_read_history_sorts_deduplicates_and_validates_offset(tmp_path):
    path = csv(tmp_path, [["2026-01-05T00:05:00Z", *ROW],
                          ["2026-01-05T03:00:00+03:00", *ROW],
                          ["2026-01-05T00:00:00Z", *ROW]])
    result = read_history(path, START, END)
    assert result.duplicates == 1
    assert [r.timestamp for r in result.candles] == [START, START + timedelta(minutes=5)]


@pytest.mark.parametrize("stamp,values", [
    ("2026-01-05T00:00:00", ROW),
    ("2026-01-05T00:01:00Z", ROW),
    ("2026-01-06T00:00:00Z", ROW),
    ("2026-01-05T00:00:00Z", [1.4, 1.3, 1.39, 1.405]),
    ("2026-01-05T00:00:00Z", [1.4, float("inf"), 1.39, 1.405]),
])
def test_reject_bad_history(tmp_path, stamp, values):
    with pytest.raises(ValueError):
        read_history(csv(tmp_path, [[stamp, *values]]), START, END)


def test_reject_conflicting_duplicates(tmp_path):
    stamp = START.isoformat()
    with pytest.raises(ValueError, match="Conflicting"):
        read_history(csv(tmp_path, [[stamp, *ROW], [stamp, 1.4, 1.41, 1.39, 1.406]]), START, END)


def test_coverage_and_compare_no_synthetic_rows():
    c = Candle(START, *ROW)
    report = coverage([c], START, START + timedelta(minutes=15))
    assert report["candles"] == 1
    assert report["missing_open_session_slots"] == 2
    assert report["coverage_fraction"] == pytest.approx(1/3)
    other = Candle(START, 1.4, 1.41, 1.39, 1.406)
    comparison = compare_sources([c], [other])
    assert comparison["matched_candle_opens"] == 1
    assert comparison["p95_absolute_close_difference_bps"] > 0
    assert compare_sources([c], [])["median_absolute_close_difference_bps"] is None


def test_month_chunks_repeatable():
    rows = [Candle(START, *ROW), Candle(START + timedelta(days=31), *ROW)]
    assert month_batches(rows) == [[rows[0]], [rows[1]]]


def test_empty_readiness_has_no_fake_observations():
    report = coverage([], START, END, features=True)
    assert report["ready_feature_rows"] == 0
    assert report["complete_common_label_rows"] == 0
