"""Descriptive Twelve Data price-integrity diagnostics; never modify candles."""
import numpy as np
import pandas as pd

from quantintel.ftt_features import BASE_STEP, HORIZONS
from quantintel.twelve_data import market_open

OHLC = ("open", "high", "low", "close")
DECIMALS = (2, 3, 4, 5, 6)


def grid_coverage(values, decimals):
    """Observed decimal-grid compatibility, not the provider's actual tick size."""
    scaled = np.asarray(values, dtype=float)*10**decimals
    return float(np.isclose(scaled, np.round(scaled), rtol=0, atol=1e-6).mean()) if len(scaled) else None


def fraction(mask):
    return float(mask.mean()) if len(mask) else None


def quantile(values, q):
    values = np.asarray(values, dtype=float)
    return float(np.quantile(values, q)) if len(values) else None


def month_key(times):
    return times.dt.strftime("%Y-%m")


def audit_feed(frame, start, end):
    """Audit the entire requested interval, including completely absent months."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if (start.tzinfo is None or end.tzinfo is None or start >= end
            or start != start.floor("5min") or end != end.floor("5min")):
        raise ValueError("Require increasing timezone-aware five-minute boundaries")
    start, end = start.tz_convert("UTC"), end.tz_convert("UTC")
    raw = frame[["timestamp", *OHLC]].copy()
    # PostgreSQL supplies timezone-aware timestamps. Never silently assume local time.
    if not raw.empty and not isinstance(raw.timestamp.dtype, pd.DatetimeTZDtype):
        if not raw.timestamp.astype(str).str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True).all():
            raise ValueError("Audit timestamps must include explicit offsets")
    raw["timestamp"] = pd.to_datetime(raw.timestamp, utc=True, errors="coerce")
    bad_time = int(raw.timestamp.isna().sum())
    raw = raw[raw.timestamp.ge(start) & raw.timestamp.lt(end)].copy()
    raw[list(OHLC)] = raw[list(OHLC)].apply(pd.to_numeric, errors="coerce")
    numeric = raw[list(OHLC)]
    invalid = (~np.isfinite(numeric).all(axis=1) | numeric.le(0).any(axis=1)
               | raw.high.lt(numeric.max(axis=1)) | raw.low.gt(numeric.min(axis=1)))
    off_grid = raw.timestamp.ne(raw.timestamp.dt.floor("5min"))
    duplicate_rows = raw.timestamp.duplicated(keep=False)
    open_mask = raw.timestamp.map(market_open).astype(bool)
    valid = raw.loc[~invalid & ~off_grid & ~duplicate_rows & open_mask].sort_values("timestamp").reset_index(drop=True)
    defects = {"invalid_timestamp": bad_time, "invalid_ohlc": int(invalid.sum()),
               "duplicate_rows": int(duplicate_rows.sum()), "off_grid": int(off_grid.sum()),
               "outside_conventional_session": int((~open_mask).sum())}
    # Do not report gaps or overnight returns as contiguous price moves.
    contiguous = valid.timestamp.diff().eq(BASE_STEP)
    valid["return_bps"] = (np.log(valid.close).diff()*10000).where(contiguous)
    valid["open_gap_bps"] = (np.log(valid.open/valid.close.shift())*10000).where(contiguous)
    valid["range_bps"] = (valid.high-valid.low)/valid.close*10000
    valid["body_bps"] = (valid.close-valid.open).abs()/valid.close*10000
    valid["flat"] = valid.high.eq(valid.low)
    # Descriptive exact-expiry tie rates help distinguish changing label mix
    # from model failure. Use only complete contiguous paths in the audit range.
    for minutes in HORIZONS:
        steps = minutes//5
        observed = valid.timestamp.shift(-steps)-valid.timestamp == pd.Timedelta(minutes=minutes)
        valid[f"tie_{minutes}"] = valid.close.eq(valid.close.shift(-steps)).astype("boolean").where(observed)
    valid["month"] = month_key(valid.timestamp)
    raw["month"] = month_key(raw.timestamp)
    raw["invalid_ohlc"], raw["off_grid"], raw["duplicate_rows"], raw["outside_session"] = (
        invalid, off_grid, duplicate_rows, ~open_mask)
    grid = pd.date_range(start, end, freq="5min", inclusive="left")
    expected = grid[[market_open(t) for t in grid]]
    month_grid = pd.Series(expected).dt.strftime("%Y-%m")
    buckets = {k: pd.DatetimeIndex(v) for k,v in pd.Series(expected).groupby(month_grid)}
    months = pd.date_range(start.normalize().replace(day=1), end-BASE_STEP, freq="MS", tz="UTC")
    monthly, flags = [], []
    previous = None
    for month in months:
        key = month.strftime("%Y-%m")
        rows = valid[valid.month.eq(key)]
        original = raw[raw.month.eq(key)]
        expected_month = buckets.get(key, pd.DatetimeIndex([], tz="UTC"))
        missing = expected_month.difference(pd.DatetimeIndex(rows.timestamp))
        gaps = pd.Series(missing)
        longest_missing = int(gaps.groupby(gaps.diff().ne(BASE_STEP).cumsum()).size().max()) if len(gaps) else 0
        returns = rows.return_bps.dropna()
        open_gap = rows.open_gap_bps.dropna().abs()
        result = {"month_utc": key, "expected_open_slots": len(expected_month),
                  "observed_valid_slots": len(rows), "missing_open_slots": len(missing),
                  "max_contiguous_missing_slots": longest_missing,
                  "coverage_fraction": len(rows)/len(expected_month) if len(expected_month) else None,
                  "invalid_ohlc": int(original.invalid_ohlc.sum()), "off_grid": int(original.off_grid.sum()),
                  "duplicate_rows": int(original.duplicate_rows.sum()), "outside_session": int(original.outside_session.sum()),
                  "contiguous_returns": len(returns), "zero_close_return_fraction": fraction(returns.eq(0)),
                  "flat_candle_fraction": fraction(rows.flat), "median_range_bps": quantile(rows.range_bps,.5),
                  "p95_range_bps": quantile(rows.range_bps,.95),
                  "p95_abs_return_bps": quantile(returns.abs(),.95),
                  "max_abs_return_bps": quantile(returns.abs(),1),
                  "p95_abs_open_gap_bps": quantile(open_gap,.95),
                  "abs_return_at_least_20bps": int(returns.abs().ge(20).sum())}
        for minutes in HORIZONS:
            ties = rows[f"tie_{minutes}"].dropna()
            result[f"exact_expiry_{minutes}m_rows"] = len(ties)
            result[f"exact_expiry_{minutes}m_tie_fraction"] = fraction(ties.astype(bool))
        for decimals in DECIMALS:
            result[f"close_on_{decimals}dp_grid"] = grid_coverage(rows.close, decimals)
            result[f"ohlc_on_{decimals}dp_grid"] = grid_coverage(rows[list(OHLC)].to_numpy().ravel(), decimals)
        if result["coverage_fraction"] is not None and result["coverage_fraction"] < .95:
            flags.append({"month_utc": key, "kind": "coverage_below_95pct", "value": result["coverage_fraction"]})
        comparable = len(expected_month) >= 1000 and len(rows) >= 800
        if comparable and previous:
            for name in ("median_range_bps", "p95_abs_return_bps", "p95_abs_open_gap_bps"):
                before, after = previous[name], result[name]
                if before is not None and after is not None and min(before, after) > 0:
                    ratio = after/before
                    if ratio >= 2 or ratio <= .5:
                        flags.append({"month_utc": key, "previous_month": previous["month_utc"],
                                      "kind": "twofold_change", "metric": name, "ratio": ratio})
            for name in ("zero_close_return_fraction", "flat_candle_fraction",
                         *(f"exact_expiry_{m}m_tie_fraction" for m in HORIZONS)):
                before, after = previous[name], result[name]
                if before is not None and after is not None and abs(after-before) >= .05:
                    flags.append({"month_utc": key, "previous_month": previous["month_utc"],
                                  "kind": "fraction_shift", "metric": name, "change": after-before})
            for prefix in ("close", "ohlc"):
                shifts = [(decimals, result[f"{prefix}_on_{decimals}dp_grid"]-previous[f"{prefix}_on_{decimals}dp_grid"])
                          for decimals in DECIMALS]
                decimals, change = max(shifts, key=lambda v: abs(v[1]))
                if abs(change) >= .15:
                    flags.append({"month_utc": key, "previous_month": previous["month_utc"],
                                  "kind": "observed_grid_shift", "metric": prefix, "decimals": decimals, "change": change})
        previous = result if comparable else None
        monthly.append(result)
    report = {"research_only": True, "source": "twelvedata", "start": start.isoformat(),
              "end_exclusive": end.isoformat(), "raw_rows": len(raw), "defects": defects,
              "structural_errors": any(defects[k]>0 for k in ("invalid_timestamp","invalid_ohlc","duplicate_rows","off_grid")),
              "expected_open_slots": len(expected), "observed_valid_slots": len(valid),
              "coverage_fraction": len(valid)/len(expected) if len(expected) else None,
              "monthly": monthly, "flags": flags,
              "note": "Conventional FX calendar includes possible holidays; decimal-grid compatibility is not a known tick size. "
                      "Distribution shifts and large moves are investigation flags, not proof of provider errors. "
                      "No bid/ask spread or quote equivalence is observable from these OHLC candles."}
    return report, valid[["timestamp", *OHLC]]
