"""Causal features and exact-expiry targets for fixed-time research."""
import numpy as np
import pandas as pd

from quantintel.features import indicators
from quantintel.research import aggregate, validate

HORIZONS = (5, 15, 30, 45, 60)
TIMEFRAMES = (5, 15, 30, 60, 240)
CLASSES = ("DOWN", "TIE", "UP")
BASE_STEP = pd.Timedelta(minutes=5)
FEATURE_VERSION = 1
FEATURE_KEYS = ("return", "roc_10", "volatility_20", "ema20_distance",
                "ema50_distance", "rsi", "adx", "plus_di", "minus_di",
                "atr_relative", "bb_width", "macd_relative", "range_width")
REGIMES = ("consolidating", "bullish", "bearish", "volatile", "mixed")
FEATURE_COLUMNS = tuple(f"m{m}_{key}" for m in TIMEFRAMES for key in FEATURE_KEYS) + (
    "utc_hour_sin", "utc_hour_cos", "weekday_sin", "weekday_cos",
    *(f"regime_{name}" for name in REGIMES),
)


def completed_candles(frame, as_of):
    """Candle opens must be on a UTC grid; never use an unfinished bar."""
    as_of = pd.Timestamp(as_of)
    if as_of.tzinfo is None:
        raise ValueError("as_of must include a timezone")
    if frame.empty:
        raise ValueError("No candles returned")
    if "timestamp" not in frame:
        raise ValueError("Missing timestamp column")
    stamps = frame["timestamp"]
    if not isinstance(stamps.dtype, pd.DatetimeTZDtype):
        explicit = stamps.astype(str).str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True)
        if not explicit.all():
            raise ValueError("Candle timestamps must include explicit UTC offsets")
    f = validate(frame, 5)
    if (f.timestamp > as_of).any():
        raise ValueError("Future-dated candle")
    return f.loc[f.timestamp + BASE_STEP <= as_of].reset_index(drop=True)


def timeframe_features(frame):
    """Feature scales are dimensionless except bounded indicators."""
    c, h, low = frame.close, frame.high, frame.low
    i = indicators(frame)
    up, down = h.diff(), -low.diff()
    plus = up.where((up > down) & (up > 0), 0)
    minus = down.where((down > up) & (down > 0), 0)
    def directional(series):
        return 100 * series.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / i.atr.replace(0, np.nan)
    result = pd.DataFrame({
        "return": i.log_return, "roc_10": i.roc_10,
        "volatility_20": i.volatility_20,
        "ema20_distance": c / c.ewm(span=20, adjust=False, min_periods=20).mean() - 1,
        "ema50_distance": c / i.ema_50 - 1,
        "rsi": i.rsi, "adx": i.adx, "plus_di": directional(plus), "minus_di": directional(minus),
        "atr_relative": i.atr / c, "bb_width": i.bb_width,
        "macd_relative": i.macd / c, "range_width": i.range_width,
    })
    return result.replace([np.inf, -np.inf], np.nan)


def build_ftt_features(frame):
    """Build one row per observed base bar using only completed higher bars.

    Rolling indicators use observed bars across scheduled closures; readiness
    also requires recent contiguous base data and fresh higher intervals.
    """
    f = validate(frame, 5)
    out = f[["timestamp", "close"]].rename(columns={"close": "entry_price"})
    out["decision_at"] = out.timestamp + BASE_STEP
    for minutes in TIMEFRAMES:
        higher = f if minutes == 5 else aggregate(f, minutes, base=5)
        cols = [f"m{minutes}_{key}" for key in FEATURE_KEYS]
        if higher.empty:
            out[cols] = np.nan
            continue
        values = timeframe_features(higher).add_prefix(f"m{minutes}_")
        values["decision_at"] = higher.timestamp + pd.Timedelta(minutes=minutes)
        out = pd.merge_asof(
            out, values, on="decision_at", direction="backward",
            tolerance=pd.Timedelta(minutes=minutes) - pd.Timedelta(nanoseconds=1),
        )
    hour = out.decision_at.dt.hour + out.decision_at.dt.minute / 60
    day = out.decision_at.dt.dayofweek
    out["utc_hour_sin"], out["utc_hour_cos"] = np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24)
    out["weekday_sin"], out["weekday_cos"] = np.sin(2*np.pi*day/7), np.cos(2*np.pi*day/7)
    width = out.m5_bb_width
    lower, upper = (width.shift(1).rolling(100).quantile(q) for q in (.2, .8))
    regime_ready = lower.notna() & upper.notna() & out.m5_adx.notna()
    out["regime"] = np.select(
        [(width >= upper) & regime_ready,
         (out.m5_adx < 20) & (width <= lower),
         (out.m5_adx >= 25) & (out.m5_plus_di > out.m5_minus_di),
         (out.m5_adx >= 25) & (out.m5_minus_di > out.m5_plus_di)],
        ["volatile", "consolidating", "bullish", "bearish"], default="mixed",
    )
    for name in REGIMES:
        out[f"regime_{name}"] = (out.regime == name).astype(float).where(regime_ready)
    contiguous = f.timestamp.diff().eq(BASE_STEP).rolling(12).sum().eq(12)
    out["ready"] = contiguous & np.isfinite(out[list(FEATURE_COLUMNS)]).all(axis=1)
    return out


def exact_expiry_labels(frame, minutes):
    """Compare completed decision close to exact expiration close.

    This is feed-price research, not a platform settlement label. A missing
    intermediate or expiry candle invalidates the entire outcome.
    """
    if minutes not in HORIZONS:
        raise ValueError("Unsupported expiry")
    f = validate(frame, 5)
    steps = minutes // 5
    expiry = f.timestamp.shift(-steps) + BASE_STEP
    decision = f.timestamp + BASE_STEP
    valid = expiry - decision == pd.Timedelta(minutes=minutes)
    delta = f.close.shift(-steps) - f.close
    target = pd.Series(pd.NA, index=f.index, dtype="Int8")
    target.loc[valid] = np.sign(delta.loc[valid]).astype(int) + 1
    return pd.DataFrame({"decision_at": decision, "label_end": expiry.where(valid),
                         "target": target, "expiry_price": f.close.shift(-steps).where(valid)})
