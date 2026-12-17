# Feature and label conventions

Use build_features on validated, completed 15-minute candles. The timestamp marks the interval start; available_at marks its close. Higher-timeframe values join only after the corresponding interval closes and expire after one interval. Warm-up values remain missing. Indicators use recursive smoothing rather than exact textbook Wilder initialization.

Consolidation is a preliminary rule combining Bollinger width below or equal to its trailing 20th percentile (excluding the current bar), ADX below 20 and RSI between 40 and 60. These thresholds are unvalidated research settings.

Triple barrier labels use symmetric two-ATR barriers around the decision candle close and an eight-candle horizon by default. +1 denotes upper touch, -1 lower touch, 0 expiry. Ambiguous same-bar touches, unresolved gaps and incomplete horizons are excluded. This is a directional target, not yet a consolidation-boundary breakout or executable trade label. Label end timestamps support future purged chronological validation. Never include target or label_end among predictors.

Example:
    from quantintel.research import validate
    from quantintel.features import build_features
    from quantintel.labels import triple_barrier
    frame = validate(raw_candles)
    features = build_features(frame)
    labels = triple_barrier(frame, features.atr)

Six focused tests passed locally using controlled candles and the existing validation/aggregation logic. Real-market performance, full regression suite and database integration remain unverified. Rolling indicators span observed candles across market closures; gap-aware feature policy requires further research.
