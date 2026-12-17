CREATE TABLE IF NOT EXISTS candles (
    source text NOT NULL,
    symbol text NOT NULL,
    timeframe_minutes integer NOT NULL CHECK (timeframe_minutes > 0),
    candle_time timestamptz NOT NULL,
    open double precision NOT NULL CHECK (open > 0),
    high double precision NOT NULL,
    low double precision NOT NULL CHECK (low > 0),
    close double precision NOT NULL CHECK (close > 0),
    CHECK (high >= greatest(open, close, low)),
    CHECK (low <= least(open, close)),
    PRIMARY KEY (source, symbol, timeframe_minutes, candle_time)
);
CREATE TABLE IF NOT EXISTS trend_observations (
    source text NOT NULL,
    keyword text NOT NULL,
    observed_at timestamptz NOT NULL,
    published_at timestamptz,
    mention_count bigint CHECK (mention_count >= 0),
    PRIMARY KEY (source, keyword, observed_at)
);
