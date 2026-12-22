-- Apply after schema.sql. Idempotent migration.
CREATE TABLE IF NOT EXISTS twelve_data_budget (
    id integer PRIMARY KEY CHECK (id = 1),
    utc_day date NOT NULL,
    utc_minute timestamptz NOT NULL,
    daily_used integer NOT NULL CHECK (daily_used >= 0),
    minute_used integer NOT NULL CHECK (minute_used >= 0),
    blocked boolean NOT NULL DEFAULT false
);

CREATE TABLE IF NOT EXISTS twelve_data_backfill (
    symbol text NOT NULL,
    start_at timestamptz NOT NULL,
    end_at timestamptz NOT NULL,
    next_at timestamptz NOT NULL,
    CHECK (start_at <= next_at AND next_at <= end_at),
    PRIMARY KEY (symbol, start_at, end_at)
);

CREATE TABLE IF NOT EXISTS twelve_data_quality (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    symbol text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('historical', 'live')),
    observed_at timestamptz NOT NULL DEFAULT now(),
    report jsonb NOT NULL
);
