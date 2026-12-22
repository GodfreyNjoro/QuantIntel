-- Phase 8: additive, research-only prediction and exact-expiry outcome ledger.
BEGIN;
CREATE TABLE IF NOT EXISTS live_prediction_cycles (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source text NOT NULL DEFAULT 'twelvedata' CHECK (source = 'twelvedata'),
    symbol text NOT NULL,
    slot_at timestamptz NOT NULL,
    published_at timestamptz NOT NULL CHECK (published_at >= slot_at),
    status text NOT NULL CHECK (status IN ('WAIT', 'RESEARCH')),
    model_sha text CHECK (model_sha IS NULL OR model_sha ~ '^[0-9a-f]{64}$'),
    result jsonb NOT NULL,
    UNIQUE (symbol, slot_at)
);
CREATE TABLE IF NOT EXISTS live_prediction_forecasts (
    cycle_id bigint NOT NULL REFERENCES live_prediction_cycles(id),
    horizon_minutes integer NOT NULL CHECK (horizon_minutes IN (5,15,30,45,60)),
    decision_at timestamptz NOT NULL,
    expiry_at timestamptz NOT NULL,
    entry_price double precision NOT NULL CHECK (entry_price > 0 AND entry_price < 'Infinity'::float8),
    p_down double precision NOT NULL CHECK (p_down BETWEEN 0 AND 1),
    p_tie double precision NOT NULL CHECK (p_tie BETWEEN 0 AND 1),
    p_up double precision NOT NULL CHECK (p_up BETWEEN 0 AND 1),
    paper_decision text NOT NULL CHECK (paper_decision IN ('UP','DOWN','WAIT')),
    payout double precision NOT NULL CHECK (payout > 0 AND payout <= 1),
    tie_return double precision NOT NULL CHECK (tie_return BETWEEN -1 AND 0),
    PRIMARY KEY (cycle_id, horizon_minutes),
    CHECK (expiry_at = decision_at + make_interval(mins => horizon_minutes)),
    CHECK (abs(p_down+p_tie+p_up-1.0) <= 0.00001)
);
CREATE INDEX IF NOT EXISTS live_forecast_expiry_idx ON live_prediction_forecasts(expiry_at);
CREATE TABLE IF NOT EXISTS live_prediction_outcomes (
    cycle_id bigint NOT NULL,
    horizon_minutes integer NOT NULL,
    resolved_at timestamptz NOT NULL,
    status text NOT NULL CHECK (status IN ('settled','missing_data')),
    actual text CHECK (actual IN ('DOWN','TIE','UP')),
    expiry_price double precision CHECK (expiry_price > 0 AND expiry_price < 'Infinity'::float8),
    net_stake_units double precision,
    PRIMARY KEY (cycle_id,horizon_minutes),
    FOREIGN KEY (cycle_id,horizon_minutes) REFERENCES live_prediction_forecasts(cycle_id,horizon_minutes),
    CHECK ((status='settled' AND actual IS NOT NULL AND expiry_price IS NOT NULL)
        OR (status='missing_data' AND actual IS NULL AND expiry_price IS NULL AND net_stake_units IS NULL))
);
COMMIT;
