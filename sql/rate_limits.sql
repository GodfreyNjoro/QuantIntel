-- Phase 7.1: additive; retain candles, historical checkpoints and daily blocks.
-- Apply with old collectors stopped. Old UTC-minute attempts lack exact
-- timestamps; preserve a conservative two-minute guard from that bucket.
BEGIN;
SELECT pg_advisory_xact_lock(83750021);
CREATE TABLE IF NOT EXISTS twelve_data_rate_events (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    attempted_at timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS twelve_data_rate_events_time_idx
    ON twelve_data_rate_events(attempted_at);
CREATE TABLE IF NOT EXISTS twelve_data_rate_state (
    id integer PRIMARY KEY CHECK (id = 1),
    cooldown_until timestamptz
);
INSERT INTO twelve_data_rate_state (id, cooldown_until)
VALUES (1, (SELECT utc_minute + interval '2 minutes'
            FROM twelve_data_budget WHERE id=1))
ON CONFLICT (id) DO NOTHING;
COMMIT;
