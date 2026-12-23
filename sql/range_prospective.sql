-- Phase 7.7. Separate prospective publication, outcome and recovery ledgers.
-- No changes to pre-existing candle, quota, or Phase 8 prediction tables.
BEGIN;
CREATE TABLE IF NOT EXISTS range_prospective_forecasts (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id text NOT NULL,
    source text NOT NULL DEFAULT 'twelvedata' CHECK(source='twelvedata'),
    symbol text NOT NULL,
    task text NOT NULL CHECK(task IN ('persistence','breakout','direction')),
    lock_sha256 text NOT NULL CHECK(lock_sha256 ~ '^[0-9a-f]{64}$'),
    artifact_sha256 text NOT NULL CHECK(artifact_sha256 ~ '^[0-9a-f]{64}$'),
    input_sha256 text NOT NULL CHECK(input_sha256 ~ '^[0-9a-f]{64}$'),
    forward_start timestamptz NOT NULL,
    forward_end timestamptz NOT NULL,
    decision_at timestamptz NOT NULL,
    snapshot_at timestamptz NOT NULL,
    quality_observed_at timestamptz NOT NULL,
    published_at timestamptz NOT NULL,
    horizon_minutes integer NOT NULL CHECK(horizon_minutes IN (5,15,30,45,60)),
    support double precision NOT NULL CHECK(support>0 AND support<'Infinity'::float8),
    resistance double precision NOT NULL CHECK(resistance>support AND resistance<'Infinity'::float8),
    entry_price double precision NOT NULL CHECK(entry_price BETWEEN support AND resistance),
    probability double precision NOT NULL CHECK(probability BETWEEN 0 AND 1),
    p_prior double precision NOT NULL CHECK(p_prior BETWEEN 0 AND 1),
    p_range_location double precision NOT NULL CHECK(p_range_location BETWEEN 0 AND 1),
    p_geometry_logistic double precision NOT NULL CHECK(p_geometry_logistic BETWEEN 0 AND 1),
    UNIQUE(lock_sha256,decision_at),
    CHECK (decision_at >= forward_start AND decision_at+interval '60 minutes' < forward_end),
    CHECK (decision_at = date_bin(interval '5 minutes',decision_at,'2000-01-01 00:00:00+00'::timestamptz)),
    CHECK (quality_observed_at BETWEEN decision_at AND snapshot_at),
    CHECK (snapshot_at BETWEEN decision_at AND published_at),
    CHECK (published_at BETWEEN decision_at AND decision_at+interval '120 seconds')
);
CREATE INDEX IF NOT EXISTS range_prospective_run_idx ON range_prospective_forecasts(run_id,symbol,decision_at DESC);
CREATE TABLE IF NOT EXISTS range_prospective_outcomes (
    forecast_id bigint PRIMARY KEY REFERENCES range_prospective_forecasts(id),
    resolved_at timestamptz NOT NULL,
    path_sha256 text NOT NULL CHECK(path_sha256 ~ '^[0-9a-f]{64}$'),
    status text NOT NULL CHECK(status IN ('resolved','not_applicable')),
    target smallint CHECK(target IN (0,1)),
    CHECK ((status='resolved' AND target IS NOT NULL) OR (status='not_applicable' AND target IS NULL))
);
CREATE TABLE IF NOT EXISTS range_capture_state (
    run_id text NOT NULL,
    symbol text NOT NULL,
    observed_at timestamptz NOT NULL,
    status text NOT NULL CHECK(status IN ('WAIT','RESEARCH','ERROR')),
    reason text NOT NULL,
    PRIMARY KEY(run_id,symbol)
);
CREATE TABLE IF NOT EXISTS range_recovery_attempts (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    symbol text NOT NULL,
    start_at timestamptz NOT NULL,
    end_at timestamptz NOT NULL,
    attempted_at timestamptz NOT NULL,
    next_retry_at timestamptz NOT NULL,
    status text NOT NULL CHECK(status IN ('claimed','complete','partial','deferred','error')),
    inserted_rows integer NOT NULL DEFAULT 0 CHECK(inserted_rows>=0),
    CHECK (start_at<end_at AND next_retry_at>=attempted_at)
);
CREATE INDEX IF NOT EXISTS range_recovery_recent_idx ON range_recovery_attempts(symbol,attempted_at DESC);
COMMIT;
