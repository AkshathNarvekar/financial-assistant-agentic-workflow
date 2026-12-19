-- MiroFish DuckDB schema
-- DuckDB over Postgres because this is an analytical workload on a single node:
-- columnar scans over 20 years of bars, no concurrent writers, zero ops burden.

CREATE TABLE IF NOT EXISTS ohlcv (
    symbol      VARCHAR NOT NULL,
    d           DATE    NOT NULL,
    open        DOUBLE,
    high        DOUBLE,
    low         DOUBLE,
    close       DOUBLE  NOT NULL,
    volume      DOUBLE,
    source      VARCHAR,
    ingested_at TIMESTAMP DEFAULT now(),
    PRIMARY KEY (symbol, d)
);

CREATE INDEX IF NOT EXISTS idx_ohlcv_date ON ohlcv (d);

CREATE TABLE IF NOT EXISTS corporate_events (
    symbol       VARCHAR NOT NULL,
    event_type   VARCHAR NOT NULL,
    event_date   DATE    NOT NULL,
    eps_actual   DOUBLE,
    eps_estimate DOUBLE,
    dividend_amount DOUBLE,
    split_ratio  VARCHAR,
    buyback_value DOUBLE,
    headline     VARCHAR,
    source       VARCHAR,
    ingested_at  TIMESTAMP DEFAULT now()
);

CREATE TABLE IF NOT EXISTS macro_series (
    series_id   VARCHAR NOT NULL,
    d           DATE    NOT NULL,
    value       DOUBLE  NOT NULL,
    unit        VARCHAR,
    source      VARCHAR,
    ingested_at TIMESTAMP DEFAULT now(),
    PRIMARY KEY (series_id, d)
);

-- One row per pipeline run: the feature vector as it stood at that as-of date.
CREATE TABLE IF NOT EXISTS features (
    run_id      VARCHAR NOT NULL,
    as_of       DATE    NOT NULL,
    coverage    DOUBLE,
    payload     JSON    NOT NULL,
    created_at  TIMESTAMP DEFAULT now(),
    PRIMARY KEY (run_id)
);

-- Decisions, kept so realised outcomes can be joined in later for calibration.
CREATE TABLE IF NOT EXISTS decisions (
    run_id            VARCHAR NOT NULL,
    as_of             DATE    NOT NULL,
    market_stance     VARCHAR,
    conviction        DOUBLE,
    confidence_used   DOUBLE,
    confidence_source VARCHAR,
    acted             BOOLEAN,
    regime            VARCHAR,
    risk_level        VARCHAR,
    overweight        VARCHAR,
    underweight       VARCHAR,
    created_at        TIMESTAMP DEFAULT now(),
    PRIMARY KEY (run_id)
);

-- Forecast log: this is the table calibration is fitted from.
CREATE TABLE IF NOT EXISTS forecasts (
    run_id            VARCHAR,
    as_of             DATE NOT NULL,
    horizon_days      INTEGER NOT NULL,
    direction         VARCHAR,
    direction_score   DOUBLE,
    raw_confidence    DOUBLE,
    calibrated_confidence DOUBLE,
    predicted_move_pct DOUBLE,
    realised_move_pct  DOUBLE,
    correct            INTEGER,
    resolved_at        TIMESTAMP
);

CREATE TABLE IF NOT EXISTS agent_telemetry (
    run_id       VARCHAR NOT NULL,
    agent_name   VARCHAR NOT NULL,
    agent_id     INTEGER,
    layer        INTEGER,
    kind         VARCHAR,
    status       VARCHAR,
    duration_ms  DOUBLE,
    attempts     INTEGER,
    llm_calls    INTEGER,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cost_usd     DOUBLE,
    error        VARCHAR,
    created_at   TIMESTAMP DEFAULT now()
);
