"""SQLite schema for the Microcap Forensic Research Agent.

Chosen over PostgreSQL for this build: single local analyst, no concurrent
writers, zero extra services to run. The table shapes mirror the
sources/evidence design in the spec (Section 29) closely enough that a move
to Postgres later is a connection-string change, not a redesign.
"""
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS companies (
    company_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT NOT NULL,
    symbol          TEXT NOT NULL UNIQUE,   -- e.g. SUZLON.NS
    exchange        TEXT,
    isin            TEXT,
    sector          TEXT,
    industry        TEXT,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    source_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    company_id      INTEGER NOT NULL REFERENCES companies(company_id),
    source_key      TEXT NOT NULL,          -- fmp / nse / bse / sebi / mca / company / rating_agency / news
    source_type     TEXT,
    source_name     TEXT NOT NULL,
    document_title  TEXT,
    document_date   TEXT,
    retrieved_at    TEXT NOT NULL,
    url             TEXT,
    document_hash   TEXT,
    page            TEXT,
    section         TEXT,
    status          TEXT DEFAULT 'ok'       -- ok / data_unavailable / authentication_required
);

CREATE TABLE IF NOT EXISTS evidence (
    evidence_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id       INTEGER REFERENCES sources(source_id),
    company_id      INTEGER NOT NULL REFERENCES companies(company_id),
    agent           TEXT NOT NULL,
    signal_id       TEXT NOT NULL,
    observation     TEXT,
    value           TEXT,
    period          TEXT,
    confidence      TEXT,
    created_at      TEXT NOT NULL
);

-- Rolling snapshots so change-over-time detection (KMP turnover, promoter
-- holding drift, etc.) can build a real history from this tool's own usage,
-- since no historical feed exists for these upstream.
CREATE TABLE IF NOT EXISTS kmp_snapshots (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    company_id      INTEGER NOT NULL REFERENCES companies(company_id),
    name            TEXT NOT NULL,
    title           TEXT,
    retrieved_at    TEXT NOT NULL
);

-- Section 20: Management Communication. Only populated when an analyst
-- explicitly points this tool at a real audio/video file -- observable
-- features only, never a sentiment/psychological label. Baseline comparison
-- becomes meaningful once 2+ observations exist for the same speaker.
CREATE TABLE IF NOT EXISTS communication_observations (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    company_id          INTEGER NOT NULL REFERENCES companies(company_id),
    speaker_label       TEXT,
    source_label        TEXT,
    retrieved_at        TEXT NOT NULL,
    total_duration_sec  REAL,
    speech_rate_proxy   REAL,   -- onsets per second of voiced audio
    pause_count         INTEGER,
    pause_ratio         REAL,   -- fraction of total duration that is silence
    raw_features_json   TEXT
);

CREATE TABLE IF NOT EXISTS screening_runs (
    run_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    company_id      INTEGER NOT NULL REFERENCES companies(company_id),
    run_at          TEXT NOT NULL,
    agents_run      TEXT,   -- comma-separated agent names
    signal_count    INTEGER DEFAULT 0
);
"""


def get_connection(db_path: str) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: str) -> None:
    conn = get_connection(db_path)
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()
