"""Thin repository layer over the SQLite schema in database/models.py.

Every write here is provenance bookkeeping (companies, sources, evidence,
KMP snapshots) -- no forensic logic lives in this file.
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Optional

from database.models import get_connection


def _now() -> str:
    return dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"


def get_or_create_company(db_path: str, name: str, symbol: str, exchange: str = "",
                           isin: str = "", sector: str = "", industry: str = "") -> int:
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT company_id FROM companies WHERE symbol = ?", (symbol,)).fetchone()
        if row:
            return row["company_id"]
        cur = conn.execute(
            "INSERT INTO companies (name, symbol, exchange, isin, sector, industry, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (name, symbol, exchange, isin, sector, industry, _now()),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def add_source(db_path: str, company_id: int, source_key: str, source_name: str,
                source_type: str = "", document_title: str = "", document_date: str = "",
                url: str = "", document_hash: str = "", page: str = "", section: str = "",
                status: str = "ok") -> int:
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            "INSERT INTO sources (company_id, source_key, source_type, source_name, "
            "document_title, document_date, retrieved_at, url, document_hash, page, section, status) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (company_id, source_key, source_type, source_name, document_title, document_date,
             _now(), url, document_hash, page, section, status),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def add_evidence(db_path: str, company_id: int, agent: str, signal_id: str,
                  observation: str, value: Any = None, period: str = "",
                  confidence: str = "medium", source_id: Optional[int] = None) -> int:
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            "INSERT INTO evidence (source_id, company_id, agent, signal_id, observation, "
            "value, period, confidence, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (source_id, company_id, agent, signal_id, observation, str(value) if value is not None else None,
             period, confidence, _now()),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def record_kmp_snapshot(db_path: str, company_id: int, executives: list[dict]) -> None:
    conn = get_connection(db_path)
    try:
        now = _now()
        for exe in executives:
            conn.execute(
                "INSERT INTO kmp_snapshots (company_id, name, title, retrieved_at) VALUES (?, ?, ?, ?)",
                (company_id, exe.get("name", ""), exe.get("title", ""), now),
            )
        conn.commit()
    finally:
        conn.close()


def get_kmp_history(db_path: str, company_id: int) -> list[dict]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT name, title, retrieved_at FROM kmp_snapshots WHERE company_id = ? "
            "ORDER BY retrieved_at ASC", (company_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def add_communication_observation(db_path: str, company_id: int, speaker_label: str, source_label: str,
                                   total_duration_sec: float, speech_rate_proxy: float,
                                   pause_count: int, pause_ratio: float, raw_features_json: str) -> int:
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            "INSERT INTO communication_observations (company_id, speaker_label, source_label, retrieved_at, "
            "total_duration_sec, speech_rate_proxy, pause_count, pause_ratio, raw_features_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (company_id, speaker_label, source_label, _now(), total_duration_sec, speech_rate_proxy,
             pause_count, pause_ratio, raw_features_json),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_communication_baseline(db_path: str, company_id: int, speaker_label: str) -> list[dict]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM communication_observations WHERE company_id = ? AND speaker_label = ? "
            "ORDER BY retrieved_at ASC", (company_id, speaker_label),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def log_screening_run(db_path: str, company_id: int, agents_run: list[str], signal_count: int) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            "INSERT INTO screening_runs (company_id, run_at, agents_run, signal_count) VALUES (?, ?, ?, ?)",
            (company_id, _now(), ",".join(agents_run), signal_count),
        )
        conn.commit()
    finally:
        conn.close()


def get_last_run(db_path: str, company_id: int) -> Optional[dict]:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM screening_runs WHERE company_id = ? ORDER BY run_at DESC LIMIT 1",
            (company_id,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()
