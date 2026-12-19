"""DuckDB persistence for prices, features, decisions and the forecast log.

The forecast log is the important one: every run writes its prediction, and
`resolve_forecasts()` later joins realised prices onto it. That table is what
`mirofish backtest --from-log` fits the calibration model from, which is how the
system's confidence becomes meaningful over time rather than by assertion.
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


class DuckDBStore:
    def __init__(self, config: Any = None, path: Path | None = None):
        from mirofish.core.config import get_config

        self.config = config or get_config()
        self.path = path or self.config.path("storage.duckdb_path", "./data/mirofish.duckdb")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = None

    # -- connection ----------------------------------------------------------
    @property
    def conn(self):
        if self._conn is None:
            import duckdb

            self._conn = duckdb.connect(str(self.path))
            self._migrate()
        return self._conn

    def _migrate(self) -> None:
        schema_path = Path(__file__).resolve().parent / "schema.sql"
        if not schema_path.exists():
            log.warning("schema.sql not found at %s", schema_path)
            return
        raw = schema_path.read_text(encoding="utf-8")

        # Strip comment lines FIRST, then split. Splitting first and skipping
        # chunks that start with '--' silently discarded the leading comment
        # block together with the CREATE TABLE statement attached to it.
        stripped = "\n".join(
            line for line in raw.splitlines() if not line.strip().startswith("--")
        )

        for statement in stripped.split(";"):
            stmt = statement.strip()
            if not stmt:
                continue
            try:
                self._conn.execute(stmt)
            except Exception as exc:  # noqa: BLE001 - e.g. index on an existing table
                log.warning("migration statement failed: %s ... (%s)", stmt[:70], exc)

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "DuckDBStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- writes --------------------------------------------------------------
    def upsert_ohlcv(self, symbol: str, bars: list[Any], source: str = "unknown") -> int:
        rows = [
            (symbol, b.d, b.open, b.high, b.low, b.close, b.volume, source) for b in bars
        ]
        if not rows:
            return 0
        self.conn.execute("BEGIN")
        try:
            self.conn.executemany(
                """
                INSERT INTO ohlcv (symbol, d, open, high, low, close, volume, source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (symbol, d) DO UPDATE SET
                    open = excluded.open, high = excluded.high, low = excluded.low,
                    close = excluded.close, volume = excluded.volume,
                    source = excluded.source
                """,
                rows,
            )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        return len(rows)

    def bulk_upsert_ohlcv(self, rows: list[tuple], batch_size: int = 200_000) -> int:
        """Vectorized upsert for many symbols at once.

        `upsert_ohlcv` does a Python-level executemany with an ON CONFLICT
        clause per row - fine for one symbol's worth of bars, but a 500-symbol
        x 20-year load means millions of individually conflict-checked
        round-trips through the Python API, which is what made the initial
        archive load take 20+ CPU-minutes. This registers the rows as a
        DataFrame and lets DuckDB do the insert as a single vectorized
        operation (batched to keep memory bounded on very large archives).
        """
        if not rows:
            return 0
        import pandas as pd

        total = 0
        for i in range(0, len(rows), batch_size):
            chunk = rows[i : i + batch_size]
            df = pd.DataFrame(
                chunk,
                columns=["symbol", "d", "open", "high", "low", "close", "volume", "source"],
            )
            self.conn.register("tmp_ohlcv_bulk", df)
            try:
                self.conn.execute(
                    """
                    INSERT INTO ohlcv (symbol, d, open, high, low, close, volume, source)
                    SELECT symbol, d, open, high, low, close, volume, source
                    FROM tmp_ohlcv_bulk
                    ON CONFLICT (symbol, d) DO UPDATE SET
                        open = excluded.open, high = excluded.high, low = excluded.low,
                        close = excluded.close, volume = excluded.volume,
                        source = excluded.source
                    """
                )
            finally:
                self.conn.unregister("tmp_ohlcv_bulk")
            total += len(chunk)
        return total

    def save_run(self, ctx: Any) -> None:
        """Persist features, decision, telemetry and the forecast for one run."""
        from mirofish.contracts.consensus import SwarmConsensusOutput
        from mirofish.contracts.decision import DecisionOutput
        from mirofish.contracts.features import FeatureEngineeringOutput
        from mirofish.contracts.regime import MarketRegimeOutput
        from mirofish.contracts.risk import RiskAssessmentOutput

        features = ctx.optional("feature_engineering", FeatureEngineeringOutput)
        if features is not None:
            self.conn.execute(
                "INSERT OR REPLACE INTO features (run_id, as_of, coverage, payload) "
                "VALUES (?, ?, ?, ?)",
                [
                    ctx.run_id, ctx.as_of, features.feature_coverage,
                    json.dumps(features.features.model_dump(mode="json")),
                ],
            )

        decision = ctx.optional("decision_intelligence", DecisionOutput)
        consensus = ctx.optional("swarm_consensus", SwarmConsensusOutput)
        regime = ctx.optional("market_regime", MarketRegimeOutput)
        risk = ctx.optional("risk_assessment", RiskAssessmentOutput)

        if decision is not None:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO decisions
                    (run_id, as_of, market_stance, conviction, confidence_used,
                     confidence_source, acted, regime, risk_level, overweight, underweight)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    ctx.run_id, ctx.as_of, decision.market_stance.value,
                    decision.conviction, decision.confidence_used,
                    decision.confidence_source, decision.acted,
                    regime.regime.value if regime else None,
                    risk.risk_level if risk else None,
                    # Legacy column names (overweight/underweight) now hold the
                    # sectors leaning STRONGER / WEAKER than the market.
                    ",".join(v.sector for v in decision.sector_views if v.lean.value == "STRONGER"),
                    ",".join(v.sector for v in decision.sector_views if v.lean.value == "WEAKER"),
                ],
            )

            if consensus is not None:
                self.conn.execute(
                    """
                    INSERT INTO forecasts
                        (run_id, as_of, horizon_days, direction, direction_score,
                         raw_confidence, calibrated_confidence, predicted_move_pct)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        ctx.run_id, ctx.as_of, decision.time_horizon_days,
                        consensus.direction.value, consensus.direction.score,
                        consensus.raw_confidence, consensus.calibrated_confidence,
                        None,
                    ],
                )

        for t in ctx.telemetry:
            self.conn.execute(
                """
                INSERT INTO agent_telemetry
                    (run_id, agent_name, agent_id, layer, kind, status, duration_ms,
                     attempts, llm_calls, input_tokens, output_tokens, cost_usd, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    ctx.run_id, t.agent_name, t.agent_id, t.layer, t.kind, t.status,
                    t.duration_ms, t.attempts, t.llm_calls, t.input_tokens,
                    t.output_tokens, t.estimated_cost_usd, t.error,
                ],
            )

    # -- reads ---------------------------------------------------------------
    def load_ohlcv(self, symbol: str, start: date | None = None, end: date | None = None):
        query = "SELECT symbol, d, open, high, low, close, volume FROM ohlcv WHERE symbol = ?"
        params: list[Any] = [symbol]
        if start:
            query += " AND d >= ?"
            params.append(start)
        if end:
            query += " AND d <= ?"
            params.append(end)
        query += " ORDER BY d"
        return self.conn.execute(query, params).fetchall()

    def resolve_forecasts(self, benchmark: str | None = None) -> int:
        """Join realised prices onto open forecasts whose horizon has elapsed.

        This is what makes calibration possible from live runs rather than only
        from the historical backtest.
        """
        benchmark = benchmark or self.config.benchmark
        rows = self.conn.execute(
            "SELECT rowid, as_of, horizon_days, direction_score FROM forecasts "
            "WHERE realised_move_pct IS NULL"
        ).fetchall()

        resolved = 0
        for rowid, as_of, horizon, score in rows:
            prices = self.conn.execute(
                "SELECT d, close FROM ohlcv WHERE symbol = ? AND d >= ? ORDER BY d LIMIT ?",
                [benchmark, as_of, horizon + 1],
            ).fetchall()
            if len(prices) < horizon + 1:
                continue

            start_close = prices[0][1]
            end_close = prices[-1][1]
            if not start_close:
                continue

            realised = (end_close / start_close - 1.0) * 100.0
            correct = int(
                (score > 0 and realised > 0)
                or (score < 0 and realised < 0)
                or (abs(score) < 1e-9 and abs(realised) < 1.0)
            )
            self.conn.execute(
                "UPDATE forecasts SET realised_move_pct = ?, correct = ?, "
                "resolved_at = now() WHERE rowid = ?",
                [round(realised, 4), correct, rowid],
            )
            resolved += 1

        log.info("resolved %d forecasts against realised prices", resolved)
        return resolved

    def calibration_sample(self, min_samples: int = 60) -> tuple[list[float], list[int]]:
        """Resolved forecasts, ready to fit a calibration model from."""
        rows = self.conn.execute(
            "SELECT raw_confidence, correct FROM forecasts "
            "WHERE correct IS NOT NULL AND raw_confidence IS NOT NULL"
        ).fetchall()
        if len(rows) < min_samples:
            log.info("only %d resolved forecasts; need >= %d to calibrate", len(rows), min_samples)
        return [r[0] for r in rows], [int(r[1]) for r in rows]

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {"path": str(self.path)}
        for table in ("ohlcv", "corporate_events", "macro_series", "features", "decisions", "forecasts"):
            try:
                out[table] = self.conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            except Exception:  # noqa: BLE001
                out[table] = None
        return out
