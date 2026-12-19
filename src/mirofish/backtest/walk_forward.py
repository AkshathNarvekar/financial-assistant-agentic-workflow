"""Walk-forward backtest over the local 20-year history.

Three rules that make the result meaningful rather than decorative:

  1. **No lookahead.** Every as-of date sees only bars dated <= that date. The
     history provider is sliced, not filtered after the fact.
  2. **Local data only.** The network is never touched during a backtest. A live
     API would leak revised/restated data into the past.
  3. **Deterministic path by default.** LLM agents use their rule-based fallbacks
     unless `--with-llm` is passed. Backtesting thousands of dates through a
     language model is expensive and non-reproducible; the deterministic core is
     what you validate first, and the LLM's contribution is measured as a delta
     against it.

Output: a per-date forecast log, headline metrics, and a fitted calibration model.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from mirofish.contracts.market import SymbolSeries

log = logging.getLogger(__name__)


@dataclass
class Forecast:
    """One as-of date's prediction, paired with what actually happened."""

    as_of: str
    regime: str
    direction: str
    direction_score: float
    confidence: float
    predicted_move_pct: float | None
    horizon_days: int
    realised_move_pct: float | None = None
    correct: int | None = None
    benchmark_close: float | None = None
    momentum_12m_pct: float | None = None   # trailing 252-session return (naive baseline input)


class WalkForwardBacktest:
    def __init__(self, config: Any = None, horizon_days: int = 21):
        from mirofish.core.config import get_config

        self.config = config or get_config()
        self.horizon = horizon_days
        self._step = 5
        self.log = logging.getLogger("mirofish.backtest")

    # -- main loop -----------------------------------------------------------
    def run(
        self,
        start: date,
        end: date,
        step_days: int = 5,
        min_history: int = 260,
    ) -> dict[str, Any]:
        from mirofish.providers.local_history import LocalHistoryProvider

        provider = LocalHistoryProvider(self.config)
        if not provider.available:
            raise RuntimeError(
                f"walk-forward backtest requires the local history archive "
                f"({provider.unavailable_reason()}). Point LOCAL_HISTORY_PATH at "
                f"your 20-year dataset."
            )

        benchmark_symbol = self.config.benchmark
        series = provider.fetch_ohlcv(benchmark_symbol)
        if series is None:
            # Fall back to an equal-weight composite of whatever is available.
            series = self._composite(provider)
        if series is None or len(series.bars) < min_history + self.horizon:
            raise RuntimeError(
                "insufficient benchmark history in the local archive for a backtest"
            )

        forecasts = self.forecasts_from_series(
            series, start, end, step_days=step_days, min_history=min_history
        )
        return self._report(forecasts)

    def forecasts_from_series(
        self,
        series: SymbolSeries,
        start: date,
        end: date,
        step_days: int = 5,
        min_history: int = 260,
    ) -> list[Forecast]:
        """Pure walk-forward loop over one price series: no I/O, no persistence.

        Each forecast is made from bars dated <= its as-of date and scored against
        the close `horizon` sessions later.
        """
        self.log.info(
            "backtesting %s from %s to %s (step %dd, horizon %dd) over %d bars",
            series.symbol, start, end, step_days, self.horizon, len(series.bars),
        )

        self._step = max(1, step_days)
        forecasts: list[Forecast] = []
        bars = series.bars
        dates = [b.d for b in bars]

        i = min_history
        while i < len(bars) - self.horizon:
            as_of = dates[i]
            if as_of < start:
                i += 1
                continue
            if as_of > end:
                break

            window = SymbolSeries(symbol=series.symbol, bars=bars[: i + 1])
            forecast = self._forecast(as_of, window)
            if forecast is not None:
                future_close = bars[i + self.horizon].close
                current_close = bars[i].close
                if current_close:
                    realised = (future_close / current_close - 1.0) * 100.0
                    forecast.realised_move_pct = round(realised, 4)
                    forecast.correct = int(
                        (forecast.direction_score > 0 and realised > 0)
                        or (forecast.direction_score < 0 and realised < 0)
                        or (abs(forecast.direction_score) < 1e-9 and abs(realised) < 1.0)
                    )
                forecasts.append(forecast)

            i += step_days

        return forecasts

    # -- forecasting ---------------------------------------------------------
    def _forecast(self, as_of: date, window: SymbolSeries) -> Forecast | None:
        """Deterministic prediction from the rule-based regime classifier.

        This intentionally exercises the same `classify_rule_based` function the
        live Market Regime Agent uses as its prior, so backtest results describe
        the real system rather than a parallel implementation.
        """
        from mirofish.agents.layer3_intelligence.market_regime_agent import (
            classify_rule_based,
        )
        from mirofish.contracts.base import Direction
        from mirofish.contracts.features import FeatureVector
        from mirofish.indicators.momentum import macd, rsi
        from mirofish.indicators.momentum import adx as adx_fn
        from mirofish.indicators.trend import ema
        from mirofish.indicators.volatility import realised_volatility

        bars = window.bars
        if len(bars) < 260:
            return None

        closes = [b.close for b in bars]
        highs = [b.high for b in bars]
        lows = [b.low for b in bars]

        ema200 = ema(closes, 200)
        _, _, macd_hist = macd(closes)

        fv = FeatureVector(
            as_of=as_of,
            benchmark_close=closes[-1],
            ret_1d=_pct(closes, 1),
            ret_5d=_pct(closes, 5),
            ret_21d=_pct(closes, 21),
            ret_63d=_pct(closes, 63),
            ret_252d=_pct(closes, 252),
            rsi_14=rsi(closes, 14),
            macd_hist=macd_hist,
            adx_14=adx_fn(highs, lows, closes, 14),
            realised_vol_21d=realised_volatility(closes, 21),
            dist_from_200ema_pct=(
                (closes[-1] / ema200 - 1.0) * 100.0 if ema200 else None
            ),
        )

        regime, probabilities, _ = classify_rule_based(fv)
        prob = probabilities.get(regime.value, 0.4)

        score = {
            "BULL_TRENDING": 0.8, "RECOVERY": 0.4, "SIDEWAYS": 0.0,
            "HIGH_VOLATILITY": -0.1, "DISTRIBUTION": -0.4, "BEAR_TRENDING": -0.8,
        }.get(regime.value, 0.0)

        vol = fv.realised_vol_21d or 18.0
        horizon_vol = vol * (self.horizon / 252.0) ** 0.5

        return Forecast(
            as_of=as_of.isoformat(),
            regime=regime.value,
            direction=Direction.from_score(score).value,
            direction_score=round(score, 4),
            confidence=round(min(max(prob, 0.05), 0.95), 4),
            predicted_move_pct=round(score * horizon_vol, 4),
            horizon_days=self.horizon,
            benchmark_close=round(closes[-1], 2),
            momentum_12m_pct=fv.ret_252d,
        )

    def _composite(self, provider) -> SymbolSeries | None:
        """Equal-weight composite when no benchmark index is in the archive."""
        symbols = provider.symbols()[:30]
        collected = [s for s in (provider.fetch_ohlcv(sym) for sym in symbols) if s]
        if len(collected) < 5:
            return None

        by_date: dict[date, list[float]] = {}
        for series in collected:
            base = series.bars[0].close or 1.0
            for bar in series.bars:
                by_date.setdefault(bar.d, []).append(bar.close / base * 100.0)

        from mirofish.contracts.market import OHLCVBar

        bars = []
        for d in sorted(by_date):
            level = sum(by_date[d]) / len(by_date[d])
            bars.append(
                OHLCVBar(symbol="COMPOSITE", d=d, open=level, high=level, low=level, close=level)
            )
        self.log.warning(
            "benchmark index not found in the archive; using an equal-weight "
            "composite of %d symbols. Survivorship bias is NOT corrected for.",
            len(collected),
        )
        return SymbolSeries(symbol="COMPOSITE", bars=bars)

    # -- reporting -----------------------------------------------------------
    def _report(self, forecasts: list[Forecast]) -> dict[str, Any]:
        from mirofish.backtest.calibration import fit_best, save_calibrator
        from mirofish.backtest.metrics import compare_to_baselines, summarise_forecasts

        scored = [f for f in forecasts if f.correct is not None]
        if not scored:
            return {"error": "no scoreable forecasts produced", "n": 0}

        confidences = [f.confidence for f in scored]
        correct = [f.correct for f in scored]
        predicted = [f.predicted_move_pct or 0.0 for f in scored]
        realised = [f.realised_move_pct or 0.0 for f in scored]

        metrics = summarise_forecasts(confidences, correct, predicted, realised)

        lag = max(1, -(-self.horizon // self._step))   # ceil(horizon / step)
        baseline = compare_to_baselines(
            [f.direction_score for f in scored],
            confidences,
            [f.momentum_12m_pct for f in scored],
            realised,
            lag=lag,
        )

        by_regime: dict[str, dict[str, Any]] = {}
        for f in scored:
            entry = by_regime.setdefault(f.regime, {"n": 0, "correct": 0})
            entry["n"] += 1
            entry["correct"] += f.correct
        for entry in by_regime.values():
            entry["accuracy"] = round(entry["correct"] / entry["n"], 4)

        calibrator = fit_best(confidences, correct)
        calibration_info: dict[str, Any]
        if calibrator is not None:
            save_calibrator(calibrator, self.config)
            calibration_info = calibrator.to_dict()
        else:
            calibration_info = {
                "fitted": False,
                "reason": (
                    "Either too few samples, or no method improved on the raw "
                    "confidences. The system will continue to report confidence as "
                    "uncalibrated, which is the correct behaviour."
                ),
            }

        report = {
            "n_forecasts": len(scored),
            "period": {"start": scored[0].as_of, "end": scored[-1].as_of},
            "horizon_days": self.horizon,
            "metrics": metrics,
            "baseline_comparison": baseline,
            "accuracy_by_regime": by_regime,
            "calibration": calibration_info,
            "forecasts": [asdict(f) for f in scored],
            "caveats": [
                "Forecasts come from the deterministic rule-based path. LLM agents "
                "were not invoked, so this measures the reproducible core only.",
                "Transaction costs, slippage, and taxes are not modelled.",
                "Overlapping horizons mean forecasts are not independent; treat "
                "significance tests on this sample with caution. Intervals on the "
                "baseline comparison use a block bootstrap, which only "
                "approximately corrects for this.",
                "The baselines are naive on purpose (12-month benchmark momentum "
                "and the always-up base rate). A directional read that cannot "
                "beat them has not shown value.",
            ],
        }
        self._persist(report)
        return report

    def _persist(self, report: dict[str, Any]) -> Path | None:
        try:
            out_dir = self.config.path("storage.processed_dir", "./data/processed")
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"backtest_{report['period']['start']}_{report['period']['end']}.json"
            path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
            log.info("backtest report -> %s", path)
            return path
        except Exception as exc:  # noqa: BLE001
            log.error("could not persist backtest report: %s", exc)
            return None


def _pct(closes: list[float], periods: int) -> float | None:
    if len(closes) <= periods or not closes[-1 - periods]:
        return None
    return round((closes[-1] / closes[-1 - periods] - 1.0) * 100.0, 4)


def default_window(years: int = 15) -> tuple[date, date]:
    end = date.today() - timedelta(days=30)
    return date(end.year - years, 1, 1), end
