"""
Market cycle tools for the Nifty 50 index.

LangChain tools that compute the core price-structure signals (ZigZag, Schaff Trend
Cycle, trend context; see cycle_signals.py), the Equity Risk Premium and index
valuation, and money-supply liquidity, then combine them into one weighted-evidence
classification (phase, confidence, transition risk).

The US 10Y-2Y yield curve slope and the India-US yield spread belong to the Macro
Agent (get_indian_macro_indicators) and are not recomputed here, so two agents never
fetch the same series and disagree.
"""

import contextvars
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv
from langchain_core.tools import tool

from shankh.agents.market.cycle_signals import (
    CycleClassification,
    EvidenceItem,
    HysteresisState,
    classify_cycle,
    classify_cycle_stateful,
    compute_stc,
    compute_trend_context,
    compute_zigzag,
)

# Loaded at import so every entry point (the dashboard, scripts/build_universe_cycle_data.py,
# the GitHub Actions job, a plain CLI run) reads a local .env's FMP_API_KEY and
# FRED_API_KEY. override=False (the default) keeps a real environment variable, such as
# a CI secret, ahead of anything in .env.
load_dotenv(Path(__file__).resolve().parents[4] / ".env")

from shankh.agents.market.log_safety import redact_secrets

logger = logging.getLogger(__name__)

# Per-session API key override, so a UI (e.g. the Streamlit sidebar) can supply keys at
# runtime instead of requiring them in the server's .env. A ContextVar is used rather
# than os.environ because the dashboard serves concurrent users and a process-wide
# variable would leak one viewer's key into another's request. Streamlit runs each
# browser session on its own thread, which a ContextVar isolates.
_fmp_key_override: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar("fmp_key_override", default=None)
_fred_key_override: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar("fred_key_override", default=None)


def set_session_api_keys(fmp_api_key: Optional[str] = None, fred_api_key: Optional[str] = None) -> None:
    """
    Set API keys for the current session/thread only; called once per script run by a
    UI such as scripts/cycle_dashboard.py. None leaves an existing override unchanged;
    "" clears it and falls back to the environment variable.
    """
    if fmp_api_key is not None:
        _fmp_key_override.set(fmp_api_key or None)
    if fred_api_key is not None:
        _fred_key_override.set(fred_api_key or None)


def _get_fmp_api_key() -> Optional[str]:
    return _fmp_key_override.get() or os.getenv("FMP_API_KEY")


def _get_fred_api_key() -> Optional[str]:
    return _fred_key_override.get() or os.getenv("FRED_API_KEY")

# Consecutive daily readings before a phase change is confirmed for the Nifty 50 index.
# scripts/calibrate_min_dwell.py chose 5 readings at a 3-day step (selected on 2018-2020,
# confirmed on 2021-2023, not re-tuned on the 2024+ slice), a 15-day wait. The live path
# takes one reading per price day, so the same wait is 15 readings. The per-stock
# universe uses 14 (universe_cycle._HYSTERESIS_MIN_DWELL).
_HYSTERESIS_MIN_DWELL = 15

# Live phase-confirmation state persists across calls to get_market_cycle_synthesis in a
# small JSON file next to the daily universe data. The scheduled build advances it once
# per price day and commits it, so a redeployed dashboard starts from the committed state.
# MARKET_CYCLE_DATA_DIR redirects it for tests and smoke runs, as it does the universe files.
_REPO_ROOT = Path(__file__).resolve().parents[4]
_STATE_DIR = (Path(os.environ["MARKET_CYCLE_DATA_DIR"]) if os.environ.get("MARKET_CYCLE_DATA_DIR")
              else _REPO_ROOT / "data" / "universe_cycle")
_STATE_FILE = _STATE_DIR / "index_state.json"


def _load_hysteresis_state() -> "tuple[HysteresisState, Optional[str], bool]":
    """Return (state, last date, readable). A missing file is a first run. An unreadable file
    is reported as not readable so the caller does not overwrite it; it may be recoverable
    from git."""
    if not _STATE_FILE.exists():
        return HysteresisState(), None, True
    try:
        payload = json.loads(_STATE_FILE.read_text(encoding="utf-8"))
        state = HysteresisState(
            confirmed_phase=payload.get("confirmed_phase"),
            candidate_phase=payload.get("candidate_phase"),
            candidate_count=payload.get("candidate_count", 0),
        )
        return state, payload.get("as_of_date"), True
    except Exception as exc:
        logger.warning("Persisted Nifty 50 phase state is unreadable (%s); using the raw reading and "
                       "leaving the file untouched.", redact_secrets(exc))
        return HysteresisState(), None, False


def _save_hysteresis_state(state: HysteresisState, as_of_date: str) -> None:
    _STATE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "confirmed_phase": state.confirmed_phase,
        "candidate_phase": state.candidate_phase,
        "candidate_count": state.candidate_count,
        "as_of_date": as_of_date,
    }
    tmp = _STATE_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, _STATE_FILE)  # atomic: a crash mid-write cannot leave a truncated file


def _classify_with_persisted_hysteresis(evidence: List[EvidenceItem], as_of_date: str) -> CycleClassification:
    """
    Hysteresis-confirmed classification using state persisted across calls. The dwell
    count advances at most once per distinct `as_of_date`, so a second call on the same
    trading day (e.g. a dashboard refresh) does not count that day twice.
    """
    state, last_date, readable = _load_hysteresis_state()

    if as_of_date != "unavailable" and as_of_date != last_date and readable:
        classification, new_state = classify_cycle_stateful(evidence, state, min_dwell=_HYSTERESIS_MIN_DWELL)
        _save_hysteresis_state(new_state, as_of_date)
        return classification

    # Same trading day as the last update, date unavailable, or state file unreadable:
    # report the already confirmed phase without advancing hysteresis.
    raw = classify_cycle(evidence)
    return CycleClassification(
        cycle_phase=state.confirmed_phase or raw.cycle_phase,
        cycle_confidence=raw.cycle_confidence,
        transition_risk=raw.transition_risk,
        transition_watch=raw.transition_watch,
        composite_score=raw.composite_score,
        evidence=raw.evidence,
        pending_phase=state.candidate_phase,
        dwell_progress=f"{state.candidate_count}/{_HYSTERESIS_MIN_DWELL}" if state.candidate_phase else None,
    )


_HTTP_TIMEOUT = 10.0
# The 200DMA needs 200 bars and its percentile score needs 252 more of own history: about
# 452 trading bars, roughly 660 calendar days, plus margin. A 420-day request yielded only
# 221 bars and fell back to the linear trend score.
_INDEX_HISTORY_DAYS = 800


def _fetch_index_ohlcv(days: int = _INDEX_HISTORY_DAYS) -> Optional[pd.DataFrame]:
    """Fetch daily Nifty 50 OHLCV: FMP if a key is configured, otherwise yfinance."""
    fmp_api_key = _get_fmp_api_key()

    if fmp_api_key:
        try:
            url = (
                "https://financialmodelingprep.com/api/v3/historical-price-full/%5ENSEI"
                f"?timeseries={days}&apikey={fmp_api_key}"
            )
            res = requests.get(url, timeout=_HTTP_TIMEOUT).json()
            rows = res.get("historical", []) if isinstance(res, dict) else []
            if rows:
                df = pd.DataFrame(rows)[["date", "open", "high", "low", "close", "volume"]]
                df["date"] = pd.to_datetime(df["date"])
                df = df.sort_values("date").reset_index(drop=True)
                if len(df) >= 200:
                    return df
        except Exception as exc:
            logger.warning("FMP index OHLCV fetch failed: %s. Falling back to yfinance.", redact_secrets(exc))

    try:
        hist = yf.Ticker("^NSEI").history(period=f"{days}d", interval="1d").dropna(subset=["Close"])
        if not hist.empty:
            df = hist.reset_index()[["Date", "Open", "High", "Low", "Close", "Volume"]]
            df.columns = ["date", "open", "high", "low", "close", "volume"]
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
            df = df.sort_values("date").reset_index(drop=True)
            if len(df) >= 200:
                return df
    except Exception as exc:
        logger.warning("yfinance index OHLCV fallback failed: %s", redact_secrets(exc))

    return None


@tool
def get_cycle_price_structure() -> str:
    """
    Compute the Cycle Agent's own price-structure signals: ZigZag swing structure,
    Schaff Trend Cycle (STC) momentum, and 50/200-day trend context on the Nifty 50 index.

    This is the core tier: it has no dependency on other agents and forms the base of
    the cycle classification.

    Returns:
        JSON string with per-signal readings/scores and a Core-only phase classification.
    """
    df = _fetch_index_ohlcv()
    if df is None:
        return json.dumps(
            {"error": "Could not retrieve Nifty 50 index OHLCV from FMP or yfinance.", "status": "unavailable"},
            indent=2,
        )

    zz = compute_zigzag(df)
    stc = compute_stc(df["close"])
    trend = compute_trend_context(df["close"])

    evidence = [
        EvidenceItem("zigzag", "core", zz.structure, zz.score, zz.note),
        EvidenceItem("stc", "core", f"{stc.value} ({stc.direction})", stc.score, stc.note),
        EvidenceItem("trend_context", "core", f"{trend.price_vs_sma200_pct:+.1f}% vs 200DMA", trend.score, trend.note),
    ]
    # Raw (stateless, unfiltered) read: this tool is a component breakdown, and the
    # reported phase comes from get_market_cycle_synthesis through the persisted
    # hysteresis filter. The output field is named "_raw" because the two can differ
    # while a phase change is pending.
    classification = classify_cycle(evidence)

    result = {
        "as_of_date": str(df["date"].iloc[-1].date()),
        "core_signals": {
            "zigzag": {"structure": zz.structure, "score": zz.score, "note": zz.note, "recent_swings": zz.pivots},
            "stc": {"value": stc.value, "direction": stc.direction, "score": stc.score, "note": stc.note},
            "trend_context": {
                "price_vs_sma200_pct": trend.price_vs_sma200_pct,
                "sma50_vs_sma200_pct": trend.sma50_vs_sma200_pct,
                "score": trend.score,
                "note": trend.note,
            },
        },
        "core_only_cycle_phase_raw": classification.cycle_phase,
        "core_only_confidence": classification.cycle_confidence,
        "core_only_composite_score": classification.composite_score,
        "note": "This is the raw, un-hysteresised instantaneous read from Core signals only. "
                "It can legitimately differ from get_market_cycle_synthesis's cycle_phase, which is "
                "the hysteresis-confirmed source of truth.",
    }
    return json.dumps(result, indent=2)


def _compute_pe_percentile(current_pe: float, historical_pe: Optional[List[float]]) -> Any:
    """
    Percentile rank of `current_pe`: the percentage of `historical_pe` that is <= it.
    Pure function; see tests/unit/test_cycle_tools.py::test_compute_pe_percentile_*.

    Returns "insufficient_data" with fewer than 252 historical points (about one
    trading year). A true 10-year percentile needs far more; 252 is the floor below
    which a percentile is not meaningful.
    """
    if not historical_pe or len(historical_pe) < 252:
        return "insufficient_data"
    arr = np.array(historical_pe, dtype=float)
    return round(float((arr <= current_pe).mean() * 100.0), 1)


def _fetch_historical_pe_series() -> Optional[List[float]]:
    """
    Historical Nifty 50 P/E series (about 10 years) for the valuation percentile.

    Not implemented: no free, machine-readable index-level historical P/E source has
    been validated. FMP's ratios endpoints are per company, not per index. Returns None,
    which makes the percentile report "insufficient_data" instead of a synthetic
    estimate. NSE India's public historical P/E, P/B and dividend-yield archive is the
    likely source but would be an undocumented scrape, so it needs a build-vs-buy
    decision first.
    """
    return None


@tool
def get_market_cycle_metrics() -> str:
    """
    Fetch market cycle valuation metrics: Equity Risk Premium (ERP) and index valuation
    percentiles for Nifty 50 (P/E, P/B, Dividend Yield vs 10-year history).

    Returns:
        JSON string containing valuation percentiles, ERP spread, and per-field data
        source labels (LIVE vs FALLBACK_BENCHMARK) so downstream consumers know which
        figures are real-time and which are static placeholders pending a data source.
    """
    fmp_api_key = _get_fmp_api_key()

    pe_ratio, pe_source = 22.40, "FALLBACK_BENCHMARK"
    pb_ratio, pb_source = 3.85, "FALLBACK_BENCHMARK"
    div_yield, div_source = 1.25, "FALLBACK_BENCHMARK"
    india_10y_yield, yield_source = 7.02, "FALLBACK_BENCHMARK"

    if fmp_api_key:
        try:
            url = f"https://financialmodelingprep.com/api/v3/quote/%5ENSEI?apikey={fmp_api_key}"
            res = requests.get(url, timeout=_HTTP_TIMEOUT).json()
            if isinstance(res, list) and len(res) > 0:
                pe_val = res[0].get("pe")
                if pe_val and float(pe_val) > 0.0:
                    pe_ratio, pe_source = round(float(pe_val), 2), "LIVE_FMP"
        except Exception as exc:
            logger.warning("FMP Nifty quote API failed: %s. Using benchmark proxy.", redact_secrets(exc))

        try:
            ratios_url = (
                f"https://financialmodelingprep.com/api/v3/ratios-ttm/%5ENSEI?apikey={fmp_api_key}"
            )
            res = requests.get(ratios_url, timeout=_HTTP_TIMEOUT).json()
            if isinstance(res, list) and len(res) > 0:
                pb_val = res[0].get("priceToBookRatioTTM")
                dy_val = res[0].get("dividendYieldTTM")
                if pb_val and float(pb_val) > 0.0:
                    pb_ratio, pb_source = round(float(pb_val), 2), "LIVE_FMP"
                if dy_val is not None:
                    div_yield, div_source = round(float(dy_val) * 100.0, 2), "LIVE_FMP"
        except Exception as exc:
            logger.warning("FMP ratios-ttm API failed: %s. Using benchmark proxy for P/B and yield.", redact_secrets(exc))

    fred_api_key = _get_fred_api_key()
    if fred_api_key:
        try:
            from fredapi import Fred

            fred = Fred(api_key=fred_api_key)
            in_series = fred.get_series("INDIRLTLT01STM")
            if not in_series.empty:
                india_10y_yield, yield_source = round(float(in_series.dropna().iloc[-1]), 2), "LIVE_FRED"
        except Exception as exc:
            logger.warning("FRED India 10Y fetch failed: %s", redact_secrets(exc))

    earnings_yield = round((1.0 / pe_ratio) * 100.0, 2)
    erp_percent = round(earnings_yield - india_10y_yield, 2)

    # A real percentile against historical Nifty P/E. Until _fetch_historical_pe_series
    # has a source this reports "insufficient_data" rather than a fabricated figure,
    # the same policy as bank credit growth in get_liquidity_and_credit_cycle.
    pe_percentile = _compute_pe_percentile(pe_ratio, _fetch_historical_pe_series())

    erp_score = float(max(-1.0, min(1.0, erp_percent / 2.0)))

    result = {
        "cycle_phase": None,  # populated by get_market_cycle_synthesis, not this tool
        "index_valuations": {
            "nifty_pe_ratio": pe_ratio,
            "nifty_pe_data_source": pe_source,
            "nifty_pb_ratio": pb_ratio,
            "nifty_pb_data_source": pb_source,
            "dividend_yield_percent": div_yield,
            "dividend_yield_data_source": div_source,
            "pe_10y_historical_percentile": pe_percentile,
        },
        "equity_risk_premium": {
            "index_earnings_yield_percent": earnings_yield,
            "india_10y_gsec_yield_percent": india_10y_yield,
            "india_10y_gsec_data_source": yield_source,
            "equity_risk_premium_spread_percent": erp_percent,
            "erp_score": round(erp_score, 3),
            "valuation_attractiveness": (
                "ATTRACTIVE" if erp_percent >= 0.5 else "EXPENSIVE_ELEVATED_RISK"
            ),
        },
    }

    return json.dumps(result, indent=2)


@tool
def get_liquidity_and_credit_cycle() -> str:
    """
    Fetch systemic money supply growth and central bank liquidity stance.

    Bank credit growth YoY % has no clean free India data source (RBI fortnightly
    releases are not machine-readable through a stable free API), so it is reported as
    'insufficient_data' rather than estimated.

    Returns:
        JSON string containing M3 money supply growth YoY %, credit cycle status
        (or insufficient_data), and RBI liquidity stance.
    """
    fred_api_key = _get_fred_api_key()
    m3_growth_yoy: Optional[float] = None
    m3_source = "UNAVAILABLE"

    if fred_api_key:
        try:
            from fredapi import Fred

            fred = Fred(api_key=fred_api_key)
            m3_series = fred.get_series("MYAGM3INM189N")
            clean_m3 = m3_series.dropna()
            if len(clean_m3) >= 13:
                latest = float(clean_m3.iloc[-1])
                prev = float(clean_m3.iloc[-13])
                m3_growth_yoy = round(((latest - prev) / prev) * 100.0, 2)
                m3_source = "LIVE_FRED"
        except Exception as exc:
            logger.warning("FRED M3 series failed: %s", redact_secrets(exc))

    if m3_growth_yoy is not None:
        liquidity_score = float(max(-1.0, min(1.0, (m3_growth_yoy - 9.0) / 6.0)))
        credit_cycle_status = "EXPANSIONARY_LIQUIDITY" if m3_growth_yoy > 9.0 else "TIGHT_LIQUIDITY"
    else:
        liquidity_score = 0.0
        credit_cycle_status = "insufficient_data"

    result = {
        "bank_credit_growth_yoy_percent": "insufficient_data",
        "bank_credit_growth_note": "No stable free India bank-credit-growth API is wired; needs a build-vs-buy decision.",
        "m3_money_supply_growth_yoy_percent": m3_growth_yoy if m3_growth_yoy is not None else "insufficient_data",
        "m3_data_source": m3_source,
        "credit_cycle_status": credit_cycle_status,
        "liquidity_score": round(liquidity_score, 3),
        "rbi_monetary_policy_stance": "WITHDRAWAL_OF_ACCOMMODATION",
        "rbi_stance_data_source": "FALLBACK_BENCHMARK",
    }

    return json.dumps(result, indent=2)


_EARNINGS_BASKET = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "SBIN.NS", "BAJFINANCE.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "MARUTI.NS", "SUNPHARMA.NS", "TITAN.NS",
]


@tool
def get_index_earnings_momentum() -> str:
    """
    Fetch aggregate YoY quarterly earnings growth across a representative large-cap
    basket, as a proxy for index-level earnings momentum (the 4th cycle pillar
    alongside valuation, momentum, and liquidity).

    No free index-level earnings-revision API is available, so this averages yfinance's
    per-stock quarterly earnings growth across a fixed basket of 15 large-cap names
    (financials, IT, energy, autos, consumer). No API key is required.

    Returns:
        JSON string with mean YoY earnings growth %, basket coverage, and a score.
        Reports insufficient_data if fewer than 5 of the 15 basket names return data.
    """
    growth_rates: List[float] = []

    for ticker_symbol in _EARNINGS_BASKET:
        try:
            info = yf.Ticker(ticker_symbol).get_info()
            growth = info.get("earningsQuarterlyGrowth")
            if growth is not None and isinstance(growth, (int, float)):
                growth_rates.append(float(growth))
        except Exception as exc:
            logger.warning("yfinance earnings growth fetch failed for %s: %s", ticker_symbol, redact_secrets(exc))

    coverage = len(growth_rates)
    if coverage < 5:
        return json.dumps(
            {
                "earnings_momentum_yoy_percent": "insufficient_data",
                "basket_coverage": f"{coverage}/{len(_EARNINGS_BASKET)}",
                "note": "Fewer than 5 of 15 basket names returned earnings data.",
            },
            indent=2,
        )

    mean_growth_pct = round(float(np.mean(growth_rates)) * 100.0, 2)
    earnings_score = float(max(-1.0, min(1.0, mean_growth_pct / 20.0)))

    result = {
        "earnings_momentum_yoy_percent": mean_growth_pct,
        "basket_coverage": f"{coverage}/{len(_EARNINGS_BASKET)}",
        "earnings_score": round(earnings_score, 3),
        "data_source": "LIVE_YFINANCE_BASKET_PROXY",
        "note": "Equal-weighted average of quarterly YoY earnings growth across a 15-name large-cap basket, not a true float-weighted index figure.",
    }
    return json.dumps(result, indent=2)


@tool
def get_market_cycle_synthesis() -> str:
    """
    Combine Core price-structure signals (ZigZag, STC, trend context), valuation (ERP),
    liquidity (M3 growth), and earnings momentum into a single weighted Market Cycle
    classification — the four pillars (valuation, momentum, liquidity, earnings)
    required by the project brief.

    This is the primary tool for answering "what cycle phase is the market in" — it
    performs the deterministic composite scoring itself so the classification is
    reproducible and backtestable, rather than left to free-form LLM judgment.

    Returns:
        JSON string with cycle_phase, cycle_confidence, transition_risk,
        composite_score, and a structured evidence array citing every signal used.
    """
    price_structure_raw = get_market_cycle_metrics.invoke({})
    liquidity_raw = get_liquidity_and_credit_cycle.invoke({})
    earnings_raw = get_index_earnings_momentum.invoke({})
    valuation = json.loads(price_structure_raw)
    liquidity = json.loads(liquidity_raw)
    earnings = json.loads(earnings_raw)

    df = _fetch_index_ohlcv()
    evidence: List[EvidenceItem] = []

    if df is not None:
        zz = compute_zigzag(df)
        stc = compute_stc(df["close"])
        trend = compute_trend_context(df["close"])
        evidence.extend([
            EvidenceItem("zigzag", "core", zz.structure, zz.score, zz.note),
            EvidenceItem("stc", "core", f"{stc.value} ({stc.direction})", stc.score, stc.note),
            EvidenceItem("trend_context", "core", f"{trend.price_vs_sma200_pct:+.1f}% vs 200DMA", trend.score, trend.note),
        ])
        as_of_date = str(df["date"].iloc[-1].date())
    else:
        as_of_date = "unavailable"
        logger.warning("Index OHLCV unavailable; synthesis proceeding on Supporting tier only (low confidence).")

    erp = valuation["equity_risk_premium"]
    evidence.append(EvidenceItem(
        "erp", "supporting",
        f"{erp['equity_risk_premium_spread_percent']}% ({erp['valuation_attractiveness']})",
        erp["erp_score"],
        "Earnings Yield minus India 10Y G-Sec Yield.",
    ))

    if liquidity["credit_cycle_status"] != "insufficient_data":
        evidence.append(EvidenceItem(
            "liquidity", "supporting",
            f"M3 {liquidity['m3_money_supply_growth_yoy_percent']}% YoY ({liquidity['credit_cycle_status']})",
            liquidity["liquidity_score"],
            "M3 money supply growth YoY vs 9% expansionary threshold.",
        ))

    if earnings.get("earnings_momentum_yoy_percent") != "insufficient_data":
        evidence.append(EvidenceItem(
            "earnings_momentum", "supporting",
            f"{earnings['earnings_momentum_yoy_percent']}% YoY ({earnings['basket_coverage']} basket coverage)",
            earnings["earnings_score"],
            "Equal-weighted average YoY quarterly earnings growth across a 15-name large-cap basket proxy.",
        ))

    if not evidence:
        return json.dumps({"error": "No signals available to classify cycle.", "status": "unavailable"}, indent=2)

    # The reported cycle_phase is hysteresis-confirmed with state persisted in
    # data/universe_cycle/index_state.json, not a raw per-call read. See
    # _classify_with_persisted_hysteresis and cycle_signals.classify_cycle_stateful.
    classification = _classify_with_persisted_hysteresis(evidence, as_of_date)

    result = {
        "as_of_date": as_of_date,
        "market": "NIFTY50",
        "cycle_phase": classification.cycle_phase,
        "cycle_confidence": classification.cycle_confidence,
        "transition_risk": classification.transition_risk,
        "transition_watch": classification.transition_watch,
        "composite_score": classification.composite_score,
        "pending_phase": classification.pending_phase,
        "dwell_progress": classification.dwell_progress,
        "evidence": [
            {"signal": e.signal, "tier": e.tier, "reading": e.reading, "score": e.score, "note": e.note}
            for e in classification.evidence
        ],
        "data_freshness": {
            "price_data": as_of_date,
            "valuation": erp.get("india_10y_gsec_data_source", "unknown"),
            "liquidity": liquidity.get("m3_data_source", "unknown"),
            "earnings": earnings.get("data_source", "insufficient_data"),
        },
    }
    return json.dumps(result, indent=2)
