"""
Universe-wide market cycle scoring.

Applies the same classifier as the Nifty 50 index path (cycle_signals.classify_cycle_stateful:
axis vote plus minimum-dwell hysteresis) to every NSE-listed equity. The output is a
cross-sectional snapshot of each stock's current phase, not a per-stock historical
backtest. scripts/build_universe_cycle_data.py runs this daily and writes
data/universe_cycle/.

Data sources:
- Ticker universe: NSE's published equity list (archives.nseindia.com EQUITY_L.csv),
  downloaded directly so no extra package is needed.
- OHLCV: yfinance batch download (yf.download, group_by='ticker'), which needs far
  fewer HTTP round trips than one Ticker().history() call per stock.
- Fundamentals (P/E, P/B, dividend yield, earnings growth, sector): FMP first, yfinance
  as fallback, threaded (see _fetch_one_fundamentals). yfinance alone becomes unreliable
  at full-universe scale (~2000+ tickers): Yahoo's crumb-based auth starts returning
  intermittent 401s under sustained concurrent load (~36% of the universe unusable on
  one full run). An FMP key (server .env, or the dashboard sidebar override read by
  cycle_tools._get_fmp_api_key) avoids that for the tickers it covers; with no key,
  yfinance is used for everything.
- Liquidity (M3 growth) and India 10Y G-Sec yield: the same market-wide readings used
  for the index (cycle_tools.get_liquidity_and_credit_cycle and get_market_cycle_metrics),
  shared by every stock.

The valuation percentile is cross-sectional here (this stock's P/E against every other
stock's P/E today), unlike the index's time-series percentile (its P/E against its own
history). The column is named `pe_percentile_vs_universe`, not
`pe_10y_historical_percentile`, so the two are not confused.
"""

import datetime as dt
import json
import logging
import os
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

from shankh.agents.market.cycle_signals import (
    EvidenceItem,
    HysteresisState,
    classify_cycle_stateful,
    compute_candlestick_patterns,
    compute_gann_time_cycles,
    compute_harmonic_patterns,
    compute_stc,
    compute_trend_context,
    compute_zigzag,
)

from shankh.agents.market.log_safety import redact_secrets  # noqa: E402

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[4]
# MARKET_CYCLE_DATA_DIR lets tests and alternative deployments point at a different
# data folder without touching the repo copy.
_DATA_DIR = (Path(os.environ["MARKET_CYCLE_DATA_DIR"]) if os.environ.get("MARKET_CYCLE_DATA_DIR")
             else _REPO_ROOT / "data" / "universe_cycle")
_LATEST_CSV = _DATA_DIR / "latest.csv"
_STATE_FILE = _DATA_DIR / "hysteresis_state.json"
_EXCLUDED_CSV = _DATA_DIR / "excluded.csv"
_FUNDAMENTALS_CACHE = _DATA_DIR / "fundamentals_cache.json"

# Consecutive daily readings before a phase change is confirmed. The earlier value of 5
# was calibrated on the index at one reading every 3 days (scripts/calibrate_min_dwell.py
# --step 3), a 15-day wait, so applying it to daily readings gave a 5-day wait and phases
# changed every ~14 trading days. The 336-stock panel test (scripts/panel_eval.py,
# scripts/output/panel/variants/batch1b.md) selected 14: the smallest wait whose mean
# phase length is >= 60 days in both 2018-2021 and 2022-2024 without lowering the
# forward-return spread. The rule was fixed before the results were run. The Nifty 50
# index path uses 15 (cycle_tools._HYSTERESIS_MIN_DWELL).
_HYSTERESIS_MIN_DWELL = 14
_MIN_HISTORY_BARS = 220     # 200DMA plus margin; shorter histories are skipped
_OHLCV_PERIOD = "2y"
_OHLCV_BATCH_SIZE = 75
# Kept at 8: with 15 workers Yahoo's crumb auth began returning 401s past ~1,000 tickers
# in a full-universe run (a 300-ticker sample was fine).
_FUNDAMENTALS_MAX_WORKERS = 8


_NSE_EQUITY_LIST_URL = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"


def fetch_nse_universe() -> List[str]:
    """Full NSE-listed equity symbol list (yfinance format, '.NS' suffix).

    Reads NSE's published list directly (the file the nsepython package downloads), so
    no extra package is required."""
    import io

    import requests

    try:
        response = requests.get(_NSE_EQUITY_LIST_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        response.raise_for_status()
        listing = pd.read_csv(io.StringIO(response.text))
    except Exception as exc:
        # Fallback to the plain request nsepython makes; NSE sometimes refuses one
        # request shape and accepts the other.
        logger.warning("Direct NSE list download failed (%s); retrying without custom headers.", redact_secrets(exc))
        listing = pd.read_csv(_NSE_EQUITY_LIST_URL)
    symbols = listing["SYMBOL"].astype(str).str.strip()
    return [f"{s}.NS" for s in symbols if s]


_OHLCV_ATTEMPTS = 2
_OHLCV_RETRY_DELAY_SECONDS = 3.0

# Why a listed symbol has no classification. "too_new" describes the company; the other
# two are run failures and must not be reported as "too new".
REASON_TOO_NEW = "too_new"
REASON_DOWNLOAD_FAILED = "download_failed"
REASON_NO_DATA = "no_price_data"
EXCLUDED_REASON_TEXT = {
    REASON_TOO_NEW: "Under about a year of price history, so no 200-day average yet",
    REASON_DOWNLOAD_FAILED: "The price download failed in the last run",
    REASON_NO_DATA: "No price data was returned",
}


def batch_fetch_ohlcv(tickers: List[str], period: str = _OHLCV_PERIOD,
                       batch_size: int = _OHLCV_BATCH_SIZE,
                       failures: Optional[Dict[str, str]] = None) -> Dict[str, pd.DataFrame]:
    """Batched OHLCV download via yf.download (about 9s per 50 tickers), instead of one
    Ticker().history() call per stock.

    A failed chunk is retried once. If `failures` is given it is filled with
    {ticker: REASON_*} for every requested ticker that is not returned, so the caller can
    tell a company that is too new from a failed download."""
    result: Dict[str, pd.DataFrame] = {}
    failed = failures if failures is not None else {}
    for i in range(0, len(tickers), batch_size):
        chunk = tickers[i: i + batch_size]
        data = None
        for attempt in range(1, _OHLCV_ATTEMPTS + 1):
            try:
                data = yf.download(chunk, period=period, interval="1d", group_by="ticker",
                                   threads=True, progress=False, auto_adjust=False)
                break
            except Exception as exc:
                logger.warning("Batch OHLCV download failed for chunk starting %s (attempt %d/%d): %s",
                               chunk[0], attempt, _OHLCV_ATTEMPTS, redact_secrets(exc))
                if attempt < _OHLCV_ATTEMPTS:
                    time.sleep(_OHLCV_RETRY_DELAY_SECONDS)
        if data is None:
            for t in chunk:
                failed[t] = REASON_DOWNLOAD_FAILED
            continue

        for t in chunk:
            try:
                sub = data[t] if len(chunk) > 1 else data
                sub = sub.dropna(subset=["Close"])
                if len(sub) < _MIN_HISTORY_BARS:
                    failed[t] = REASON_TOO_NEW if len(sub) > 0 else REASON_NO_DATA
                    continue
                df = sub.reset_index()[["Date", "Open", "High", "Low", "Close", "Volume"]]
                df.columns = ["date", "open", "high", "low", "close", "volume"]
                df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
                result[t] = df.sort_values("date").reset_index(drop=True)
            except Exception:
                failed[t] = REASON_NO_DATA
        logger.info("OHLCV batch %d-%d: %d/%d tickers usable so far.",
                    i, i + len(chunk), len(result), i + len(chunk))
    return result


class CoverageError(RuntimeError):
    """The run returned too little data to publish."""


def check_coverage(usable: int, universe: int, previous_rows: int, min_ratio: float = 0.9) -> None:
    """Refuse to publish a snapshot that lost a large part of the universe. A flaky download
    should fail the daily job, leaving the previous data in place, instead of committing an
    empty or partial file."""
    if usable <= 0:
        raise CoverageError("No ticker returned usable prices; refusing to publish an empty snapshot.")
    if previous_rows >= 100 and usable < min_ratio * previous_rows:
        raise CoverageError(
            f"Only {usable} tickers returned usable prices, below {min_ratio:.0%} of yesterday's "
            f"{previous_rows}; refusing to publish a partial snapshot.")
    if previous_rows < 100 and universe >= 100 and usable < 0.5 * universe:
        raise CoverageError(f"Only {usable} of {universe} tickers returned usable prices.")


def _coerce_float(value: Any) -> Optional[float]:
    """Convert to a finite float, or None. yfinance's .info occasionally returns numeric
    fields as strings or other non-numeric values for some tickers; those are treated as
    missing data rather than raising."""
    if value is None:
        return None
    try:
        f = float(value)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


_FMP_HTTP_TIMEOUT = 10.0


def yoy_net_income_growth(quarters: list) -> Optional[float]:
    """Year-over-year net-income growth as a fraction (0.25 = +25%), from FMP quarterly
    income statements ordered newest first. Compares the latest quarter with the one four
    quarters earlier and returns None unless that earlier quarter really is about a year
    back (a missing quarter would otherwise silently compare the wrong periods) and has a
    non-zero base. A loss-making base uses its absolute value, so a swing from loss to
    profit reads as growth."""
    if len(quarters) < 5:
        return None
    latest, base = quarters[0], quarters[4]
    try:
        latest_income, base_income = float(latest["netIncome"]), float(base["netIncome"])
        gap_days = (pd.Timestamp(latest["date"]) - pd.Timestamp(base["date"])).days
    except (KeyError, TypeError, ValueError):
        return None
    if not 330 <= gap_days <= 400 or base_income == 0:
        return None
    return (latest_income - base_income) / abs(base_income)


def _fmp_dividend_yield_percent(ratios: dict) -> Optional[float]:
    """Dividend yield as a percentage from an FMP ratios-ttm payload. FMP misspells the
    field (dividendYielTTM, dividendYielPercentageTTM), so the correctly spelled key is
    only a last resort; reading it alone returned nothing and became 0.0."""
    pct = _coerce_float(ratios.get("dividendYielPercentageTTM"))
    if pct is not None:
        return pct
    fraction = _coerce_float(ratios.get("dividendYielTTM"))
    if fraction is None:
        fraction = _coerce_float(ratios.get("dividendYieldTTM"))
    return fraction * 100.0 if fraction is not None else None


def _fetch_one_fundamentals_fmp(ticker: str, fmp_api_key: str) -> Optional[Dict[str, Any]]:
    """
    Fundamentals for one ticker from FMP. The quote and ratios-ttm endpoints are the same
    ones cycle_tools.get_market_cycle_metrics uses for ^NSEI.

    earnings_quarterly_growth is year-over-year net-income growth computed from FMP's
    quarterly income statements (see yoy_net_income_growth), matching yfinance's
    earningsQuarterlyGrowth. FMP's income-statement-growth endpoint is quarter-over-
    quarter and is not used: on live data it flips the sign for RELIANCE (+23% QoQ vs
    -22% YoY) and put 72% of the universe past the +/-20% point where the earnings vote
    saturates.

    Returns None (triggering the yfinance fallback in _fetch_one_fundamentals) if FMP
    returns no usable data for the ticker, e.g. an invalid key, a rate limit, or a
    symbol outside the plan.
    """
    import requests

    try:
        quote_res = requests.get(
            f"https://financialmodelingprep.com/api/v3/quote/{ticker}?apikey={fmp_api_key}",
            timeout=_FMP_HTTP_TIMEOUT,
        ).json()
        if not isinstance(quote_res, list) or not quote_res or "Error Message" in (quote_res or [{}])[0]:
            return None
        quote = quote_res[0]
    except Exception as exc:
        logger.debug("FMP quote failed for %s: %s", ticker, redact_secrets(exc))
        return None

    profile, ratios = {}, {}
    try:
        profile_res = requests.get(
            f"https://financialmodelingprep.com/api/v3/profile/{ticker}?apikey={fmp_api_key}",
            timeout=_FMP_HTTP_TIMEOUT,
        ).json()
        if isinstance(profile_res, list) and profile_res:
            profile = profile_res[0]
    except Exception as exc:
        logger.debug("FMP profile failed for %s: %s", ticker, redact_secrets(exc))
    try:
        ratios_res = requests.get(
            f"https://financialmodelingprep.com/api/v3/ratios-ttm/{ticker}?apikey={fmp_api_key}",
            timeout=_FMP_HTTP_TIMEOUT,
        ).json()
        if isinstance(ratios_res, list) and ratios_res:
            ratios = ratios_res[0]
    except Exception as exc:
        logger.debug("FMP ratios failed for %s: %s", ticker, redact_secrets(exc))

    earnings_growth = None
    try:
        income_res = requests.get(
            f"https://financialmodelingprep.com/api/v3/income-statement/{ticker}"
            f"?period=quarter&limit=5&apikey={fmp_api_key}",
            timeout=_FMP_HTTP_TIMEOUT,
        ).json()
        if isinstance(income_res, list):
            earnings_growth = yoy_net_income_growth(income_res)
    except Exception as exc:
        logger.debug("FMP income statement failed for %s: %s", ticker, redact_secrets(exc))

    return {
        "ticker": ticker,
        "company_name": profile.get("companyName") or quote.get("name") or ticker,
        "sector": profile.get("sector") or "Unknown",
        "pe_ratio": _coerce_float(quote.get("pe")),
        "pb_ratio": _coerce_float(ratios.get("priceToBookRatioTTM")),
        "dividend_yield_percent": _fmp_dividend_yield_percent(ratios),
        "earnings_quarterly_growth": earnings_growth,
        "current_price": _coerce_float(quote.get("price")),
        "source": "FMP",
    }


def _fetch_one_fundamentals_yfinance(ticker: str, retries: int = 2, retry_delay: float = 1.5) -> Optional[Dict[str, Any]]:
    """Fundamentals for one ticker from yfinance, with retries. Under sustained concurrent
    load (~2000+ tickers) Yahoo's crumb auth intermittently returns 401 Invalid Crumb,
    independent of the ticker; a short backoff and retry recovers most of these."""
    import time

    last_exc = None
    for attempt in range(retries + 1):
        try:
            info = yf.Ticker(ticker).get_info()
            return {
                "ticker": ticker,
                "company_name": info.get("shortName") or info.get("longName") or ticker,
                "sector": info.get("sector") or "Unknown",
                "pe_ratio": _coerce_float(info.get("trailingPE")),
                "pb_ratio": _coerce_float(info.get("priceToBook")),
                "dividend_yield_percent": _coerce_float(info.get("dividendYield")) or 0.0,
                "earnings_quarterly_growth": _coerce_float(info.get("earningsQuarterlyGrowth")),
                "current_price": _coerce_float(info.get("currentPrice") or info.get("regularMarketPrice")),
                "source": "yfinance",
            }
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(retry_delay)
    logger.debug("Fundamentals fetch failed for %s after %d attempts: %s", ticker, retries + 1, last_exc)
    return None


def _fetch_one_fundamentals(ticker: str, fmp_api_key: Optional[str] = None,
                             retries: int = 2, retry_delay: float = 1.5) -> Optional[Dict[str, Any]]:
    """FMP first when a key is configured (see cycle_tools._get_fmp_api_key), then yfinance
    for whatever FMP could not cover. The fallback is per ticker, not per field, so a
    stock's numbers never mix two vendors."""
    if fmp_api_key:
        fmp_result = _fetch_one_fundamentals_fmp(ticker, fmp_api_key)
        if fmp_result is not None:
            return fmp_result
    return _fetch_one_fundamentals_yfinance(ticker, retries=retries, retry_delay=retry_delay)


def batch_fetch_fundamentals(tickers: List[str], max_workers: int = _FUNDAMENTALS_MAX_WORKERS,
                              fmp_api_key: Optional[str] = None) -> Dict[str, dict]:
    """Threaded per-ticker fundamentals fetch: FMP first with yfinance fallback (see
    _fetch_one_fundamentals) when fmp_api_key is set, yfinance only otherwise. yfinance
    alone had no errors on a 300-ticker sample but lost ~36% of the universe on one full
    run to intermittent 401s; an FMP key avoids that for the tickers it covers."""
    result: Dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_fetch_one_fundamentals, t, fmp_api_key): t for t in tickers}
        for i, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            if r is not None:
                result[r["ticker"]] = r
            if i % 200 == 0:
                logger.info("Fundamentals: %d/%d tickers processed (%d usable).", i, len(tickers), len(result))
    return result


# ---------------------------------------------------------------------------
# Fundamentals cache
#
# Earnings, book value and dividends change quarterly, so re-fetching all ~2,200 tickers on
# every run (about 80 minutes with FMP) would waste time and, on a private GitHub repo, exceed
# the free monthly Actions allowance. Each weekday refreshes the one-fifth of tickers whose
# slot it is, so every ticker is refreshed about weekly. Price-dependent ratios are rescaled
# to the latest close between refreshes.
# ---------------------------------------------------------------------------
_REFRESH_SLOTS = 5          # weekdays; ticker slot = crc32(ticker) % 5, compared with Mon=0..Fri=4
_REFRESH_MIN_AGE_DAYS = 4   # a slot day only refreshes entries at least this old
_REFRESH_MAX_AGE_DAYS = 8   # safety net: anything older is refreshed on any run
_PRICE_SCALED_FIELDS = ("pe_ratio", "pb_ratio")  # proportional to price at fixed earnings / book value


def _ticker_slot(ticker: str) -> int:
    return zlib.crc32(ticker.encode("utf-8")) % _REFRESH_SLOTS


def _entry_age_days(entry: Optional[dict], today: dt.date) -> Optional[int]:
    try:
        return (today - dt.date.fromisoformat(str(entry["fetched_on"])[:10])).days
    except Exception:
        return None


def select_stale(tickers: List[str], cache: Dict[str, dict], today: dt.date) -> List[str]:
    """Tickers to fetch this run: never fetched, undated, past the safety age, or on their
    refresh slot and old enough. Pure function so the schedule is testable."""
    stale = []
    for ticker in tickers:
        age = _entry_age_days(cache.get(ticker), today)
        if age is None or age >= _REFRESH_MAX_AGE_DAYS:
            stale.append(ticker)
        elif age >= _REFRESH_MIN_AGE_DAYS and _ticker_slot(ticker) == today.weekday():
            stale.append(ticker)
    return stale


def adjust_for_price(fundamentals: Optional[dict], close: Optional[float]) -> Optional[dict]:
    """Rescale price-proportional ratios from the price they were fetched at to today's close.
    P/E and P/B scale with price (earnings and book value unchanged between refreshes);
    dividend yield scales inversely. Returns a copy; leaves the input untouched."""
    if not fundamentals:
        return fundamentals
    adjusted = dict(fundamentals)
    fetched_price = _coerce_float(fundamentals.get("current_price"))
    if not close or close <= 0 or not fetched_price or fetched_price <= 0:
        return adjusted
    ratio = close / fetched_price
    for key in _PRICE_SCALED_FIELDS:
        if adjusted.get(key) is not None:
            adjusted[key] = adjusted[key] * ratio
    if adjusted.get("dividend_yield_percent") is not None:
        adjusted["dividend_yield_percent"] = adjusted["dividend_yield_percent"] / ratio
    adjusted["current_price"] = close
    return adjusted


def seed_cache_from_snapshot(snapshot: pd.DataFrame, fetched_on: str) -> Dict[str, dict]:
    """Rebuild a cache from the last published latest.csv so a first run (or a lost cache)
    refreshes on the normal staggered schedule instead of refetching everything. Only rows
    that had fundamentals are included. `fetched_on` is chosen by the caller rather than
    taken from the snapshot's price date: it is set just old enough for each ticker to
    refresh on its slot day within a week, which avoids an 80-minute full refetch."""
    cache: Dict[str, dict] = {}
    for _, row in snapshot.iterrows():
        source = row.get("fundamentals_source")
        if source not in ("FMP", "yfinance"):
            continue
        growth = _coerce_float(row.get("earnings_quarterly_growth_percent"))
        cache[str(row["ticker"])] = {
            "ticker": str(row["ticker"]),
            "company_name": row.get("company_name"),
            "sector": row.get("sector"),
            "pe_ratio": _coerce_float(row.get("pe_ratio")),
            "pb_ratio": _coerce_float(row.get("pb_ratio")),
            "dividend_yield_percent": _coerce_float(row.get("dividend_yield_percent")),
            "earnings_quarterly_growth": growth / 100.0 if growth is not None else None,
            "current_price": _coerce_float(row.get("close")),
            "source": source,
            "fetched_on": fetched_on,
        }
    return cache


def load_fundamentals_cache() -> Dict[str, dict]:
    """Derived data, so a missing or unreadable file is recoverable: seed from the last
    published snapshot, or start empty (a slow full fetch) if there is none."""
    if _FUNDAMENTALS_CACHE.exists():
        try:
            return json.loads(_FUNDAMENTALS_CACHE.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Fundamentals cache unreadable (%s); rebuilding it from the last snapshot.", redact_secrets(exc))
    if _LATEST_CSV.exists():
        try:
            seeded_on = dt.date.today() - dt.timedelta(days=_REFRESH_MIN_AGE_DAYS)
            return seed_cache_from_snapshot(pd.read_csv(_LATEST_CSV), seeded_on.isoformat())
        except Exception as exc:
            logger.warning("Could not seed the fundamentals cache from %s: %s", _LATEST_CSV, redact_secrets(exc))
    return {}


def save_fundamentals_cache(cache: Dict[str, dict]) -> None:
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _FUNDAMENTALS_CACHE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cache, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, _FUNDAMENTALS_CACHE)


def refresh_fundamentals(tickers: List[str], cache: Dict[str, dict], today: dt.date,
                         max_workers: int = _FUNDAMENTALS_MAX_WORKERS,
                         fmp_api_key: Optional[str] = None) -> tuple:
    """Fetch only the stale tickers, merge them into `cache` (in place) and return
    ({ticker: fundamentals} for every ticker that has any, stats). A failed fetch keeps the
    previous entry, which ages and is retried on every run once past the safety age."""
    stale = select_stale(tickers, cache, today)
    fetched = batch_fetch_fundamentals(stale, max_workers=max_workers, fmp_api_key=fmp_api_key) if stale else {}
    for ticker, fundamentals in fetched.items():
        cache[ticker] = {**fundamentals, "fetched_on": today.isoformat()}
    usable = {t: cache[t] for t in tickers if t in cache}
    stats = {"universe": len(tickers), "refreshed": len(fetched), "failed": len(stale) - len(fetched),
             "reused": len(usable) - len(fetched), "without_fundamentals": len(tickers) - len(usable)}
    return usable, stats


def fetch_and_classify_live(ticker: str) -> Optional[dict]:
    """
    Live classification of one ticker from freshly fetched OHLCV and fundamentals,
    instead of the batch-built `latest.csv`, which is only as current as the last run of
    scripts/build_universe_cycle_data.py.

    Reads the daily universe's confirmation state but never writes it, so the live phase
    follows the snapshot's rules. A symbol outside the daily universe has no state, gets
    the raw reading and is marked confirmation="none". The cross-sectional P/E percentile
    is computed against the last snapshot's P/E distribution, because recomputing it live
    would mean refetching fundamentals for the whole universe; that distribution changes
    little from day to day.
    """
    import yfinance as yf

    from shankh.agents.market.cycle_tools import _get_fmp_api_key, get_liquidity_and_credit_cycle, get_market_cycle_metrics

    yf_ticker = ticker if ticker.endswith((".NS", ".BO")) else f"{ticker}.NS"

    hist = yf.Ticker(yf_ticker).history(period=_OHLCV_PERIOD, interval="1d")
    if hist.empty or len(hist) < _MIN_HISTORY_BARS:
        return None
    hist = hist.dropna(subset=["Close"])  # Yahoo can return a trailing bar with no close (as it did for TCS.NS)
    if len(hist) < _MIN_HISTORY_BARS:
        return None
    ohlcv = hist.reset_index()[["Date", "Open", "High", "Low", "Close", "Volume"]]
    ohlcv.columns = ["date", "open", "high", "low", "close", "volume"]
    ohlcv["date"] = pd.to_datetime(ohlcv["date"]).dt.tz_localize(None)
    ohlcv = ohlcv.sort_values("date").reset_index(drop=True)

    fundamentals = _fetch_one_fundamentals(yf_ticker, fmp_api_key=_get_fmp_api_key())

    try:
        liquidity_raw = json.loads(get_liquidity_and_credit_cycle.invoke({}))
        liquidity_score = liquidity_raw["liquidity_score"] if liquidity_raw.get("credit_cycle_status") != "insufficient_data" else None
        valuation_raw = json.loads(get_market_cycle_metrics.invoke({}))
        india_10y_yield = valuation_raw["equity_risk_premium"]["india_10y_gsec_yield_percent"]
    except Exception as exc:
        logger.warning("Shared macro reading fetch failed for live lookup of %s: %s", ticker, redact_secrets(exc))
        liquidity_score, india_10y_yield = None, None

    pe_percentile = None
    pe_ratio = fundamentals.get("pe_ratio") if fundamentals else None
    if pe_ratio and pe_ratio > 0 and _LATEST_CSV.exists():
        try:
            snapshot_pes = pd.read_csv(_LATEST_CSV)["pe_ratio"].dropna()
            snapshot_pes = snapshot_pes[snapshot_pes > 0]
            if len(snapshot_pes) > 0:
                pe_percentile = round(float((snapshot_pes <= pe_ratio).mean() * 100.0), 1)
        except Exception as exc:
            logger.debug("PE percentile unavailable for %s: %s", yf_ticker, redact_secrets(exc))

    # Start from the daily universe's confirmation state (read-only) so a live row is the
    # snapshot advanced by today's bar and cannot contradict it merely by being unconfirmed.
    try:
        prior_state = _load_state_store().get(yf_ticker)
    except Exception as exc:
        logger.warning("Confirmation state unavailable for live lookup of %s: %s", yf_ticker, redact_secrets(exc))
        prior_state = None
    row = classify_one_stock(yf_ticker, ohlcv, fundamentals, liquidity_score, india_10y_yield, pe_percentile,
                             prior_state=prior_state)
    row.pop("_new_state", None)
    row["is_live"] = True
    row["confirmation"] = "daily state" if prior_state else "none"
    return row


def _load_state_store() -> Dict[str, dict]:
    """Load per-stock confirmation state. A missing file is a first run. An unreadable one
    raises: silently starting fresh would discard every stock's confirmation progress and
    hide a corrupted commit (for example merge-conflict markers in the file)."""
    if not _STATE_FILE.exists():
        return {}
    try:
        return json.loads(_STATE_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(
            f"{_STATE_FILE} exists but cannot be read ({exc}). Restore it from the last good "
            "git commit instead of rebuilding from scratch."
        ) from exc


def _save_state_store(store: Dict[str, dict]) -> None:
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    _STATE_FILE.write_text(json.dumps(store, indent=2), encoding="utf-8")


_PHASE_CHANGES_CSV = _DATA_DIR / "phase_changes.csv"
_PHASE_CHANGE_COLUMNS = ["date", "ticker", "company_name", "sector", "from_phase", "to_phase", "close", "confidence"]
_PHASE_CHANGE_KEEP_DAYS = 90


def detect_phase_change(prior_state: Optional[dict], row: dict) -> Optional[dict]:
    """A phase-change event if this build's confirmed phase differs from the one the
    previous build stored for the same stock; None for a first sighting or no change.
    Uses the hysteresis-confirmed phase, so a still-building (unconfirmed) change is
    not reported as a flip."""
    prior_phase = (effective_prior_state(prior_state, row["as_of_date"]) or {}).get("confirmed_phase")
    if not prior_phase or prior_phase == row["cycle_phase"]:
        return None
    return {
        "date": row["as_of_date"], "ticker": row["ticker"], "company_name": row["company_name"],
        "sector": row["sector"], "from_phase": prior_phase, "to_phase": row["cycle_phase"],
        "close": round(float(row["close"]), 2), "confidence": row["cycle_confidence"],
    }


def append_phase_changes(events: List[dict], path: Path = _PHASE_CHANGES_CSV,
                         keep_days: int = _PHASE_CHANGE_KEEP_DAYS) -> int:
    """Merge `events` into the on-disk feed: de-duplicated (a re-run on the same day
    cannot double-count), trimmed to the last `keep_days`, written atomically. Returns
    the number of rows in the feed afterwards."""
    new = pd.DataFrame(events, columns=_PHASE_CHANGE_COLUMNS)
    if path.exists():
        existing = pd.read_csv(path)
        new = pd.concat([existing, new], ignore_index=True) if len(new) else existing
    if new.empty:
        # Always leave a (possibly header-only) file: the CI job runs `git add` on this
        # path, which fails if the file is missing.
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            new.to_csv(path, index=False)
        return 0
    new["date"] = pd.to_datetime(new["date"])
    new = new.drop_duplicates(subset=["date", "ticker", "from_phase", "to_phase"], keep="last")
    new = new[new["date"] >= new["date"].max() - pd.Timedelta(days=keep_days)]
    new = new.sort_values(["date", "ticker"], ascending=[False, True])
    new["date"] = new["date"].dt.strftime("%Y-%m-%d")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    new.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return len(new)


VALID_PHASES = ("EXPANSION", "DISTRIBUTION", "CONTRACTION", "ACCUMULATION")
# Average daily traded value below which swing and trend signals are unreliable (Rs crore).
THIN_TRADED_VALUE_CR = 1.0


def validate_universe(df: pd.DataFrame) -> tuple:
    """Rows a page can trust, and how many were dropped.

    Drops rows with no valid phase or a non-positive close, and keeps one row per ticker.
    This keeps a damaged data file (half-written CSV, merge-conflict markers, duplicated
    row) from crashing a page or showing one stock twice."""
    before = len(df)
    ok = df["cycle_phase"].isin(VALID_PHASES) & (pd.to_numeric(df["close"], errors="coerce") > 0)
    out = df[ok].drop_duplicates(subset="ticker", keep="last").reset_index(drop=True)
    return out, before - len(out)


_STATE_FIELDS = ("confirmed_phase", "candidate_phase", "candidate_count")


def _state_fields(state: Optional[dict]) -> Optional[dict]:
    if not state:
        return None
    return {k: state.get(k) for k in _STATE_FIELDS}


def effective_prior_state(prior_state: Optional[dict], as_of_date: str) -> Optional[dict]:
    """The state a classification for `as_of_date` must start from.

    Phase confirmation counts consecutive price days. A run on an already processed date
    (a rerun, a manual build after the scheduled one, a holiday that returns the previous
    close) adds no information and must not advance the counters. The stored state keeps
    the state from before its own date (`before`), and a same-date run starts from that
    instead of the already advanced state."""
    if not prior_state:
        return None
    if prior_state.get("as_of_date") == as_of_date:
        return prior_state.get("before")
    return prior_state


def average_traded_value_cr(ohlcv: pd.DataFrame, window: int = 20) -> Optional[float]:
    """Mean daily traded value (close x volume) over the last `window` sessions, in Rs crore.
    A thin-trading guard: the 4% swing rule and the percentile trend are unreliable on
    stocks that barely trade."""
    tail = ohlcv.tail(window)
    if tail.empty or "volume" not in tail:
        return None
    value = float((tail["close"] * tail["volume"]).mean()) / 1e7
    return round(value, 3) if value == value else None


def classify_one_stock(
    ticker: str,
    ohlcv: pd.DataFrame,
    fundamentals: Optional[dict],
    liquidity_score: Optional[float],
    india_10y_yield: Optional[float],
    pe_percentile_vs_universe: Optional[float],
    prior_state: Optional[dict],
) -> dict:
    """Classify one stock. Builds the same EvidenceItem set as the index path
    (cycle_tools.get_market_cycle_synthesis) and runs it through the same
    hysteresis-confirmed classifier."""
    zz = compute_zigzag(ohlcv)
    stc = compute_stc(ohlcv["close"])
    trend = compute_trend_context(ohlcv["close"])
    candles = compute_candlestick_patterns(ohlcv)
    harmonic = compute_harmonic_patterns(ohlcv)
    gann = compute_gann_time_cycles(ohlcv)

    # candlestick, harmonic and gann are computed for the dashboard columns but are not
    # added to `evidence`, matching the index path in cycle_tools.py. The ablation in
    # scripts/evaluate_indicators.py gave DROP for candlestick (noisy, forward returns
    # run backwards) and gann (lift 0.99), and watch-only for harmonic (9 firings, too
    # few to trust).
    evidence: List[EvidenceItem] = [
        EvidenceItem("zigzag", "core", zz.structure, zz.score, zz.note),
        EvidenceItem("stc", "core", f"{stc.value} ({stc.direction})", stc.score, stc.note),
        EvidenceItem("trend_context", "core", f"{trend.price_vs_sma200_pct:+.1f}% vs 200DMA", trend.score, trend.note),
    ]

    pe_ratio = fundamentals.get("pe_ratio") if fundamentals else None
    if pe_ratio and pe_ratio > 0:
        earnings_yield = (1.0 / pe_ratio) * 100.0
        if india_10y_yield is not None:
            erp_percent = earnings_yield - india_10y_yield
            erp_score = float(np.clip(erp_percent / 2.0, -1.0, 1.0))
            evidence.append(EvidenceItem("erp", "supporting", f"{erp_percent:+.2f}%", erp_score,
                                          "Earnings Yield minus India 10Y G-Sec Yield."))

    earnings_growth = fundamentals.get("earnings_quarterly_growth") if fundamentals else None
    if earnings_growth is not None:
        growth_pct = earnings_growth * 100.0
        earnings_score = float(np.clip(growth_pct / 20.0, -1.0, 1.0))
        evidence.append(EvidenceItem("earnings_momentum", "supporting", f"{growth_pct:+.1f}% YoY", earnings_score,
                                      "yfinance quarterly earnings growth for this ticker."))

    if liquidity_score is not None:
        evidence.append(EvidenceItem("liquidity", "supporting", "shared macro M3 reading", liquidity_score,
                                      "Same market-wide M3 growth reading used for the index."))

    as_of_date = str(ohlcv["date"].iloc[-1].date())
    start = effective_prior_state(prior_state, as_of_date)
    state = HysteresisState(
        confirmed_phase=start.get("confirmed_phase") if start else None,
        candidate_phase=start.get("candidate_phase") if start else None,
        candidate_count=(start.get("candidate_count") or 0) if start else 0,
    )
    result, new_state = classify_cycle_stateful(evidence, state, min_dwell=_HYSTERESIS_MIN_DWELL)

    return {
        "ticker": ticker,
        "company_name": (fundamentals or {}).get("company_name", ticker),
        "sector": (fundamentals or {}).get("sector", "Unknown"),
        "as_of_date": as_of_date,
        "close": float(ohlcv["close"].iloc[-1]),
        "cycle_phase": result.cycle_phase,
        "cycle_confidence": result.cycle_confidence,
        "transition_risk": result.transition_risk,
        "pending_phase": result.pending_phase,
        "dwell_progress": result.dwell_progress,
        "composite_score": result.composite_score,
        "zigzag_score": zz.score,
        "stc_score": stc.score,
        "trend_score": trend.score,
        "candlestick_score": candles.score,
        "harmonic_pattern": harmonic.pattern or "",
        "gann_score": gann.score,
        "pe_ratio": pe_ratio,
        "pe_percentile_vs_universe": pe_percentile_vs_universe,
        "pb_ratio": (fundamentals or {}).get("pb_ratio"),
        "dividend_yield_percent": (fundamentals or {}).get("dividend_yield_percent"),
        "earnings_quarterly_growth_percent": (earnings_growth * 100.0) if earnings_growth is not None else None,
        "avg_traded_value_cr": average_traded_value_cr(ohlcv),
        "fundamentals_source": (fundamentals or {}).get("source", "none"),
        "_new_state": {
            "confirmed_phase": new_state.confirmed_phase,
            "candidate_phase": new_state.candidate_phase,
            "candidate_count": new_state.candidate_count,
            "as_of_date": as_of_date,
            "before": _state_fields(start),
        },
    }
