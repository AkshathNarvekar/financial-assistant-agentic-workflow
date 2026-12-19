"""Liquidity & Market Agent -- Section 17. Real data via FMP historical
price/volume. Anomaly detection against the ticker's own baseline only --
never a prediction of future price/volume.
"""
from __future__ import annotations

import yaml

from data.ingestion import fmp_client
from data.source_registry import fmp_provenance

AGENT_NAME = "market"

with open("config/settings.yaml") as f:
    _MT = yaml.safe_load(f)["market_thresholds"]


def run(company_name: str, symbol: str) -> dict:
    from analysis.market_metrics import liquidity_and_volume_signals

    historical = fmp_client.historical_price(symbol, days=_MT["liquidity_lookback_days"] + 5)
    if not historical:
        return {
            "agent": AGENT_NAME, "company": company_name, "symbol": symbol,
            "status": "data_unavailable",
            "reason": "FMP returned no historical price/volume data for this symbol",
            "signals": [],
        }

    result = liquidity_and_volume_signals(
        historical,
        lookback_days=_MT["liquidity_lookback_days"],
        volume_spike_multiple=_MT["volume_spike_multiple"],
        abnormal_price_gap_pct=_MT["abnormal_price_gap_pct"],
    )

    signal = {
        "signal_id": "MKT-001",
        "name": "Liquidity & Volume Anomaly",
        "status": result.get("status", "data_unavailable"),
        "observation": (
            f"Current volume is {result.get('volume_multiple')}x the {result.get('lookback_days')}-day "
            f"median ({result.get('median_volume_baseline')}); "
            f"{result.get('zero_volume_days_in_window', 0)} zero-volume day(s) in window; "
            f"{len(result.get('abnormal_price_gaps', []))} abnormal price gap(s)."
        ) if result.get("status") != "data_unavailable" else result.get("reason"),
        "calculation": result,
        "threshold": f"Volume >= {_MT['volume_spike_multiple']}x {_MT['liquidity_lookback_days']}-day median, OR any zero-volume day, OR price gap >= {_MT['abnormal_price_gap_pct']}%",
        "confidence": "high" if result.get("status") != "data_unavailable" else None,
        "evidence": [fmp_provenance("Historical Price/Volume", url=fmp_client.source_url("", symbol))],
    }

    return {
        "agent": AGENT_NAME, "company": company_name, "symbol": symbol,
        "status": "complete",
        "signals": [signal],
        "price_history_days": len(historical),
    }
