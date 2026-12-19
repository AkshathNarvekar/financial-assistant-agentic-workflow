"""Liquidity/market anomaly detection. Explicitly NOT a prediction module --
every output is a comparison against the ticker's own historical baseline,
never a forward-looking call.
"""
from __future__ import annotations

import statistics
from typing import Optional


def liquidity_and_volume_signals(historical: list[dict], lookback_days: int,
                                  volume_spike_multiple: float, abnormal_price_gap_pct: float) -> dict:
    """`historical` is FMP historical-price-full data, newest-first."""
    if not historical or len(historical) < 10:
        return {"status": "data_unavailable", "reason": "Insufficient price history returned"}

    window = historical[:lookback_days]
    volumes = [d.get("volume", 0) for d in window[1:]]  # exclude current day from baseline
    median_volume = statistics.median(volumes) if volumes else None
    current = window[0]
    current_volume = current.get("volume", 0)
    volume_multiple = round(current_volume / median_volume, 2) if median_volume else None
    volume_spike = bool(volume_multiple is not None and volume_multiple >= volume_spike_multiple)

    zero_volume_days = sum(1 for d in window if d.get("volume", 0) == 0)

    gaps = []
    for i in range(len(window) - 1):
        today, prev = window[i], window[i + 1]
        if prev.get("close"):
            gap_pct = round((today.get("open", prev["close"]) - prev["close"]) / prev["close"] * 100, 2)
            if abs(gap_pct) >= abnormal_price_gap_pct:
                gaps.append({"date": today.get("date"), "gap_pct": gap_pct})

    return {
        "status": "triggered" if (volume_spike or gaps or zero_volume_days > 0) else "not_triggered",
        "lookback_days": lookback_days,
        "median_volume_baseline": median_volume,
        "current_volume": current_volume,
        "current_date": current.get("date"),
        "volume_multiple": volume_multiple,
        "volume_spike": volume_spike,
        "zero_volume_days_in_window": zero_volume_days,
        "abnormal_price_gaps": gaps,
    }
