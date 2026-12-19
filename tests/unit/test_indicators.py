"""Indicator correctness.

These check mathematical properties that must hold regardless of implementation
(RSI is bounded, a monotonic series pins RSI at its extreme, EMA sits inside the
data range) rather than golden numbers copied from another library, so they stay
meaningful if the implementation changes.
"""

from __future__ import annotations

import pytest

from mirofish.indicators.momentum import adx, macd, rsi
from mirofish.indicators.trend import ema, ema_series, rolling_zscore, sma
from mirofish.indicators.volatility import (
    atr,
    current_drawdown,
    historical_var,
    max_drawdown,
    realised_volatility,
)


class TestSMA:
    def test_basic(self):
        assert sma([1, 2, 3, 4, 5], 5) == 3.0

    def test_uses_last_n_only(self):
        assert sma([100, 100, 1, 2, 3], 3) == 2.0

    def test_insufficient_data_returns_none(self):
        assert sma([1, 2], 5) is None


class TestEMA:
    def test_seeded_with_sma(self):
        values = [10.0] * 20
        assert ema(values, 10) == pytest.approx(10.0)

    def test_within_data_range(self, rising_prices):
        result = ema(rising_prices, 20)
        assert min(rising_prices) <= result <= max(rising_prices)

    def test_reacts_faster_than_long_period(self, rising_prices):
        # In an uptrend the fast EMA must sit above the slow EMA.
        assert ema(rising_prices, 12) > ema(rising_prices, 50)

    def test_series_length(self):
        values = list(range(50))
        assert len(ema_series(values, 10)) == 41

    def test_insufficient_data(self):
        assert ema([1, 2, 3], 20) is None


class TestRSI:
    def test_bounded(self, synthetic_series):
        value = rsi(synthetic_series.closes, 14)
        assert 0.0 <= value <= 100.0

    def test_monotonic_rise_pins_at_100(self, rising_prices):
        assert rsi(rising_prices, 14) == pytest.approx(100.0)

    def test_monotonic_fall_pins_at_0(self, falling_prices):
        assert rsi(falling_prices, 14) == pytest.approx(0.0, abs=1e-6)

    def test_flat_series_is_neutral(self, flat_prices):
        # No gains and no losses: 50 is the only defensible answer, not NaN.
        assert rsi(flat_prices, 14) == 50.0

    def test_insufficient_data(self):
        assert rsi([1, 2, 3], 14) is None


class TestMACD:
    def test_returns_triple(self, synthetic_series):
        line, signal, hist = macd(synthetic_series.closes)
        assert line is not None and signal is not None
        assert hist == pytest.approx(line - signal)

    def test_positive_in_uptrend(self, rising_prices):
        line, _, _ = macd(rising_prices)
        assert line > 0

    def test_negative_in_downtrend(self, falling_prices):
        line, _, _ = macd(falling_prices)
        assert line < 0

    def test_insufficient_data(self):
        assert macd([1.0] * 10) == (None, None, None)


class TestADX:
    def test_bounded(self, synthetic_series):
        bars = synthetic_series.bars
        value = adx([b.high for b in bars], [b.low for b in bars], [b.close for b in bars], 14)
        assert value is None or 0.0 <= value <= 100.0

    def test_strong_trend_scores_high(self):
        closes = [100.0 * (1.01**i) for i in range(120)]
        highs = [c * 1.005 for c in closes]
        lows = [c * 0.995 for c in closes]
        value = adx(highs, lows, closes, 14)
        assert value is not None and value > 25

    def test_insufficient_data(self):
        assert adx([1, 2], [1, 2], [1, 2], 14) is None


class TestVolatility:
    def test_atr_positive(self, synthetic_series):
        bars = synthetic_series.bars
        value = atr([b.high for b in bars], [b.low for b in bars], [b.close for b in bars], 14)
        assert value is not None and value > 0

    def test_realised_vol_zero_for_flat(self, flat_prices):
        assert realised_volatility(flat_prices, 21) == pytest.approx(0.0)

    def test_realised_vol_positive_for_noisy(self, synthetic_series):
        assert realised_volatility(synthetic_series.closes, 21) > 0


class TestDrawdown:
    def test_no_drawdown_when_monotonic(self, rising_prices):
        mdd, _, _ = max_drawdown(rising_prices)
        assert mdd == pytest.approx(0.0)

    def test_known_drawdown(self):
        prices = [100, 110, 120, 90, 100]
        mdd, peak, trough = max_drawdown(prices)
        assert mdd == pytest.approx(-25.0)
        assert prices[peak] == 120
        assert prices[trough] == 90

    def test_current_drawdown_is_negative_below_peak(self):
        assert current_drawdown([100, 120, 90]) == pytest.approx(-25.0)


class TestVaR:
    def test_returns_positive_loss(self, synthetic_series):
        var, cvar = historical_var(synthetic_series.closes, 0.95, 1)
        assert var > 0
        assert cvar >= var          # expected shortfall is at least VaR

    def test_higher_confidence_is_stricter(self, synthetic_series):
        var95, _ = historical_var(synthetic_series.closes, 0.95, 1)
        var99, _ = historical_var(synthetic_series.closes, 0.99, 1)
        assert var99 >= var95

    def test_horizon_scaling(self, synthetic_series):
        var1, _ = historical_var(synthetic_series.closes, 0.95, 1)
        var5, _ = historical_var(synthetic_series.closes, 0.95, 5)
        assert var5 == pytest.approx(var1 * 5**0.5)

    def test_insufficient_data(self):
        assert historical_var([100.0, 101.0], 0.95) == (None, None)


class TestZScore:
    def test_flat_series_returns_none(self, flat_prices):
        # Zero standard deviation must not produce a division by zero.
        assert rolling_zscore(flat_prices, 252) is None

    def test_extreme_value_scores_high(self):
        values = [100.0] * 200 + [150.0]
        assert rolling_zscore(values, 200) > 2.0
