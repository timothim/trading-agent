"""
Technical indicator calculations.

Provides RSI, MACD, ATR, Bollinger Bands, and other indicators
commonly used in trading strategies.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from trading_agent.preprocessing.transformers import BaseTransformer


class TechnicalIndicators(BaseTransformer):
    """
    Technical indicators calculator.

    Computes various technical indicators and adds them as new columns.
    All indicators are designed to be normalized to approximately [-1, 1].
    """

    def __init__(
        self,
        indicators: list[dict[str, Any]] | None = None,
        normalize: bool = True,
    ) -> None:
        """
        Initialize technical indicators calculator.

        Args:
            indicators: List of indicator configurations. Each is a dict with:
                - name: Indicator name (rsi, macd, atr, bollinger, etc.)
                - Additional parameters specific to each indicator
            normalize: Whether to normalize indicators to [-1, 1].

        Example:
            indicators = [
                {"name": "rsi", "period": 14},
                {"name": "macd", "fast_period": 12, "slow_period": 26, "signal_period": 9},
                {"name": "atr", "period": 14},
                {"name": "bollinger", "period": 20, "std_dev": 2.0},
            ]
        """
        super().__init__()
        self.indicators = indicators or [
            {"name": "rsi", "period": 14},
            {"name": "macd", "fast_period": 12, "slow_period": 26, "signal_period": 9},
            {"name": "atr", "period": 14},
        ]
        self.normalize = normalize

    def fit(self, data: pd.DataFrame) -> "TechnicalIndicators":
        """Fit is a no-op for indicators."""
        self._is_fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate and add technical indicators.

        Args:
            data: DataFrame with OHLCV data.

        Returns:
            DataFrame with added indicator columns.
        """
        result = data.copy()

        for indicator in self.indicators:
            name = indicator["name"].lower()

            if name == "rsi":
                result = self._add_rsi(result, indicator.get("period", 14))
            elif name == "macd":
                result = self._add_macd(
                    result,
                    indicator.get("fast_period", 12),
                    indicator.get("slow_period", 26),
                    indicator.get("signal_period", 9),
                )
            elif name == "atr":
                result = self._add_atr(result, indicator.get("period", 14))
            elif name == "bollinger":
                result = self._add_bollinger(
                    result,
                    indicator.get("period", 20),
                    indicator.get("std_dev", 2.0),
                )
            elif name == "sma":
                result = self._add_sma(result, indicator.get("period", 20))
            elif name == "ema":
                result = self._add_ema(result, indicator.get("period", 20))
            elif name == "momentum":
                result = self._add_momentum(result, indicator.get("period", 10))
            elif name == "volatility":
                result = self._add_volatility(result, indicator.get("period", 20))

        return result

    def _add_rsi(self, data: pd.DataFrame, period: int) -> pd.DataFrame:
        """
        Add Relative Strength Index (RSI).

        RSI = 100 - (100 / (1 + RS))
        RS = Average Gain / Average Loss

        Normalized to [-1, 1]: (RSI - 50) / 50
        """
        delta = data["close"].diff()
        gain = delta.where(delta > 0, 0)
        loss = (-delta).where(delta < 0, 0)

        avg_gain = gain.ewm(span=period, adjust=False).mean()
        avg_loss = loss.ewm(span=period, adjust=False).mean()

        rs = avg_gain / (avg_loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))

        if self.normalize:
            data["rsi"] = (rsi - 50) / 50  # Normalize to [-1, 1]
        else:
            data["rsi"] = rsi

        return data

    def _add_macd(
        self,
        data: pd.DataFrame,
        fast_period: int,
        slow_period: int,
        signal_period: int,
    ) -> pd.DataFrame:
        """
        Add Moving Average Convergence Divergence (MACD).

        MACD = EMA(fast) - EMA(slow)
        Signal = EMA(MACD, signal_period)
        Histogram = MACD - Signal

        Normalized using rolling std.
        """
        ema_fast = data["close"].ewm(span=fast_period, adjust=False).mean()
        ema_slow = data["close"].ewm(span=slow_period, adjust=False).mean()

        macd = ema_fast - ema_slow
        signal = macd.ewm(span=signal_period, adjust=False).mean()
        histogram = macd - signal

        if self.normalize:
            # Normalize using rolling std
            std = data["close"].rolling(window=slow_period).std()
            data["macd"] = macd / (std + 1e-10)
            data["macd_signal"] = signal / (std + 1e-10)
            data["macd_hist"] = histogram / (std + 1e-10)
        else:
            data["macd"] = macd
            data["macd_signal"] = signal
            data["macd_hist"] = histogram

        return data

    def _add_atr(self, data: pd.DataFrame, period: int) -> pd.DataFrame:
        """
        Add Average True Range (ATR).

        TR = max(high - low, |high - prev_close|, |low - prev_close|)
        ATR = EMA(TR, period)

        Normalized by close price.
        """
        high = data["high"]
        low = data["low"]
        close = data["close"]
        prev_close = close.shift(1)

        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()

        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.ewm(span=period, adjust=False).mean()

        if self.normalize:
            data["atr"] = atr / close  # Normalized by price
        else:
            data["atr"] = atr

        return data

    def _add_bollinger(
        self,
        data: pd.DataFrame,
        period: int,
        std_dev: float,
    ) -> pd.DataFrame:
        """
        Add Bollinger Bands.

        Middle = SMA(close, period)
        Upper = Middle + std_dev * STD
        Lower = Middle - std_dev * STD

        Returns position within bands: (close - middle) / (upper - middle)
        """
        close = data["close"]

        middle = close.rolling(window=period).mean()
        std = close.rolling(window=period).std()
        upper = middle + std_dev * std
        lower = middle - std_dev * std

        # Band width (normalized)
        band_width = (upper - lower) / middle

        # Position within bands [-1, 1]
        position = (close - middle) / (std_dev * std + 1e-10)

        data["bb_upper"] = (upper - close) / close if not self.normalize else position
        data["bb_lower"] = (close - lower) / close if not self.normalize else -position
        data["bb_width"] = band_width
        data["bb_position"] = position.clip(-2, 2) / 2  # Clip and normalize

        return data

    def _add_sma(self, data: pd.DataFrame, period: int) -> pd.DataFrame:
        """Add Simple Moving Average (normalized as price deviation)."""
        sma = data["close"].rolling(window=period).mean()

        if self.normalize:
            data[f"sma_{period}"] = (data["close"] - sma) / (sma + 1e-10)
        else:
            data[f"sma_{period}"] = sma

        return data

    def _add_ema(self, data: pd.DataFrame, period: int) -> pd.DataFrame:
        """Add Exponential Moving Average (normalized as price deviation)."""
        ema = data["close"].ewm(span=period, adjust=False).mean()

        if self.normalize:
            data[f"ema_{period}"] = (data["close"] - ema) / (ema + 1e-10)
        else:
            data[f"ema_{period}"] = ema

        return data

    def _add_momentum(self, data: pd.DataFrame, period: int) -> pd.DataFrame:
        """Add Price Momentum (normalized)."""
        momentum = data["close"].diff(period)

        if self.normalize:
            data["momentum"] = momentum / data["close"].shift(period)
        else:
            data["momentum"] = momentum

        return data

    def _add_volatility(self, data: pd.DataFrame, period: int) -> pd.DataFrame:
        """Add Rolling Volatility (log returns std)."""
        log_returns = np.log(data["close"] / data["close"].shift(1))
        volatility = log_returns.rolling(window=period).std()

        # Annualize (assuming hourly data for crypto)
        annualized = volatility * np.sqrt(24 * 365)

        data["volatility"] = volatility
        data["volatility_ann"] = annualized

        return data

    def get_params(self) -> dict[str, Any]:
        return {
            "indicators": self.indicators,
            "normalize": self.normalize,
        }


def compute_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """Standalone RSI calculation."""
    delta = prices.diff()
    gain = delta.where(delta > 0, 0)
    loss = (-delta).where(delta < 0, 0)

    avg_gain = gain.ewm(span=period, adjust=False).mean()
    avg_loss = loss.ewm(span=period, adjust=False).mean()

    rs = avg_gain / (avg_loss + 1e-10)
    return 100 - (100 / (1 + rs))


def compute_macd(
    prices: pd.Series,
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Standalone MACD calculation. Returns (macd, signal, histogram)."""
    ema_fast = prices.ewm(span=fast_period, adjust=False).mean()
    ema_slow = prices.ewm(span=slow_period, adjust=False).mean()

    macd = ema_fast - ema_slow
    signal = macd.ewm(span=signal_period, adjust=False).mean()
    histogram = macd - signal

    return macd, signal, histogram


def compute_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Standalone ATR calculation."""
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()
