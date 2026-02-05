"""
Advanced feature engineering based on academic research.

Implements features from:
- "Deep Reinforcement Learning for Trading" (Zhang et al., 2020)
- "A Deep RL Framework for Portfolio Management" (Jiang et al., 2017)
- "Advances in Financial Machine Learning" (Lopez de Prado, 2018)
- "Machine Learning for Asset Managers" (Lopez de Prado, 2020)

Features include:
- Market microstructure features
- Multi-timeframe aggregations
- Volatility regime detection
- Order flow metrics
- Statistical arbitrage signals
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from trading_agent.preprocessing.transformers import BaseTransformer


class AdvancedFeatures(BaseTransformer):
    """
    Advanced feature engineering for institutional-grade trading.

    Based on academic literature and quantitative finance best practices.
    """

    def __init__(
        self,
        include_microstructure: bool = True,
        include_regime: bool = True,
        include_multi_timeframe: bool = True,
        include_statistical: bool = True,
        short_window: int = 5,
        medium_window: int = 20,
        long_window: int = 60,
    ) -> None:
        """
        Initialize advanced features.

        Args:
            include_microstructure: Add volatility and volume features.
            include_regime: Add market regime detection.
            include_multi_timeframe: Add multi-scale features.
            include_statistical: Add statistical features.
            short_window: Short-term lookback (default: 5 periods).
            medium_window: Medium-term lookback (default: 20 periods).
            long_window: Long-term lookback (default: 60 periods).
        """
        super().__init__()
        self.include_microstructure = include_microstructure
        self.include_regime = include_regime
        self.include_multi_timeframe = include_multi_timeframe
        self.include_statistical = include_statistical
        self.short_window = short_window
        self.medium_window = medium_window
        self.long_window = long_window

    def fit(self, data: pd.DataFrame) -> "AdvancedFeatures":
        self._is_fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        result = data.copy()

        if self.include_microstructure:
            result = self._add_microstructure_features(result)

        if self.include_regime:
            result = self._add_regime_features(result)

        if self.include_multi_timeframe:
            result = self._add_multi_timeframe_features(result)

        if self.include_statistical:
            result = self._add_statistical_features(result)

        return result

    def _add_microstructure_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Add market microstructure features.

        Based on: "Market Microstructure in Practice" (Lehalle & Laruelle)
        """
        close = data["close"]
        high = data["high"]
        low = data["low"]
        volume = data["volume"]

        # Realized Volatility (Parkinson estimator - more efficient than close-to-close)
        log_hl = np.log(high / low)
        parkinson_vol = np.sqrt(log_hl ** 2 / (4 * np.log(2)))
        data["realized_vol"] = parkinson_vol.rolling(self.medium_window).mean()

        # Garman-Klass Volatility (uses OHLC - most efficient estimator)
        log_hl_sq = np.log(high / low) ** 2
        log_co_sq = np.log(close / data["open"]) ** 2
        gk_vol = np.sqrt(0.5 * log_hl_sq - (2 * np.log(2) - 1) * log_co_sq)
        data["gk_volatility"] = gk_vol.rolling(self.medium_window).mean()

        # Volume features
        data["volume_sma_ratio"] = volume / (volume.rolling(self.medium_window).mean() + 1e-10)
        data["volume_std"] = volume.rolling(self.medium_window).std() / (volume.rolling(self.medium_window).mean() + 1e-10)

        # Price-Volume correlation (smart money indicator)
        returns = close.pct_change()
        data["price_volume_corr"] = returns.rolling(self.medium_window).corr(volume)

        # VWAP deviation (institutional benchmark)
        typical_price = (high + low + close) / 3
        vwap = (typical_price * volume).rolling(self.medium_window).sum() / (volume.rolling(self.medium_window).sum() + 1e-10)
        data["vwap_deviation"] = (close - vwap) / (close.rolling(self.medium_window).std() + 1e-10)

        # Amihud Illiquidity (price impact measure)
        data["amihud_illiq"] = (returns.abs() / (volume * close + 1e-10)).rolling(self.medium_window).mean()

        # Normalize Amihud to reasonable range
        data["amihud_illiq"] = data["amihud_illiq"] / (data["amihud_illiq"].rolling(self.long_window).mean() + 1e-10)

        return data

    def _add_regime_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Add market regime detection features.

        Based on: "Advances in Financial Machine Learning" (Lopez de Prado)
        """
        close = data["close"]
        returns = close.pct_change()

        # Volatility regime (high/low vol environments behave differently)
        vol_short = returns.rolling(self.short_window).std()
        vol_long = returns.rolling(self.long_window).std()
        data["vol_regime"] = vol_short / (vol_long + 1e-10)

        # Trend strength (ADX-like measure)
        high = data["high"]
        low = data["low"]

        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs()
        ], axis=1).max(axis=1)

        atr = tr.rolling(self.medium_window).mean()
        plus_di = 100 * plus_dm.rolling(self.medium_window).mean() / (atr + 1e-10)
        minus_di = 100 * minus_dm.rolling(self.medium_window).mean() / (atr + 1e-10)

        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
        data["trend_strength"] = dx.rolling(self.medium_window).mean() / 100  # Normalize to [0, 1]

        # Mean reversion indicator (z-score from moving average)
        ma_long = close.rolling(self.long_window).mean()
        std_long = close.rolling(self.long_window).std()
        data["mean_reversion_z"] = (close - ma_long) / (std_long + 1e-10)
        data["mean_reversion_z"] = data["mean_reversion_z"].clip(-3, 3) / 3  # Normalize

        # Hurst exponent approximation (trend vs mean-reversion detection)
        # H > 0.5: trending, H < 0.5: mean-reverting, H = 0.5: random walk
        data["hurst_approx"] = self._rolling_hurst(returns, self.long_window)

        # Momentum regime
        mom_short = close.pct_change(self.short_window)
        mom_long = close.pct_change(self.long_window)
        data["momentum_regime"] = np.sign(mom_short) * np.sign(mom_long)  # Agreement indicator

        return data

    def _rolling_hurst(self, returns: pd.Series, window: int) -> pd.Series:
        """
        Approximate Hurst exponent using R/S analysis.

        Based on: "Fractals and Scaling in Finance" (Mandelbrot)
        """
        def hurst_rs(x):
            if len(x) < 20:
                return 0.5

            n = len(x)
            mean = x.mean()
            y = x - mean
            z = np.cumsum(y)
            r = z.max() - z.min()
            s = x.std()

            if s == 0:
                return 0.5

            rs = r / s
            if rs <= 0:
                return 0.5

            # H = log(R/S) / log(n)
            h = np.log(rs) / np.log(n)
            return np.clip(h, 0, 1)

        return returns.rolling(window).apply(hurst_rs, raw=True)

    def _add_multi_timeframe_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Add multi-timeframe features for capturing different market dynamics.

        Based on: "Multiple Time Frame Trading" concepts
        """
        close = data["close"]
        returns = close.pct_change()

        # Returns at different horizons
        for horizon, name in [(self.short_window, "short"),
                               (self.medium_window, "medium"),
                               (self.long_window, "long")]:
            data[f"return_{name}"] = close.pct_change(horizon)
            data[f"return_{name}"] = data[f"return_{name}"].clip(-0.5, 0.5)  # Clip outliers

        # Momentum consistency across timeframes
        mom_short = np.sign(close.pct_change(self.short_window))
        mom_med = np.sign(close.pct_change(self.medium_window))
        mom_long = np.sign(close.pct_change(self.long_window))
        data["momentum_consistency"] = (mom_short + mom_med + mom_long) / 3

        # Multi-scale volatility ratio
        vol_short = returns.rolling(self.short_window).std()
        vol_med = returns.rolling(self.medium_window).std()
        vol_long = returns.rolling(self.long_window).std()

        data["vol_term_structure"] = vol_short / (vol_long + 1e-10)
        data["vol_term_structure"] = data["vol_term_structure"].clip(0, 3) / 3

        # Price position in range (multi-scale)
        for window, name in [(self.short_window, "short"),
                              (self.medium_window, "medium"),
                              (self.long_window, "long")]:
            high_roll = data["high"].rolling(window).max()
            low_roll = data["low"].rolling(window).min()
            data[f"price_position_{name}"] = (close - low_roll) / (high_roll - low_roll + 1e-10)
            data[f"price_position_{name}"] = data[f"price_position_{name}"] * 2 - 1  # Normalize to [-1, 1]

        return data

    def _add_statistical_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Add statistical features for distribution analysis.

        Based on: "Machine Learning for Asset Managers" (Lopez de Prado)
        """
        returns = data["close"].pct_change()

        # Rolling skewness (asymmetry in returns)
        data["returns_skew"] = returns.rolling(self.medium_window).skew()
        data["returns_skew"] = data["returns_skew"].clip(-3, 3) / 3

        # Rolling kurtosis (tail risk measure)
        data["returns_kurt"] = returns.rolling(self.medium_window).kurt()
        data["returns_kurt"] = data["returns_kurt"].clip(-3, 10) / 10

        # Autocorrelation (momentum/mean-reversion indicator)
        data["returns_autocorr"] = returns.rolling(self.medium_window).apply(
            lambda x: x.autocorr() if len(x) > 1 else 0, raw=False
        )

        # Z-score of current return
        rolling_mean = returns.rolling(self.medium_window).mean()
        rolling_std = returns.rolling(self.medium_window).std()
        data["return_zscore"] = (returns - rolling_mean) / (rolling_std + 1e-10)
        data["return_zscore"] = data["return_zscore"].clip(-3, 3) / 3

        # Quantile position (non-parametric)
        data["return_quantile"] = returns.rolling(self.long_window).apply(
            lambda x: stats.percentileofscore(x, x.iloc[-1]) / 100 if len(x) > 0 else 0.5,
            raw=False
        )
        data["return_quantile"] = data["return_quantile"] * 2 - 1  # Normalize to [-1, 1]

        return data

    def get_params(self) -> dict[str, Any]:
        return {
            "include_microstructure": self.include_microstructure,
            "include_regime": self.include_regime,
            "include_multi_timeframe": self.include_multi_timeframe,
            "include_statistical": self.include_statistical,
            "short_window": self.short_window,
            "medium_window": self.medium_window,
            "long_window": self.long_window,
        }


class FeatureSelector(BaseTransformer):
    """
    Select most informative features based on statistical criteria.

    Based on: "Advances in Financial Machine Learning" - Feature Importance
    """

    def __init__(
        self,
        method: str = "correlation",
        threshold: float = 0.8,
        max_features: int | None = None,
    ) -> None:
        """
        Initialize feature selector.

        Args:
            method: Selection method ('correlation', 'variance', 'mutual_info').
            threshold: Correlation threshold for dropping features.
            max_features: Maximum number of features to keep.
        """
        super().__init__()
        self.method = method
        self.threshold = threshold
        self.max_features = max_features
        self._selected_features: list[str] = []

    def fit(self, data: pd.DataFrame) -> "FeatureSelector":
        numeric_cols = data.select_dtypes(include=["number"]).columns.tolist()

        if self.method == "correlation":
            # Remove highly correlated features
            corr_matrix = data[numeric_cols].corr().abs()
            upper = corr_matrix.where(
                np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
            )

            to_drop = set()
            for column in upper.columns:
                if any(upper[column] > self.threshold):
                    to_drop.add(column)

            self._selected_features = [c for c in numeric_cols if c not in to_drop]

        elif self.method == "variance":
            # Remove low variance features
            variances = data[numeric_cols].var()
            threshold = variances.quantile(0.1)  # Bottom 10%
            self._selected_features = variances[variances > threshold].index.tolist()

        else:
            self._selected_features = numeric_cols

        if self.max_features and len(self._selected_features) > self.max_features:
            self._selected_features = self._selected_features[:self.max_features]

        self._is_fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        available = [c for c in self._selected_features if c in data.columns]
        other_cols = [c for c in data.columns if c not in self._selected_features and c == "timestamp"]
        return data[other_cols + available]

    def get_params(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "threshold": self.threshold,
            "max_features": self.max_features,
            "_selected_features": self._selected_features,
        }
