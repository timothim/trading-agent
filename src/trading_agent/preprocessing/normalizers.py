"""
Normalization utilities for feature scaling.

Implements rolling Z-score normalization and other scaling methods
suitable for online/streaming financial data.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from trading_agent.preprocessing.transformers import BaseTransformer


class RollingZScoreNormalizer(BaseTransformer):
    """
    Rolling Z-Score normalization.

    Normalizes data using rolling mean and standard deviation:
        z_t = (x_t - μ_{t-w:t}) / σ_{t-w:t}

    This is preferred over global normalization for financial data because:
    1. Market regimes change over time
    2. Online/streaming compatibility
    3. No look-ahead bias
    """

    def __init__(
        self,
        columns: list[str] | None = None,
        window: int = 30,
        min_periods: int | None = None,
        clip_value: float | None = 5.0,
        epsilon: float = 1e-8,
    ) -> None:
        """
        Initialize rolling Z-score normalizer.

        Args:
            columns: Columns to normalize (None = all numeric).
            window: Rolling window size.
            min_periods: Minimum periods for calculation (default: window).
            clip_value: Clip values to [-clip, clip] (None = no clipping).
            epsilon: Small value to prevent division by zero.
        """
        super().__init__()
        self.columns = columns
        self.window = window
        self.min_periods = min_periods or window
        self.clip_value = clip_value
        self.epsilon = epsilon

        # Store last window for online inference
        self._last_window: dict[str, NDArray[np.floating]] = {}

    def fit(self, data: pd.DataFrame) -> "RollingZScoreNormalizer":
        """
        Fit normalizer by storing columns to normalize.

        Args:
            data: DataFrame to fit on.

        Returns:
            Self.
        """
        if self.columns is None:
            self.columns = data.select_dtypes(include=[np.number]).columns.tolist()

        # Store the last window of data for online inference
        for col in self.columns:
            if col in data.columns:
                self._last_window[col] = data[col].iloc[-self.window :].values

        self._is_fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply rolling Z-score normalization.

        Args:
            data: DataFrame to normalize.

        Returns:
            Normalized DataFrame.
        """
        if not self._is_fitted:
            raise RuntimeError("Normalizer must be fitted before transform")

        result = data.copy()

        for col in self.columns or []:
            if col in result.columns:
                rolling = result[col].rolling(window=self.window, min_periods=self.min_periods)
                mean = rolling.mean()
                std = rolling.std()

                # Z-score with epsilon for numerical stability
                result[col] = (result[col] - mean) / (std + self.epsilon)

                # Clip extreme values
                if self.clip_value is not None:
                    result[col] = result[col].clip(-self.clip_value, self.clip_value)

        return result

    def transform_single(self, values: dict[str, float]) -> dict[str, float]:
        """
        Transform a single observation (for online inference).

        Args:
            values: Dictionary of column -> value.

        Returns:
            Normalized values dictionary.
        """
        if not self._is_fitted:
            raise RuntimeError("Normalizer must be fitted before transform")

        result = {}

        for col, value in values.items():
            if col in self._last_window:
                # Update window
                window = np.append(self._last_window[col][1:], value)
                self._last_window[col] = window

                # Calculate z-score
                mean = np.mean(window)
                std = np.std(window)
                z = (value - mean) / (std + self.epsilon)

                # Clip
                if self.clip_value is not None:
                    z = np.clip(z, -self.clip_value, self.clip_value)

                result[col] = float(z)
            else:
                result[col] = value

        return result

    def inverse_transform(self, data: pd.DataFrame, original: pd.DataFrame) -> pd.DataFrame:
        """
        Inverse transform (requires original data for rolling stats).

        Args:
            data: Normalized DataFrame.
            original: Original DataFrame for rolling stats.

        Returns:
            Denormalized DataFrame.
        """
        result = data.copy()

        for col in self.columns or []:
            if col in result.columns and col in original.columns:
                rolling = original[col].rolling(window=self.window, min_periods=self.min_periods)
                mean = rolling.mean()
                std = rolling.std()

                result[col] = result[col] * (std + self.epsilon) + mean

        return result

    def get_params(self) -> dict[str, Any]:
        return {
            "columns": self.columns,
            "window": self.window,
            "min_periods": self.min_periods,
            "clip_value": self.clip_value,
            "epsilon": self.epsilon,
            "_last_window": {k: v.tolist() for k, v in self._last_window.items()},
        }

    def set_params(self, **params: Any) -> "RollingZScoreNormalizer":
        last_window = params.pop("_last_window", None)
        if last_window is not None:
            self._last_window = {k: np.array(v) for k, v in last_window.items()}
        return super().set_params(**params)


class MinMaxNormalizer(BaseTransformer):
    """
    Rolling Min-Max normalization to [0, 1] or [-1, 1].

    x_norm = (x - min) / (max - min) * (high - low) + low
    """

    def __init__(
        self,
        columns: list[str] | None = None,
        window: int = 30,
        feature_range: tuple[float, float] = (-1.0, 1.0),
        epsilon: float = 1e-8,
    ) -> None:
        """
        Initialize Min-Max normalizer.

        Args:
            columns: Columns to normalize.
            window: Rolling window size.
            feature_range: Output range (low, high).
            epsilon: Small value to prevent division by zero.
        """
        super().__init__()
        self.columns = columns
        self.window = window
        self.feature_range = feature_range
        self.epsilon = epsilon

    def fit(self, data: pd.DataFrame) -> "MinMaxNormalizer":
        """Fit normalizer."""
        if self.columns is None:
            self.columns = data.select_dtypes(include=[np.number]).columns.tolist()
        self._is_fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply rolling Min-Max normalization."""
        if not self._is_fitted:
            raise RuntimeError("Normalizer must be fitted before transform")

        result = data.copy()
        low, high = self.feature_range

        for col in self.columns or []:
            if col in result.columns:
                rolling = result[col].rolling(window=self.window, min_periods=1)
                min_val = rolling.min()
                max_val = rolling.max()

                # Scale to [0, 1]
                scaled = (result[col] - min_val) / (max_val - min_val + self.epsilon)

                # Scale to feature range
                result[col] = scaled * (high - low) + low

        return result

    def get_params(self) -> dict[str, Any]:
        return {
            "columns": self.columns,
            "window": self.window,
            "feature_range": self.feature_range,
            "epsilon": self.epsilon,
        }


class GlobalNormalizer(BaseTransformer):
    """
    Global Z-score normalization (fit once, use everywhere).

    Use with caution for financial data due to regime changes.
    """

    def __init__(
        self,
        columns: list[str] | None = None,
        clip_value: float | None = 5.0,
    ) -> None:
        """
        Initialize global normalizer.

        Args:
            columns: Columns to normalize.
            clip_value: Clip values to [-clip, clip].
        """
        super().__init__()
        self.columns = columns
        self.clip_value = clip_value

        self._means: dict[str, float] = {}
        self._stds: dict[str, float] = {}

    def fit(self, data: pd.DataFrame) -> "GlobalNormalizer":
        """Fit by computing global statistics."""
        if self.columns is None:
            self.columns = data.select_dtypes(include=[np.number]).columns.tolist()

        for col in self.columns:
            if col in data.columns:
                self._means[col] = float(data[col].mean())
                self._stds[col] = float(data[col].std())

        self._is_fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply global Z-score normalization."""
        if not self._is_fitted:
            raise RuntimeError("Normalizer must be fitted before transform")

        result = data.copy()

        for col in self.columns or []:
            if col in result.columns and col in self._means:
                result[col] = (result[col] - self._means[col]) / (self._stds[col] + 1e-8)

                if self.clip_value is not None:
                    result[col] = result[col].clip(-self.clip_value, self.clip_value)

        return result

    def inverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Inverse transform."""
        result = data.copy()

        for col in self.columns or []:
            if col in result.columns and col in self._means:
                result[col] = result[col] * self._stds[col] + self._means[col]

        return result

    def get_params(self) -> dict[str, Any]:
        return {
            "columns": self.columns,
            "clip_value": self.clip_value,
            "_means": self._means,
            "_stds": self._stds,
        }

    def set_params(self, **params: Any) -> "GlobalNormalizer":
        self._means = params.pop("_means", {})
        self._stds = params.pop("_stds", {})
        return super().set_params(**params)
