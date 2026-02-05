"""
Stationarity transformations for financial time series.

Implements log-returns and fractional differentiation to make
non-stationary price data suitable for machine learning.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray


class BaseTransformer(ABC):
    """Abstract base class for transformers."""

    def __init__(self) -> None:
        self._is_fitted = False

    @abstractmethod
    def fit(self, data: pd.DataFrame) -> "BaseTransformer":
        """Fit the transformer to data."""
        pass

    @abstractmethod
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform the data."""
        pass

    def fit_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(data).transform(data)

    @property
    def is_fitted(self) -> bool:
        """Check if transformer is fitted."""
        return self._is_fitted

    def get_params(self) -> dict[str, Any]:
        """Get transformer parameters for serialization."""
        return {}

    def set_params(self, **params: Any) -> "BaseTransformer":
        """Set transformer parameters from serialization."""
        for key, value in params.items():
            setattr(self, key, value)
        return self


class LogReturnTransformer(BaseTransformer):
    """
    Log-return transformation for price data.

    Transforms prices P_t to log-returns: r_t = ln(P_t / P_{t-1})

    Log-returns have several desirable properties:
    - Approximately stationary
    - Symmetric (unlike simple returns)
    - Time-additive (multi-period returns sum)
    """

    def __init__(
        self,
        columns: list[str] | None = None,
        periods: int = 1,
        fillna: float | None = 0.0,
    ) -> None:
        """
        Initialize log-return transformer.

        Args:
            columns: Columns to transform (default: ["open", "high", "low", "close"]).
            periods: Number of periods for return calculation.
            fillna: Value to fill NaN (default: 0.0, None to keep NaN).
        """
        super().__init__()
        self.columns = columns or ["open", "high", "low", "close"]
        self.periods = periods
        self.fillna = fillna

    def fit(self, data: pd.DataFrame) -> "LogReturnTransformer":
        """Fit is a no-op for log returns (stateless transform)."""
        self._is_fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Transform prices to log-returns.

        Args:
            data: DataFrame with price columns.

        Returns:
            DataFrame with log-return columns.
        """
        result = data.copy()

        for col in self.columns:
            if col in result.columns:
                result[col] = np.log(result[col] / result[col].shift(self.periods))

                if self.fillna is not None:
                    result[col] = result[col].fillna(self.fillna)

        return result

    def inverse_transform(
        self,
        data: pd.DataFrame,
        initial_prices: dict[str, float],
    ) -> pd.DataFrame:
        """
        Convert log-returns back to prices.

        Args:
            data: DataFrame with log-return columns.
            initial_prices: Initial price for each column.

        Returns:
            DataFrame with price columns.
        """
        result = data.copy()

        for col in self.columns:
            if col in result.columns and col in initial_prices:
                # Cumulative sum of log-returns, then exp
                result[col] = initial_prices[col] * np.exp(result[col].cumsum())

        return result

    def get_params(self) -> dict[str, Any]:
        return {
            "columns": self.columns,
            "periods": self.periods,
            "fillna": self.fillna,
        }


class FractionalDifferentiator(BaseTransformer):
    """
    Fractional differentiation using Fixed-Width Window (FFD) method.

    From "Advances in Financial Machine Learning" by Marcos López de Prado.

    Fractional differentiation allows us to make a series stationary while
    preserving as much memory as possible. Unlike integer differentiation
    (d=1), which removes all memory, fractional differentiation (0 < d < 1)
    preserves some predictive information.

    The fractional difference is computed as:
        d^d * X_t = sum_{k=0}^{n} w_k * X_{t-k}

    where w_k = (-1)^k * binomial(d, k) and the weights decay slowly.
    """

    def __init__(
        self,
        d: float = 0.5,
        columns: list[str] | None = None,
        threshold: float = 1e-5,
        max_window: int | None = None,
        fillna: float | None = 0.0,
    ) -> None:
        """
        Initialize fractional differentiator.

        Args:
            d: Differentiation order (0 < d < 1 for fractional).
            columns: Columns to transform (default: ["close"]).
            threshold: Minimum weight threshold for window cutoff.
            max_window: Maximum window size (None for auto).
            fillna: Value to fill NaN (default: 0.0).
        """
        super().__init__()
        self.d = d
        self.columns = columns or ["close"]
        self.threshold = threshold
        self.max_window = max_window
        self.fillna = fillna

        # Computed during fit
        self._weights: NDArray[np.floating] | None = None
        self._window_size: int | None = None

    def _compute_weights(self) -> NDArray[np.floating]:
        """
        Compute FFD weights.

        Returns:
            Array of weights for convolution.
        """
        weights = [1.0]
        k = 1

        while True:
            # w_k = w_{k-1} * (k - d - 1) / k
            w = weights[-1] * (k - self.d - 1) / k
            weights.append(w)

            # Check convergence
            if abs(w) < self.threshold:
                break

            # Check max window
            if self.max_window is not None and k >= self.max_window:
                break

            k += 1

        return np.array(weights[::-1])  # Reverse for convolution

    def fit(self, data: pd.DataFrame) -> "FractionalDifferentiator":
        """
        Fit by computing optimal weights.

        Args:
            data: DataFrame (used to validate columns exist).

        Returns:
            Self.
        """
        self._weights = self._compute_weights()
        self._window_size = len(self._weights)
        self._is_fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply fractional differentiation.

        Args:
            data: DataFrame with price columns.

        Returns:
            DataFrame with fractionally differentiated columns.
        """
        if not self._is_fitted:
            raise RuntimeError("Transformer must be fitted before transform")

        result = data.copy()

        for col in self.columns:
            if col in result.columns:
                # Apply FFD using convolution
                values = result[col].values
                ffd = np.convolve(values, self._weights, mode="valid")

                # Pad with NaN to maintain length
                padding = np.full(len(values) - len(ffd), np.nan)
                result[col] = np.concatenate([padding, ffd])

                if self.fillna is not None:
                    result[col] = result[col].fillna(self.fillna)

        return result

    def get_min_ffd_d(
        self,
        series: pd.Series,
        d_range: tuple[float, float] = (0.0, 1.0),
        steps: int = 11,
        p_value_threshold: float = 0.05,
    ) -> float:
        """
        Find minimum d that achieves stationarity.

        Uses ADF test to find the smallest d that makes the series stationary.

        Args:
            series: Price series to test.
            d_range: Range of d values to test.
            steps: Number of steps in the range.
            p_value_threshold: ADF p-value threshold for stationarity.

        Returns:
            Minimum d value achieving stationarity.
        """
        from statsmodels.tsa.stattools import adfuller

        d_values = np.linspace(d_range[0], d_range[1], steps)

        for d in d_values:
            self.d = d
            self._weights = self._compute_weights()
            self._window_size = len(self._weights)

            # Apply FFD
            ffd_series = np.convolve(series.values, self._weights, mode="valid")

            # ADF test
            if len(ffd_series) > 0:
                adf_result = adfuller(ffd_series, maxlag=1, regression="c", autolag=None)
                p_value = adf_result[1]

                if p_value < p_value_threshold:
                    return d

        return d_range[1]  # Return max if not stationary

    @property
    def window_size(self) -> int:
        """Get the effective window size."""
        if self._window_size is None:
            raise RuntimeError("Transformer must be fitted first")
        return self._window_size

    def get_params(self) -> dict[str, Any]:
        return {
            "d": self.d,
            "columns": self.columns,
            "threshold": self.threshold,
            "max_window": self.max_window,
            "fillna": self.fillna,
            "_weights": self._weights.tolist() if self._weights is not None else None,
            "_window_size": self._window_size,
        }

    def set_params(self, **params: Any) -> "FractionalDifferentiator":
        weights = params.pop("_weights", None)
        if weights is not None:
            self._weights = np.array(weights)
        return super().set_params(**params)


class DifferenceTransformer(BaseTransformer):
    """
    Simple integer differentiation (first difference).

    X'_t = X_t - X_{t-1}
    """

    def __init__(
        self,
        columns: list[str] | None = None,
        periods: int = 1,
        fillna: float | None = 0.0,
    ) -> None:
        """
        Initialize difference transformer.

        Args:
            columns: Columns to transform.
            periods: Difference periods.
            fillna: Value to fill NaN.
        """
        super().__init__()
        self.columns = columns or ["close"]
        self.periods = periods
        self.fillna = fillna

    def fit(self, data: pd.DataFrame) -> "DifferenceTransformer":
        """Fit is a no-op for differencing."""
        self._is_fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply differencing."""
        result = data.copy()

        for col in self.columns:
            if col in result.columns:
                result[col] = result[col].diff(self.periods)

                if self.fillna is not None:
                    result[col] = result[col].fillna(self.fillna)

        return result

    def get_params(self) -> dict[str, Any]:
        return {
            "columns": self.columns,
            "periods": self.periods,
            "fillna": self.fillna,
        }
