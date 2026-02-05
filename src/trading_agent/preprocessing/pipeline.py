"""
Preprocessing pipeline orchestration.

Combines transformers, normalizers, and indicators into a unified
pipeline for feature engineering.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from trading_agent.preprocessing.indicators import TechnicalIndicators
from trading_agent.preprocessing.normalizers import RollingZScoreNormalizer
from trading_agent.preprocessing.transformers import (
    BaseTransformer,
    FractionalDifferentiator,
    LogReturnTransformer,
)
from trading_agent.utils.logging import get_logger

if TYPE_CHECKING:
    from trading_agent.utils.config import PreprocessingConfig

logger = get_logger(__name__)


class PreprocessingPipeline:
    """
    Complete preprocessing pipeline for trading data.

    Combines:
    1. Stationarity transformation (log-returns or fractional diff)
    2. Technical indicators calculation
    3. Normalization (rolling Z-score)

    The pipeline is serializable for deployment.
    """

    def __init__(
        self,
        transformer: BaseTransformer | None = None,
        indicators: TechnicalIndicators | None = None,
        normalizer: RollingZScoreNormalizer | None = None,
        feature_columns: list[str] | None = None,
        drop_na: bool = True,
    ) -> None:
        """
        Initialize preprocessing pipeline.

        Args:
            transformer: Stationarity transformer (LogReturn or FractionalDiff).
            indicators: Technical indicators calculator.
            normalizer: Feature normalizer.
            feature_columns: Final columns to include in output.
            drop_na: Whether to drop rows with NaN values.
        """
        self.transformer = transformer
        self.indicators = indicators
        self.normalizer = normalizer
        self.feature_columns = feature_columns
        self.drop_na = drop_na

        self._is_fitted = False
        self._output_columns: list[str] = []

    @classmethod
    def from_config(cls, config: PreprocessingConfig) -> "PreprocessingPipeline":
        """
        Create pipeline from configuration.

        Args:
            config: PreprocessingConfig instance.

        Returns:
            Configured PreprocessingPipeline.
        """
        # Create transformer based on method
        if config.transform_method.value == "log_returns":
            transformer = LogReturnTransformer(
                columns=["open", "high", "low", "close"],
                fillna=0.0,
            )
        else:  # fractional_diff
            transformer = FractionalDifferentiator(
                d=config.frac_diff_order,
                columns=["close"],
                fillna=0.0,
            )

        # Create indicators
        indicator_configs = [ind.model_dump() for ind in config.indicators]
        indicators = TechnicalIndicators(
            indicators=indicator_configs,
            normalize=True,
        )

        # Create normalizer
        normalizer = None
        if config.normalize:
            normalizer = RollingZScoreNormalizer(
                window=config.lookback_window,
                clip_value=5.0,
            )

        return cls(
            transformer=transformer,
            indicators=indicators,
            normalizer=normalizer,
            drop_na=True,
        )

    def fit(self, data: pd.DataFrame) -> "PreprocessingPipeline":
        """
        Fit all pipeline components.

        Args:
            data: Raw OHLCV DataFrame.

        Returns:
            Self.
        """
        logger.info(f"Fitting preprocessing pipeline on {len(data)} samples")

        # Work on a copy
        df = data.copy()

        # 1. Fit and apply transformer
        if self.transformer is not None:
            self.transformer.fit(df)
            df = self.transformer.transform(df)
            logger.debug("Fitted transformer")

        # 2. Fit and apply indicators
        if self.indicators is not None:
            self.indicators.fit(df)
            df = self.indicators.transform(df)
            logger.debug("Fitted indicators")

        # 3. Fit normalizer on transformed data
        if self.normalizer is not None:
            # Select numeric columns for normalization
            numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
            # Exclude timestamp
            numeric_cols = [c for c in numeric_cols if c != "timestamp"]
            self.normalizer.columns = numeric_cols
            self.normalizer.fit(df)
            logger.debug("Fitted normalizer")

        # Store output columns
        self._output_columns = df.columns.tolist()
        self._is_fitted = True

        logger.info(f"Pipeline fitted. Output features: {len(self._output_columns)}")
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data through the pipeline.

        Args:
            data: Raw OHLCV DataFrame.

        Returns:
            Transformed DataFrame with features.
        """
        if not self._is_fitted:
            raise RuntimeError("Pipeline must be fitted before transform")

        df = data.copy()

        # Preserve original prices for trading (before any transformation)
        if "close" in df.columns:
            original_prices = df["close"].copy()
        else:
            original_prices = None

        # 1. Apply transformer
        if self.transformer is not None:
            df = self.transformer.transform(df)

        # 2. Apply indicators
        if self.indicators is not None:
            df = self.indicators.transform(df)

        # 3. Apply normalizer
        if self.normalizer is not None:
            df = self.normalizer.transform(df)

        # 4. Select feature columns
        if self.feature_columns is not None:
            available = [c for c in self.feature_columns if c in df.columns]
            df = df[available]

        # 5. Drop NaN rows
        if self.drop_na:
            initial_len = len(df)
            # Track which rows to keep
            valid_mask = ~df.isna().any(axis=1)
            df = df[valid_mask].reset_index(drop=True)
            dropped = initial_len - len(df)
            if dropped > 0:
                logger.debug(f"Dropped {dropped} rows with NaN values")

            # Also filter original prices
            if original_prices is not None:
                original_prices = original_prices[valid_mask].reset_index(drop=True)

        # Add original prices back for trading (prefixed with _ to indicate internal)
        if original_prices is not None:
            df["_price"] = original_prices.values

        return df

    def fit_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(data).transform(data)

    def get_feature_names(self) -> list[str]:
        """Get list of output feature names."""
        if not self._is_fitted:
            raise RuntimeError("Pipeline must be fitted first")
        return self._output_columns.copy()

    @property
    def is_fitted(self) -> bool:
        """Check if pipeline is fitted."""
        return self._is_fitted

    def save(self, path: str | Path) -> None:
        """
        Save fitted pipeline to file.

        Args:
            path: Output file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "wb") as f:
            pickle.dump(self, f)

        logger.info(f"Saved pipeline to {path}")

    @classmethod
    def load(cls, path: str | Path) -> "PreprocessingPipeline":
        """
        Load fitted pipeline from file.

        Args:
            path: Path to saved pipeline.

        Returns:
            Loaded PreprocessingPipeline.
        """
        with open(path, "rb") as f:
            pipeline = pickle.load(f)

        logger.info(f"Loaded pipeline from {path}")
        return pipeline

    def get_params(self) -> dict[str, Any]:
        """Get pipeline parameters for serialization."""
        return {
            "transformer": self.transformer.get_params() if self.transformer else None,
            "indicators": self.indicators.get_params() if self.indicators else None,
            "normalizer": self.normalizer.get_params() if self.normalizer else None,
            "feature_columns": self.feature_columns,
            "drop_na": self.drop_na,
            "_output_columns": self._output_columns,
            "_is_fitted": self._is_fitted,
        }


def create_default_pipeline(
    lookback_window: int = 30,
    normalize: bool = True,
) -> PreprocessingPipeline:
    """
    Create a default preprocessing pipeline.

    Args:
        lookback_window: Window for rolling normalization.
        normalize: Whether to apply normalization.

    Returns:
        Configured PreprocessingPipeline.
    """
    transformer = LogReturnTransformer(
        columns=["open", "high", "low", "close"],
        fillna=0.0,
    )

    indicators = TechnicalIndicators(
        indicators=[
            {"name": "rsi", "period": 14},
            {"name": "macd", "fast_period": 12, "slow_period": 26, "signal_period": 9},
            {"name": "atr", "period": 14},
            {"name": "bollinger", "period": 20, "std_dev": 2.0},
        ],
        normalize=True,
    )

    normalizer = None
    if normalize:
        normalizer = RollingZScoreNormalizer(
            window=lookback_window,
            clip_value=5.0,
        )

    return PreprocessingPipeline(
        transformer=transformer,
        indicators=indicators,
        normalizer=normalizer,
        drop_na=True,
    )
