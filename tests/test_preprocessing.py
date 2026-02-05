"""
Tests for preprocessing module.
"""

import numpy as np
import pandas as pd
import pytest

from trading_agent.preprocessing.transformers import (
    LogReturnTransformer,
    FractionalDifferentiator,
)
from trading_agent.preprocessing.normalizers import (
    RollingZScoreNormalizer,
    MinMaxNormalizer,
)
from trading_agent.preprocessing.indicators import TechnicalIndicators
from trading_agent.preprocessing.pipeline import PreprocessingPipeline


class TestLogReturnTransformer:
    """Tests for LogReturnTransformer."""

    def test_transform_basic(self, sample_ohlcv_data: pd.DataFrame) -> None:
        """Test basic log return transformation."""
        transformer = LogReturnTransformer(columns=["close"])
        result = transformer.fit_transform(sample_ohlcv_data)

        # Check shape preserved
        assert len(result) == len(sample_ohlcv_data)

        # Check first value is 0 (filled)
        assert result["close"].iloc[0] == 0.0

        # Check log returns are approximately correct
        expected = np.log(sample_ohlcv_data["close"].iloc[1] / sample_ohlcv_data["close"].iloc[0])
        assert np.isclose(result["close"].iloc[1], expected, rtol=1e-5)

    def test_transform_multiple_columns(self, sample_ohlcv_data: pd.DataFrame) -> None:
        """Test transformation of multiple columns."""
        transformer = LogReturnTransformer(columns=["open", "close"])
        result = transformer.fit_transform(sample_ohlcv_data)

        assert "open" in result.columns
        assert "close" in result.columns


class TestFractionalDifferentiator:
    """Tests for FractionalDifferentiator."""

    def test_weights_computation(self) -> None:
        """Test FFD weights computation."""
        ffd = FractionalDifferentiator(d=0.5, threshold=1e-3)
        ffd.fit(pd.DataFrame({"close": [1, 2, 3]}))

        assert ffd._weights is not None
        assert len(ffd._weights) > 0
        assert ffd._weights[-1] == 1.0  # First weight (reversed)

    def test_transform(self, sample_ohlcv_data: pd.DataFrame) -> None:
        """Test FFD transformation."""
        ffd = FractionalDifferentiator(d=0.5, columns=["close"])
        result = ffd.fit_transform(sample_ohlcv_data)

        assert len(result) == len(sample_ohlcv_data)
        # Check no inf values
        assert not np.any(np.isinf(result["close"].dropna()))


class TestRollingZScoreNormalizer:
    """Tests for RollingZScoreNormalizer."""

    def test_normalize_range(self, sample_ohlcv_data: pd.DataFrame) -> None:
        """Test that normalized values are approximately in range."""
        normalizer = RollingZScoreNormalizer(
            columns=["close"],
            window=20,
            clip_value=5.0,
        )
        result = normalizer.fit_transform(sample_ohlcv_data)

        # After warmup, values should be clipped to [-5, 5]
        valid_values = result["close"].dropna().iloc[20:]
        assert valid_values.min() >= -5.0
        assert valid_values.max() <= 5.0

    def test_single_transform(self, sample_ohlcv_data: pd.DataFrame) -> None:
        """Test single value transformation."""
        normalizer = RollingZScoreNormalizer(columns=["close"], window=20)
        normalizer.fit(sample_ohlcv_data)

        # Transform single value
        result = normalizer.transform_single({"close": sample_ohlcv_data["close"].iloc[-1]})
        assert "close" in result
        assert np.isfinite(result["close"])


class TestTechnicalIndicators:
    """Tests for TechnicalIndicators."""

    def test_rsi(self, sample_ohlcv_data: pd.DataFrame) -> None:
        """Test RSI calculation."""
        indicators = TechnicalIndicators(
            indicators=[{"name": "rsi", "period": 14}],
            normalize=True,
        )
        result = indicators.fit_transform(sample_ohlcv_data)

        assert "rsi" in result.columns
        # Normalized RSI should be in [-1, 1]
        valid_rsi = result["rsi"].dropna()
        assert valid_rsi.min() >= -1.0
        assert valid_rsi.max() <= 1.0

    def test_macd(self, sample_ohlcv_data: pd.DataFrame) -> None:
        """Test MACD calculation."""
        indicators = TechnicalIndicators(
            indicators=[{"name": "macd", "fast_period": 12, "slow_period": 26}],
            normalize=True,
        )
        result = indicators.fit_transform(sample_ohlcv_data)

        assert "macd" in result.columns
        assert "macd_signal" in result.columns

    def test_multiple_indicators(self, sample_ohlcv_data: pd.DataFrame) -> None:
        """Test multiple indicators."""
        indicators = TechnicalIndicators(
            indicators=[
                {"name": "rsi", "period": 14},
                {"name": "macd"},
                {"name": "atr", "period": 14},
            ],
            normalize=True,
        )
        result = indicators.fit_transform(sample_ohlcv_data)

        assert "rsi" in result.columns
        assert "macd" in result.columns
        assert "atr" in result.columns


class TestPreprocessingPipeline:
    """Tests for PreprocessingPipeline."""

    def test_full_pipeline(self, sample_ohlcv_data: pd.DataFrame) -> None:
        """Test full preprocessing pipeline."""
        from trading_agent.preprocessing.pipeline import create_default_pipeline

        pipeline = create_default_pipeline(lookback_window=20)
        result = pipeline.fit_transform(sample_ohlcv_data)

        # Should have more columns (indicators added)
        assert len(result.columns) > len(sample_ohlcv_data.columns)

        # Should have no NaN after dropping
        assert not result.isnull().any().any()

    def test_pipeline_serialization(self, sample_ohlcv_data: pd.DataFrame, tmp_path) -> None:
        """Test pipeline save/load."""
        from trading_agent.preprocessing.pipeline import create_default_pipeline

        pipeline = create_default_pipeline()
        pipeline.fit(sample_ohlcv_data)

        # Save
        save_path = tmp_path / "pipeline.pkl"
        pipeline.save(save_path)

        # Load
        loaded = PreprocessingPipeline.load(save_path)

        # Compare outputs
        original_output = pipeline.transform(sample_ohlcv_data)
        loaded_output = loaded.transform(sample_ohlcv_data)

        pd.testing.assert_frame_equal(original_output, loaded_output)
