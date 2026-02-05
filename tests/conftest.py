"""
Pytest fixtures for trading agent tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_agent.utils.config import Config


@pytest.fixture
def sample_ohlcv_data() -> pd.DataFrame:
    """Generate sample OHLCV data for testing."""
    np.random.seed(42)
    n_samples = 1000

    # Generate random walk price
    returns = np.random.randn(n_samples) * 0.02
    prices = 100 * np.exp(np.cumsum(returns))

    # Generate OHLCV
    data = pd.DataFrame(
        {
            "timestamp": pd.date_range("2023-01-01", periods=n_samples, freq="1h"),
            "open": prices * (1 + np.random.randn(n_samples) * 0.005),
            "high": prices * (1 + np.abs(np.random.randn(n_samples)) * 0.01),
            "low": prices * (1 - np.abs(np.random.randn(n_samples)) * 0.01),
            "close": prices,
            "volume": np.random.randint(100, 10000, n_samples).astype(float),
        }
    )

    # Ensure high >= open, close and low <= open, close
    data["high"] = data[["open", "high", "close"]].max(axis=1)
    data["low"] = data[["open", "low", "close"]].min(axis=1)

    return data


@pytest.fixture
def default_config() -> Config:
    """Create default configuration for testing."""
    return Config()


@pytest.fixture
def small_config() -> Config:
    """Create small configuration for fast tests."""
    config = Config()

    # Reduce sizes for testing
    config.environment.window_size = 10
    config.training.n_envs = 2
    config.training.total_timesteps = 1000
    config.ppo.n_steps = 64
    config.ppo.batch_size = 32

    return config


@pytest.fixture
def preprocessed_data(sample_ohlcv_data: pd.DataFrame) -> pd.DataFrame:
    """Generate preprocessed data for testing."""
    from trading_agent.preprocessing.pipeline import create_default_pipeline

    pipeline = create_default_pipeline(lookback_window=10)
    return pipeline.fit_transform(sample_ohlcv_data)
