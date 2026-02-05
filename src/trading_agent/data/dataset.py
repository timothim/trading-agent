"""
Dataset management utilities for training data.

Provides classes for managing, splitting, and iterating over trading data.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from trading_agent.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class DataSplit:
    """Represents a chronological data split."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    @property
    def train_dates(self) -> tuple[datetime, datetime]:
        """Get train date range."""
        return (
            self.train["timestamp"].min().to_pydatetime(),
            self.train["timestamp"].max().to_pydatetime(),
        )

    @property
    def validation_dates(self) -> tuple[datetime, datetime]:
        """Get validation date range."""
        return (
            self.validation["timestamp"].min().to_pydatetime(),
            self.validation["timestamp"].max().to_pydatetime(),
        )

    @property
    def test_dates(self) -> tuple[datetime, datetime]:
        """Get test date range."""
        return (
            self.test["timestamp"].min().to_pydatetime(),
            self.test["timestamp"].max().to_pydatetime(),
        )


class TradingDataset:
    """
    Dataset class for managing trading data.

    Provides utilities for loading, splitting, and iterating over data.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        timestamp_col: str = "timestamp",
        price_col: str = "close",
    ) -> None:
        """
        Initialize the dataset.

        Args:
            data: DataFrame with OHLCV data.
            timestamp_col: Name of timestamp column.
            price_col: Name of price column for returns calculation.
        """
        self.data = data.copy()
        self.timestamp_col = timestamp_col
        self.price_col = price_col

        # Ensure timestamp column is datetime
        if not pd.api.types.is_datetime64_any_dtype(self.data[timestamp_col]):
            self.data[timestamp_col] = pd.to_datetime(self.data[timestamp_col])

        # Sort by timestamp
        self.data = self.data.sort_values(timestamp_col).reset_index(drop=True)

        logger.info(
            f"Initialized dataset with {len(self.data)} samples "
            f"from {self.data[timestamp_col].min()} to {self.data[timestamp_col].max()}"
        )

    @classmethod
    def from_parquet(cls, path: str | Path, **kwargs) -> "TradingDataset":
        """Load dataset from parquet file."""
        data = pd.read_parquet(path)
        return cls(data, **kwargs)

    @classmethod
    def from_csv(cls, path: str | Path, **kwargs) -> "TradingDataset":
        """Load dataset from CSV file."""
        data = pd.read_csv(path)
        return cls(data, **kwargs)

    def __len__(self) -> int:
        """Get number of samples."""
        return len(self.data)

    def __getitem__(self, idx: int | slice) -> pd.DataFrame:
        """Get sample(s) by index."""
        if isinstance(idx, slice):
            return self.data.iloc[idx]
        return self.data.iloc[[idx]]

    @property
    def start_date(self) -> datetime:
        """Get dataset start date."""
        return self.data[self.timestamp_col].min().to_pydatetime()

    @property
    def end_date(self) -> datetime:
        """Get dataset end date."""
        return self.data[self.timestamp_col].max().to_pydatetime()

    @property
    def columns(self) -> list[str]:
        """Get column names."""
        return list(self.data.columns)

    def split(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
    ) -> DataSplit:
        """
        Split data chronologically into train/validation/test sets.

        Args:
            train_ratio: Fraction of data for training.
            val_ratio: Fraction of data for validation.
            test_ratio: Fraction of data for testing.

        Returns:
            DataSplit with train, validation, and test DataFrames.
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1"

        n = len(self.data)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        train_data = self.data.iloc[:train_end].copy()
        val_data = self.data.iloc[train_end:val_end].copy()
        test_data = self.data.iloc[val_end:].copy()

        logger.info(
            f"Split data: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}"
        )

        return DataSplit(train=train_data, validation=val_data, test=test_data)

    def get_date_range(
        self,
        start_date: str | datetime,
        end_date: str | datetime,
    ) -> pd.DataFrame:
        """
        Get data within a date range.

        Args:
            start_date: Start date.
            end_date: End date.

        Returns:
            DataFrame filtered to date range.
        """
        if isinstance(start_date, str):
            start_date = datetime.fromisoformat(start_date)
        if isinstance(end_date, str):
            end_date = datetime.fromisoformat(end_date)

        mask = (self.data[self.timestamp_col] >= pd.Timestamp(start_date)) & (
            self.data[self.timestamp_col] <= pd.Timestamp(end_date)
        )
        return self.data[mask].copy()

    def rolling_windows(
        self,
        window_size: int,
        step_size: int = 1,
    ) -> Iterator[pd.DataFrame]:
        """
        Generate rolling windows over the data.

        Args:
            window_size: Size of each window.
            step_size: Step between windows.

        Yields:
            DataFrames of size window_size.
        """
        for i in range(0, len(self.data) - window_size + 1, step_size):
            yield self.data.iloc[i : i + window_size].copy()

    def walk_forward_splits(
        self,
        train_size: int,
        test_size: int,
        step_size: int | None = None,
    ) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Generate walk-forward validation splits.

        Args:
            train_size: Number of samples for training.
            test_size: Number of samples for testing.
            step_size: Step between splits (default: test_size).

        Yields:
            Tuples of (train_data, test_data).
        """
        if step_size is None:
            step_size = test_size

        total_size = train_size + test_size

        for i in range(0, len(self.data) - total_size + 1, step_size):
            train_data = self.data.iloc[i : i + train_size].copy()
            test_data = self.data.iloc[i + train_size : i + total_size].copy()
            yield train_data, test_data

    def compute_returns(self, periods: int = 1) -> pd.Series:
        """
        Compute simple returns.

        Args:
            periods: Number of periods for return calculation.

        Returns:
            Series of returns.
        """
        return self.data[self.price_col].pct_change(periods)

    def compute_log_returns(self, periods: int = 1) -> pd.Series:
        """
        Compute log returns.

        Args:
            periods: Number of periods for return calculation.

        Returns:
            Series of log returns.
        """
        return np.log(self.data[self.price_col] / self.data[self.price_col].shift(periods))

    def to_numpy(self, columns: list[str] | None = None) -> np.ndarray:
        """
        Convert to numpy array.

        Args:
            columns: Columns to include (default: all numeric).

        Returns:
            Numpy array.
        """
        if columns is None:
            columns = self.data.select_dtypes(include=[np.number]).columns.tolist()
        return self.data[columns].to_numpy()

    def save(self, path: str | Path, format: str = "parquet") -> None:
        """
        Save dataset to file.

        Args:
            path: Output file path.
            format: File format ("parquet" or "csv").
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if format == "parquet":
            self.data.to_parquet(path, index=False)
        elif format == "csv":
            self.data.to_csv(path, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")

        logger.info(f"Saved dataset to {path}")

    def describe(self) -> pd.DataFrame:
        """Get statistical summary of the dataset."""
        return self.data.describe()

    def info(self) -> dict:
        """Get dataset information."""
        return {
            "n_samples": len(self.data),
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
            "columns": self.columns,
            "dtypes": {col: str(dtype) for col, dtype in self.data.dtypes.items()},
            "memory_mb": self.data.memory_usage(deep=True).sum() / (1024 * 1024),
        }
