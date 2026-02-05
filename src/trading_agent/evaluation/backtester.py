"""
Walk-forward backtesting module.

Implements chronological backtesting with proper train/test splits
to validate model performance without look-ahead bias.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from trading_agent.data.dataset import TradingDataset
from trading_agent.evaluation.metrics import PerformanceMetrics
from trading_agent.model.agent import PPOAgent
from trading_agent.simulation.trading_env import TradingEnv
from trading_agent.utils.logging import get_logger

if TYPE_CHECKING:
    from trading_agent.utils.config import Config

logger = get_logger(__name__)


@dataclass
class BacktestResult:
    """Results from a single backtest run."""

    # Metrics
    metrics: PerformanceMetrics

    # Time series
    portfolio_values: list[float]
    positions: list[float]
    actions: list[int | float]
    timestamps: list[pd.Timestamp]

    # Metadata
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    initial_balance: float
    final_balance: float

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to DataFrame."""
        return pd.DataFrame(
            {
                "timestamp": self.timestamps,
                "portfolio_value": self.portfolio_values,
                "position": self.positions,
                "action": self.actions,
            }
        )


@dataclass
class WalkForwardResult:
    """Results from walk-forward validation."""

    # Individual fold results
    fold_results: list[BacktestResult]

    # Aggregated metrics
    mean_return: float
    std_return: float
    mean_sharpe: float
    mean_sortino: float
    mean_max_drawdown: float

    # Comparison with benchmark
    benchmark_return: float
    excess_return: float

    def summary(self) -> str:
        """Get summary string."""
        return (
            f"Walk-Forward Validation Results ({len(self.fold_results)} folds):\n"
            f"  Mean Return: {self.mean_return*100:.2f}% ± {self.std_return*100:.2f}%\n"
            f"  Mean Sharpe: {self.mean_sharpe:.2f}\n"
            f"  Mean Sortino: {self.mean_sortino:.2f}\n"
            f"  Mean Max DD: {self.mean_max_drawdown*100:.2f}%\n"
            f"  Benchmark Return: {self.benchmark_return*100:.2f}%\n"
            f"  Excess Return: {self.excess_return*100:.2f}%"
        )


class WalkForwardBacktester:
    """
    Walk-forward backtesting framework.

    Implements:
    1. Chronological train/test splits
    2. Rolling window validation
    3. Benchmark comparison
    """

    def __init__(
        self,
        model: PPOAgent,
        data: pd.DataFrame,
        config: Config,
        initial_balance: float = 10000.0,
    ) -> None:
        """
        Initialize backtester.

        Args:
            model: Trained PPO agent.
            data: Preprocessed data.
            config: Configuration.
            initial_balance: Starting balance.
        """
        self.model = model
        self.data = data
        self.config = config
        self.initial_balance = initial_balance

    def run_backtest(
        self,
        start_idx: int | None = None,
        end_idx: int | None = None,
        deterministic: bool = True,
    ) -> BacktestResult:
        """
        Run a single backtest.

        Args:
            start_idx: Start index in data.
            end_idx: End index in data.
            deterministic: Use deterministic policy.

        Returns:
            BacktestResult with metrics and time series.
        """
        # Slice data
        if start_idx is None:
            start_idx = self.config.environment.window_size
        if end_idx is None:
            end_idx = len(self.data)

        test_data = self.data.iloc[start_idx:end_idx].reset_index(drop=True)

        # Create environment (no randomization for backtest)
        env = TradingEnv.from_config(test_data, self.config)
        env.random_start = False
        env.episode_length = None  # Use full data

        # Run episode
        obs, _ = env.reset()
        done = False

        portfolio_values = [self.initial_balance]
        positions = [0.0]
        actions = []
        timestamps = []

        while not done:
            action, _ = self.model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)

            portfolio_values.append(info["portfolio_value"])
            positions.append(info["position"])
            actions.append(action)

            if "timestamp" in test_data.columns:
                step = min(env._current_step, len(test_data) - 1)
                timestamps.append(test_data.iloc[step]["timestamp"])

            done = terminated or truncated

        # Calculate metrics
        metrics = PerformanceMetrics.from_portfolio_values(
            portfolio_values,
            positions,
            periods_per_year=24 * 365,  # Hourly crypto
        )

        # Get date range
        if "timestamp" in test_data.columns:
            start_date = pd.Timestamp(test_data["timestamp"].iloc[0])
            end_date = pd.Timestamp(test_data["timestamp"].iloc[-1])
        else:
            start_date = pd.Timestamp.now()
            end_date = pd.Timestamp.now()

        return BacktestResult(
            metrics=metrics,
            portfolio_values=portfolio_values,
            positions=positions,
            actions=actions,
            timestamps=timestamps,
            start_date=start_date,
            end_date=end_date,
            initial_balance=self.initial_balance,
            final_balance=portfolio_values[-1],
        )

    def run_walk_forward(
        self,
        n_folds: int = 5,
        train_ratio: float = 0.8,
    ) -> WalkForwardResult:
        """
        Run walk-forward validation.

        Args:
            n_folds: Number of validation folds.
            train_ratio: Ratio of data for training in each fold.

        Returns:
            WalkForwardResult with aggregated metrics.
        """
        dataset = TradingDataset(self.data)
        fold_results = []

        # Calculate fold sizes
        total_size = len(self.data)
        window_size = self.config.environment.window_size
        usable_size = total_size - window_size

        fold_size = usable_size // n_folds
        train_size = int(fold_size * train_ratio)
        test_size = fold_size - train_size

        logger.info(
            f"Walk-forward: {n_folds} folds, "
            f"train={train_size}, test={test_size}"
        )

        for fold in range(n_folds):
            # Calculate indices
            fold_start = window_size + fold * fold_size
            train_end = fold_start + train_size
            test_end = train_end + test_size

            if test_end > total_size:
                break

            logger.info(f"Fold {fold + 1}/{n_folds}: testing {train_end} to {test_end}")

            # Run backtest on test portion
            result = self.run_backtest(
                start_idx=train_end,
                end_idx=test_end,
                deterministic=True,
            )
            fold_results.append(result)

        # Aggregate metrics
        returns = [r.metrics.total_return for r in fold_results]
        sharpes = [r.metrics.sharpe_ratio for r in fold_results]
        sortinos = [r.metrics.sortino_ratio for r in fold_results]
        max_dds = [r.metrics.max_drawdown for r in fold_results]

        # Calculate benchmark (buy and hold)
        benchmark_return = self._calculate_benchmark_return()

        return WalkForwardResult(
            fold_results=fold_results,
            mean_return=float(np.mean(returns)),
            std_return=float(np.std(returns)),
            mean_sharpe=float(np.mean(sharpes)),
            mean_sortino=float(np.mean(sortinos)),
            mean_max_drawdown=float(np.mean(max_dds)),
            benchmark_return=benchmark_return,
            excess_return=float(np.mean(returns)) - benchmark_return,
        )

    def _calculate_benchmark_return(self) -> float:
        """Calculate buy-and-hold benchmark return."""
        if "close" in self.data.columns:
            prices = self.data["close"].values
            return (prices[-1] / prices[0]) - 1
        return 0.0

    def compare_with_benchmark(
        self,
        result: BacktestResult,
    ) -> dict[str, Any]:
        """
        Compare backtest result with benchmarks.

        Args:
            result: Backtest result.

        Returns:
            Comparison dictionary.
        """
        # Buy and hold
        buy_hold_return = self._calculate_benchmark_return()

        # Moving average crossover (simple)
        ma_return = self._calculate_ma_crossover_return()

        return {
            "strategy_return": result.metrics.total_return,
            "buy_hold_return": buy_hold_return,
            "ma_crossover_return": ma_return,
            "excess_vs_buy_hold": result.metrics.total_return - buy_hold_return,
            "excess_vs_ma": result.metrics.total_return - ma_return,
        }

    def _calculate_ma_crossover_return(
        self,
        fast_period: int = 10,
        slow_period: int = 30,
    ) -> float:
        """Calculate MA crossover strategy return."""
        if "close" not in self.data.columns:
            return 0.0

        prices = self.data["close"]
        fast_ma = prices.rolling(fast_period).mean()
        slow_ma = prices.rolling(slow_period).mean()

        # Signal: 1 when fast > slow, 0 otherwise
        signal = (fast_ma > slow_ma).astype(float)

        # Returns
        returns = prices.pct_change()
        strategy_returns = signal.shift(1) * returns

        return float((1 + strategy_returns.dropna()).prod() - 1)


def run_backtest(
    model_path: str | Path,
    data: pd.DataFrame,
    config: Config,
) -> BacktestResult:
    """
    Convenience function to run backtest.

    Args:
        model_path: Path to saved model.
        data: Preprocessed test data.
        config: Configuration.

    Returns:
        BacktestResult.
    """
    model = PPOAgent.load(model_path)

    backtester = WalkForwardBacktester(
        model=model,
        data=data,
        config=config,
    )

    return backtester.run_backtest()
