"""
Performance visualization utilities.

Provides functions for plotting equity curves, drawdowns,
and other trading performance visualizations.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

if TYPE_CHECKING:
    from trading_agent.evaluation.backtester import BacktestResult, WalkForwardResult
    from trading_agent.evaluation.metrics import PerformanceMetrics

# Set style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["font.size"] = 10


class PerformanceVisualizer:
    """Visualizer for trading performance."""

    def __init__(self, save_dir: str | Path | None = None) -> None:
        """
        Initialize visualizer.

        Args:
            save_dir: Directory to save plots.
        """
        self.save_dir = Path(save_dir) if save_dir else None
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)

    def plot_equity_curve(
        self,
        result: BacktestResult,
        benchmark_values: list[float] | None = None,
        title: str = "Portfolio Equity Curve",
        save_name: str | None = None,
    ) -> plt.Figure:
        """
        Plot equity curve.

        Args:
            result: Backtest result.
            benchmark_values: Optional benchmark values.
            title: Plot title.
            save_name: Filename to save.

        Returns:
            Matplotlib figure.
        """
        fig, ax = plt.subplots(figsize=(14, 6))

        # Portfolio values
        values = np.array(result.portfolio_values)
        x = np.arange(len(values))

        ax.plot(x, values, label="Strategy", linewidth=2, color="blue")

        # Benchmark
        if benchmark_values is not None:
            benchmark = np.array(benchmark_values)
            ax.plot(x, benchmark, label="Benchmark", linewidth=2, color="gray", alpha=0.7)

        # Formatting
        ax.set_xlabel("Time Step")
        ax.set_ylabel("Portfolio Value ($)")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Add return annotation
        total_return = (values[-1] / values[0] - 1) * 100
        ax.annotate(
            f"Return: {total_return:.1f}%",
            xy=(0.02, 0.98),
            xycoords="axes fraction",
            fontsize=12,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

        plt.tight_layout()

        if save_name and self.save_dir:
            fig.savefig(self.save_dir / save_name, dpi=150, bbox_inches="tight")

        return fig

    def plot_drawdown(
        self,
        result: BacktestResult,
        title: str = "Drawdown",
        save_name: str | None = None,
    ) -> plt.Figure:
        """
        Plot drawdown chart.

        Args:
            result: Backtest result.
            title: Plot title.
            save_name: Filename to save.

        Returns:
            Matplotlib figure.
        """
        fig, ax = plt.subplots(figsize=(14, 4))

        values = np.array(result.portfolio_values)
        peak = np.maximum.accumulate(values)
        drawdown = (peak - values) / peak * 100  # As percentage

        x = np.arange(len(drawdown))

        ax.fill_between(x, 0, -drawdown, color="red", alpha=0.3)
        ax.plot(x, -drawdown, color="red", linewidth=1)

        ax.set_xlabel("Time Step")
        ax.set_ylabel("Drawdown (%)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

        # Max drawdown annotation
        max_dd = np.max(drawdown)
        max_dd_idx = np.argmax(drawdown)
        ax.annotate(
            f"Max DD: {max_dd:.1f}%",
            xy=(max_dd_idx, -max_dd),
            xytext=(max_dd_idx + len(drawdown) * 0.05, -max_dd * 0.5),
            arrowprops=dict(arrowstyle="->", color="red"),
            fontsize=10,
            color="red",
        )

        plt.tight_layout()

        if save_name and self.save_dir:
            fig.savefig(self.save_dir / save_name, dpi=150, bbox_inches="tight")

        return fig

    def plot_positions(
        self,
        result: BacktestResult,
        title: str = "Position Over Time",
        save_name: str | None = None,
    ) -> plt.Figure:
        """
        Plot position history.

        Args:
            result: Backtest result.
            title: Plot title.
            save_name: Filename to save.

        Returns:
            Matplotlib figure.
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

        positions = np.array(result.positions)
        values = np.array(result.portfolio_values)
        x = np.arange(len(positions))

        # Portfolio value
        ax1.plot(x, values, label="Portfolio Value", color="blue", linewidth=1.5)
        ax1.set_ylabel("Portfolio Value ($)")
        ax1.set_title(title)
        ax1.legend(loc="upper left")
        ax1.grid(True, alpha=0.3)

        # Position
        ax2.fill_between(
            x,
            0,
            positions,
            where=np.array(positions) > 0,
            color="green",
            alpha=0.3,
            label="Long",
        )
        ax2.fill_between(
            x,
            0,
            positions,
            where=np.array(positions) < 0,
            color="red",
            alpha=0.3,
            label="Short",
        )
        ax2.axhline(y=0, color="black", linestyle="-", linewidth=0.5)
        ax2.set_xlabel("Time Step")
        ax2.set_ylabel("Position")
        ax2.legend(loc="upper left")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_name and self.save_dir:
            fig.savefig(self.save_dir / save_name, dpi=150, bbox_inches="tight")

        return fig

    def plot_action_distribution(
        self,
        result: BacktestResult,
        title: str = "Action Distribution",
        save_name: str | None = None,
    ) -> plt.Figure:
        """
        Plot distribution of actions taken.

        Args:
            result: Backtest result.
            title: Plot title.
            save_name: Filename to save.

        Returns:
            Matplotlib figure.
        """
        fig, ax = plt.subplots(figsize=(8, 6))

        actions = np.array(result.actions)

        if actions.dtype in [np.float32, np.float64]:
            # Continuous actions
            ax.hist(actions, bins=50, edgecolor="black", alpha=0.7)
            ax.set_xlabel("Action Value")
        else:
            # Discrete actions
            unique, counts = np.unique(actions, return_counts=True)
            labels = ["Hold", "Buy", "Sell"]
            colors = ["gray", "green", "red"]

            ax.bar(
                [labels[int(u)] for u in unique],
                counts,
                color=[colors[int(u)] for u in unique],
                edgecolor="black",
            )
            ax.set_xlabel("Action")

        ax.set_ylabel("Count")
        ax.set_title(title)
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()

        if save_name and self.save_dir:
            fig.savefig(self.save_dir / save_name, dpi=150, bbox_inches="tight")

        return fig

    def plot_metrics_summary(
        self,
        metrics: PerformanceMetrics,
        title: str = "Performance Metrics",
        save_name: str | None = None,
    ) -> plt.Figure:
        """
        Plot metrics summary as bar chart.

        Args:
            metrics: Performance metrics.
            title: Plot title.
            save_name: Filename to save.

        Returns:
            Matplotlib figure.
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Returns metrics
        returns_metrics = {
            "Total Return": metrics.total_return * 100,
            "Ann. Return": metrics.annualized_return * 100,
            "Volatility": metrics.volatility * 100,
            "Max Drawdown": metrics.max_drawdown * 100,
        }

        ax = axes[0]
        colors = ["green" if v > 0 else "red" for v in returns_metrics.values()]
        ax.barh(list(returns_metrics.keys()), list(returns_metrics.values()), color=colors)
        ax.set_xlabel("Percentage (%)")
        ax.set_title("Return Metrics")
        ax.axvline(x=0, color="black", linewidth=0.5)

        # Risk-adjusted metrics
        risk_metrics = {
            "Sharpe": metrics.sharpe_ratio,
            "Sortino": metrics.sortino_ratio,
            "Calmar": metrics.calmar_ratio,
        }

        ax = axes[1]
        colors = ["green" if v > 0 else "red" for v in risk_metrics.values()]
        ax.barh(list(risk_metrics.keys()), list(risk_metrics.values()), color=colors)
        ax.set_xlabel("Ratio")
        ax.set_title("Risk-Adjusted Metrics")
        ax.axvline(x=0, color="black", linewidth=0.5)

        # Trading metrics
        trade_metrics = {
            "Win Rate": metrics.win_rate * 100,
            "Profit Factor": metrics.profit_factor,
            "Avg Trade": metrics.avg_trade_return * 100,
        }

        ax = axes[2]
        ax.barh(list(trade_metrics.keys()), list(trade_metrics.values()), color="blue")
        ax.set_xlabel("Value")
        ax.set_title("Trading Metrics")

        fig.suptitle(title, fontsize=14, fontweight="bold")
        plt.tight_layout()

        if save_name and self.save_dir:
            fig.savefig(self.save_dir / save_name, dpi=150, bbox_inches="tight")

        return fig

    def plot_walk_forward_results(
        self,
        result: WalkForwardResult,
        title: str = "Walk-Forward Validation",
        save_name: str | None = None,
    ) -> plt.Figure:
        """
        Plot walk-forward validation results.

        Args:
            result: Walk-forward result.
            title: Plot title.
            save_name: Filename to save.

        Returns:
            Matplotlib figure.
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        n_folds = len(result.fold_results)
        folds = np.arange(1, n_folds + 1)

        # Returns by fold
        ax = axes[0, 0]
        returns = [r.metrics.total_return * 100 for r in result.fold_results]
        colors = ["green" if r > 0 else "red" for r in returns]
        ax.bar(folds, returns, color=colors)
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.axhline(y=result.benchmark_return * 100, color="gray", linestyle="--", label="Benchmark")
        ax.set_xlabel("Fold")
        ax.set_ylabel("Return (%)")
        ax.set_title("Return by Fold")
        ax.legend()

        # Sharpe by fold
        ax = axes[0, 1]
        sharpes = [r.metrics.sharpe_ratio for r in result.fold_results]
        ax.bar(folds, sharpes, color="blue")
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.set_xlabel("Fold")
        ax.set_ylabel("Sharpe Ratio")
        ax.set_title("Sharpe Ratio by Fold")

        # Cumulative equity curves
        ax = axes[1, 0]
        for i, fold_result in enumerate(result.fold_results):
            values = np.array(fold_result.portfolio_values)
            normalized = values / values[0]
            ax.plot(normalized, label=f"Fold {i+1}", alpha=0.7)
        ax.set_xlabel("Time Step")
        ax.set_ylabel("Normalized Value")
        ax.set_title("Equity Curves (Normalized)")
        ax.legend(loc="upper left")

        # Max drawdown by fold
        ax = axes[1, 1]
        max_dds = [r.metrics.max_drawdown * 100 for r in result.fold_results]
        ax.bar(folds, max_dds, color="red")
        ax.set_xlabel("Fold")
        ax.set_ylabel("Max Drawdown (%)")
        ax.set_title("Max Drawdown by Fold")

        fig.suptitle(title, fontsize=14, fontweight="bold")
        plt.tight_layout()

        if save_name and self.save_dir:
            fig.savefig(self.save_dir / save_name, dpi=150, bbox_inches="tight")

        return fig

    def create_full_report(
        self,
        result: BacktestResult,
        benchmark_values: list[float] | None = None,
    ) -> list[plt.Figure]:
        """
        Create full performance report with all plots.

        Args:
            result: Backtest result.
            benchmark_values: Optional benchmark values.

        Returns:
            List of figures.
        """
        figures = []

        figures.append(self.plot_equity_curve(result, benchmark_values, save_name="equity_curve.png"))
        figures.append(self.plot_drawdown(result, save_name="drawdown.png"))
        figures.append(self.plot_positions(result, save_name="positions.png"))
        figures.append(self.plot_action_distribution(result, save_name="actions.png"))
        figures.append(self.plot_metrics_summary(result.metrics, save_name="metrics.png"))

        return figures
