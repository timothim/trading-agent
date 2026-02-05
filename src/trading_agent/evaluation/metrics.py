"""
Performance metrics for trading evaluation.

Implements standard financial metrics including Sharpe ratio,
Sortino ratio, maximum drawdown, and more.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray


@dataclass
class PerformanceMetrics:
    """Container for performance metrics."""

    # Returns
    total_return: float
    annualized_return: float
    cumulative_returns: NDArray[np.floating]

    # Risk-adjusted
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float

    # Risk
    volatility: float
    max_drawdown: float
    var_95: float  # Value at Risk 95%
    cvar_95: float  # Conditional VaR 95%

    # Trading
    n_trades: int
    win_rate: float
    profit_factor: float
    avg_trade_return: float

    @classmethod
    def from_portfolio_values(
        cls,
        portfolio_values: list[float] | NDArray,
        positions: list[float] | NDArray | None = None,
        periods_per_year: int = 24 * 365,  # Hourly for crypto
        risk_free_rate: float = 0.0,
    ) -> "PerformanceMetrics":
        """
        Calculate metrics from portfolio values.

        Args:
            portfolio_values: Array of portfolio values over time.
            positions: Optional array of position sizes.
            periods_per_year: Number of periods per year for annualization.
            risk_free_rate: Annual risk-free rate.

        Returns:
            PerformanceMetrics instance.
        """
        values = np.array(portfolio_values)
        n = len(values)

        if n < 2:
            return cls._empty_metrics()

        # Calculate returns
        returns = np.diff(values) / values[:-1]
        log_returns = np.log(values[1:] / values[:-1])

        # Cumulative returns
        cumulative = values / values[0] - 1

        # Total return
        total_return = (values[-1] / values[0]) - 1

        # Annualized return
        n_periods = len(returns)
        if n_periods > 0:
            annualized_return = (1 + total_return) ** (periods_per_year / n_periods) - 1
        else:
            annualized_return = 0.0

        # Volatility (annualized)
        volatility = np.std(returns) * np.sqrt(periods_per_year)

        # Sharpe ratio
        excess_returns = returns - risk_free_rate / periods_per_year
        if np.std(excess_returns) > 1e-10:
            sharpe = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(periods_per_year)
        else:
            sharpe = 0.0

        # Sortino ratio (only penalize downside)
        downside_returns = returns[returns < 0]
        if len(downside_returns) > 0:
            downside_std = np.sqrt(np.mean(downside_returns**2))
            if downside_std > 1e-10:
                sortino = np.mean(excess_returns) / downside_std * np.sqrt(periods_per_year)
            else:
                sortino = 0.0
        else:
            sortino = np.inf if np.mean(excess_returns) > 0 else 0.0

        # Maximum drawdown
        peak = np.maximum.accumulate(values)
        drawdown = (peak - values) / peak
        max_dd = np.max(drawdown)

        # Calmar ratio (return / max drawdown)
        calmar = annualized_return / max_dd if max_dd > 1e-10 else 0.0

        # Value at Risk (95%)
        var_95 = np.percentile(returns, 5)

        # Conditional VaR (Expected Shortfall)
        cvar_95 = np.mean(returns[returns <= var_95]) if len(returns[returns <= var_95]) > 0 else var_95

        # Trading metrics
        if positions is not None:
            positions = np.array(positions)
            position_changes = np.diff(positions)
            trades = np.abs(position_changes) > 1e-8
            n_trades = int(np.sum(trades))

            # Trade returns (approximate)
            trade_indices = np.where(trades)[0]
            if len(trade_indices) > 1:
                trade_returns = []
                for i in range(len(trade_indices) - 1):
                    start_idx = trade_indices[i]
                    end_idx = trade_indices[i + 1]
                    trade_ret = (values[end_idx] / values[start_idx]) - 1
                    trade_returns.append(trade_ret)

                trade_returns = np.array(trade_returns)
                winning_trades = trade_returns > 0
                win_rate = np.mean(winning_trades) if len(trade_returns) > 0 else 0.0

                gross_profit = np.sum(trade_returns[trade_returns > 0])
                gross_loss = abs(np.sum(trade_returns[trade_returns < 0]))
                profit_factor = gross_profit / gross_loss if gross_loss > 1e-10 else np.inf

                avg_trade = np.mean(trade_returns) if len(trade_returns) > 0 else 0.0
            else:
                win_rate = 0.0
                profit_factor = 0.0
                avg_trade = 0.0
        else:
            n_trades = 0
            win_rate = 0.0
            profit_factor = 0.0
            avg_trade = 0.0

        return cls(
            total_return=float(total_return),
            annualized_return=float(annualized_return),
            cumulative_returns=cumulative,
            sharpe_ratio=float(sharpe),
            sortino_ratio=float(sortino) if np.isfinite(sortino) else 0.0,
            calmar_ratio=float(calmar),
            volatility=float(volatility),
            max_drawdown=float(max_dd),
            var_95=float(var_95),
            cvar_95=float(cvar_95),
            n_trades=n_trades,
            win_rate=float(win_rate),
            profit_factor=float(profit_factor) if np.isfinite(profit_factor) else 0.0,
            avg_trade_return=float(avg_trade),
        )

    @classmethod
    def _empty_metrics(cls) -> "PerformanceMetrics":
        """Create empty metrics instance."""
        return cls(
            total_return=0.0,
            annualized_return=0.0,
            cumulative_returns=np.array([0.0]),
            sharpe_ratio=0.0,
            sortino_ratio=0.0,
            calmar_ratio=0.0,
            volatility=0.0,
            max_drawdown=0.0,
            var_95=0.0,
            cvar_95=0.0,
            n_trades=0,
            win_rate=0.0,
            profit_factor=0.0,
            avg_trade_return=0.0,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "total_return": self.total_return,
            "annualized_return": self.annualized_return,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "calmar_ratio": self.calmar_ratio,
            "volatility": self.volatility,
            "max_drawdown": self.max_drawdown,
            "var_95": self.var_95,
            "cvar_95": self.cvar_95,
            "n_trades": self.n_trades,
            "win_rate": self.win_rate,
            "profit_factor": self.profit_factor,
            "avg_trade_return": self.avg_trade_return,
        }

    def summary(self) -> str:
        """Get summary string."""
        return (
            f"Performance Summary:\n"
            f"  Total Return: {self.total_return*100:.2f}%\n"
            f"  Annualized Return: {self.annualized_return*100:.2f}%\n"
            f"  Sharpe Ratio: {self.sharpe_ratio:.2f}\n"
            f"  Sortino Ratio: {self.sortino_ratio:.2f}\n"
            f"  Max Drawdown: {self.max_drawdown*100:.2f}%\n"
            f"  Volatility: {self.volatility*100:.2f}%\n"
            f"  Trades: {self.n_trades}\n"
            f"  Win Rate: {self.win_rate*100:.1f}%"
        )


def calculate_sharpe_ratio(
    returns: NDArray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Calculate annualized Sharpe ratio."""
    excess_returns = returns - risk_free_rate / periods_per_year
    if np.std(excess_returns) < 1e-10:
        return 0.0
    return np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(periods_per_year)


def calculate_sortino_ratio(
    returns: NDArray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Calculate annualized Sortino ratio."""
    excess_returns = returns - risk_free_rate / periods_per_year
    downside = returns[returns < 0]

    if len(downside) == 0:
        return np.inf if np.mean(excess_returns) > 0 else 0.0

    downside_std = np.sqrt(np.mean(downside**2))
    if downside_std < 1e-10:
        return 0.0

    return np.mean(excess_returns) / downside_std * np.sqrt(periods_per_year)


def calculate_max_drawdown(values: NDArray) -> tuple[float, int, int]:
    """
    Calculate maximum drawdown and its location.

    Returns:
        Tuple of (max_drawdown, peak_idx, trough_idx).
    """
    peak = np.maximum.accumulate(values)
    drawdown = (peak - values) / peak

    max_dd_idx = np.argmax(drawdown)
    max_dd = drawdown[max_dd_idx]

    # Find peak before trough
    peak_idx = np.argmax(values[:max_dd_idx + 1])

    return float(max_dd), int(peak_idx), int(max_dd_idx)


def calculate_calmar_ratio(
    returns: NDArray,
    values: NDArray,
    periods_per_year: int = 252,
) -> float:
    """Calculate Calmar ratio (annualized return / max drawdown)."""
    total_return = (values[-1] / values[0]) - 1
    n_periods = len(returns)

    if n_periods == 0:
        return 0.0

    annualized_return = (1 + total_return) ** (periods_per_year / n_periods) - 1

    max_dd, _, _ = calculate_max_drawdown(values)

    if max_dd < 1e-10:
        return 0.0

    return annualized_return / max_dd
