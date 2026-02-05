"""
Reward function implementations for the trading environment.

Implements various reward formulations including:
- Simple PnL reward
- Risk-adjusted reward (penalize volatility)
- Sharpe-based reward
- Sortino-based reward
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from trading_agent.utils.config import RewardConfig


class RewardFunction(ABC):
    """Abstract base class for reward functions."""

    @abstractmethod
    def calculate(
        self,
        portfolio_value: float,
        previous_value: float,
        position: float,
        action: int | float | NDArray,
        info: dict[str, Any],
    ) -> float:
        """
        Calculate step reward.

        Args:
            portfolio_value: Current portfolio value.
            previous_value: Previous portfolio value.
            position: Current position.
            action: Action taken.
            info: Additional information.

        Returns:
            Reward value.
        """
        pass

    def calculate_terminal(
        self,
        portfolio_values: list[float],
        returns: list[float],
    ) -> float:
        """
        Calculate terminal reward at episode end.

        Args:
            portfolio_values: History of portfolio values.
            returns: History of returns.

        Returns:
            Terminal reward bonus/penalty.
        """
        return 0.0

    def reset(self) -> None:
        """Reset any internal state."""
        pass


class SimpleReward(RewardFunction):
    """
    Simple PnL-based reward.

    R_t = (V_t - V_{t-1}) / V_{t-1}

    This is the log-return of the portfolio.
    """

    def __init__(self, scale: float = 1.0) -> None:
        """
        Initialize simple reward.

        Args:
            scale: Scaling factor for the reward.
        """
        self.scale = scale

    def calculate(
        self,
        portfolio_value: float,
        previous_value: float,
        position: float,
        action: int | float | NDArray,
        info: dict[str, Any],
    ) -> float:
        if previous_value <= 0:
            return 0.0

        # Log return
        reward = np.log(portfolio_value / previous_value)
        return float(reward * self.scale)


class RiskAdjustedReward(RewardFunction):
    """
    Risk-adjusted reward that penalizes volatility.

    R_t = r_t - λ * σ_t

    Where:
    - r_t is the log-return
    - λ is the risk aversion coefficient
    - σ_t is the rolling volatility
    """

    def __init__(
        self,
        risk_aversion: float = 0.5,
        volatility_window: int = 20,
        scale: float = 1.0,
    ) -> None:
        """
        Initialize risk-adjusted reward.

        Args:
            risk_aversion: Lambda coefficient for volatility penalty.
            volatility_window: Window for volatility calculation.
            scale: Scaling factor.
        """
        self.risk_aversion = risk_aversion
        self.volatility_window = volatility_window
        self.scale = scale

        self._returns_history: deque[float] = deque(maxlen=volatility_window)

    def calculate(
        self,
        portfolio_value: float,
        previous_value: float,
        position: float,
        action: int | float | NDArray,
        info: dict[str, Any],
    ) -> float:
        if previous_value <= 0:
            return 0.0

        # Calculate return
        log_return = np.log(portfolio_value / previous_value)
        self._returns_history.append(log_return)

        # Calculate volatility
        if len(self._returns_history) < 2:
            volatility = 0.0
        else:
            volatility = float(np.std(list(self._returns_history)))

        # Risk-adjusted reward
        reward = log_return - self.risk_aversion * volatility

        return float(reward * self.scale)

    def reset(self) -> None:
        self._returns_history.clear()


class SharpeReward(RewardFunction):
    """
    Sharpe ratio-based reward.

    Uses differential Sharpe ratio for online calculation.

    dS_t = (r_t - μ_{t-1}) / σ_{t-1} - 0.5 * S_{t-1} * (r_t - μ_{t-1})² / σ²_{t-1}

    This approximates the change in Sharpe ratio from the new observation.
    """

    def __init__(
        self,
        window: int = 20,
        risk_free_rate: float = 0.0,
        scale: float = 1.0,
    ) -> None:
        """
        Initialize Sharpe reward.

        Args:
            window: Rolling window for statistics.
            risk_free_rate: Risk-free rate (annualized).
            scale: Scaling factor.
        """
        self.window = window
        self.risk_free_rate = risk_free_rate
        self.scale = scale

        self._returns: deque[float] = deque(maxlen=window)
        self._mean: float = 0.0
        self._var: float = 0.0

    def calculate(
        self,
        portfolio_value: float,
        previous_value: float,
        position: float,
        action: int | float | NDArray,
        info: dict[str, Any],
    ) -> float:
        if previous_value <= 0:
            return 0.0

        # Calculate return
        ret = np.log(portfolio_value / previous_value)
        self._returns.append(ret)

        if len(self._returns) < 2:
            return 0.0

        # Update running statistics
        returns_array = np.array(self._returns)
        new_mean = returns_array.mean()
        new_var = returns_array.var()

        if new_var < 1e-10:
            reward = ret  # Fall back to simple return
        else:
            # Differential Sharpe ratio
            # Simplified: use current Sharpe-like measure
            sharpe = (ret - self.risk_free_rate / 252) / np.sqrt(new_var)
            reward = sharpe

        self._mean = new_mean
        self._var = new_var

        return float(reward * self.scale)

    def calculate_terminal(
        self,
        portfolio_values: list[float],
        returns: list[float],
    ) -> float:
        """Calculate Sharpe ratio at episode end."""
        if len(returns) < 2:
            return 0.0

        returns_array = np.array(returns)
        mean_return = returns_array.mean()
        std_return = returns_array.std()

        if std_return < 1e-10:
            return 0.0

        # Annualized Sharpe (assuming hourly data)
        sharpe = (mean_return - self.risk_free_rate / (24 * 365)) / std_return
        sharpe_annualized = sharpe * np.sqrt(24 * 365)

        return float(sharpe_annualized)

    def reset(self) -> None:
        self._returns.clear()
        self._mean = 0.0
        self._var = 0.0


class SortinoReward(RewardFunction):
    """
    Sortino ratio-based reward.

    Like Sharpe but only penalizes downside volatility.

    Sortino = (r - r_f) / σ_downside
    """

    def __init__(
        self,
        window: int = 20,
        risk_free_rate: float = 0.0,
        scale: float = 1.0,
        terminal_scale: float = 1.0,
    ) -> None:
        """
        Initialize Sortino reward.

        Args:
            window: Rolling window for statistics.
            risk_free_rate: Risk-free rate.
            scale: Scaling factor for step reward.
            terminal_scale: Scaling factor for terminal reward.
        """
        self.window = window
        self.risk_free_rate = risk_free_rate
        self.scale = scale
        self.terminal_scale = terminal_scale

        self._returns: deque[float] = deque(maxlen=window)

    def calculate(
        self,
        portfolio_value: float,
        previous_value: float,
        position: float,
        action: int | float | NDArray,
        info: dict[str, Any],
    ) -> float:
        if previous_value <= 0:
            return 0.0

        # Calculate return
        ret = np.log(portfolio_value / previous_value)
        self._returns.append(ret)

        if len(self._returns) < 2:
            return float(ret * self.scale)

        # Calculate downside deviation
        returns_array = np.array(self._returns)
        downside_returns = returns_array[returns_array < 0]

        if len(downside_returns) < 1:
            downside_std = 1e-10
        else:
            downside_std = np.sqrt((downside_returns**2).mean())

        if downside_std < 1e-10:
            reward = ret  # No downside, just use return
        else:
            # Differential Sortino-like measure
            reward = ret / downside_std

        return float(reward * self.scale)

    def calculate_terminal(
        self,
        portfolio_values: list[float],
        returns: list[float],
    ) -> float:
        """Calculate Sortino ratio at episode end."""
        if len(returns) < 2:
            return 0.0

        returns_array = np.array(returns)
        mean_return = returns_array.mean()

        # Downside deviation
        downside_returns = returns_array[returns_array < 0]
        if len(downside_returns) < 1:
            return float(mean_return * 100 * self.terminal_scale)

        downside_std = np.sqrt((downside_returns**2).mean())

        if downside_std < 1e-10:
            return float(mean_return * 100 * self.terminal_scale)

        # Sortino ratio
        sortino = (mean_return - self.risk_free_rate / (24 * 365)) / downside_std
        sortino_annualized = sortino * np.sqrt(24 * 365)

        return float(sortino_annualized * self.terminal_scale)

    def reset(self) -> None:
        self._returns.clear()


class DifferentialSharpeReward(RewardFunction):
    """
    Differential Sharpe Ratio reward.

    Based on: "Learning to Trade via Direct Reinforcement" (Moody & Saffell, 2001)

    This is the mathematically correct way to optimize for Sharpe ratio,
    as it provides the gradient of the Sharpe ratio with respect to returns.

    dS_t/dR_t ≈ (B_{t-1} - 0.5 * A_{t-1} * S_{t-1}) / (B_{t-1} - A_{t-1}^2)^(3/2)

    Where:
    - A_t = exponential moving average of returns
    - B_t = exponential moving average of squared returns
    - S_t = A_t / sqrt(B_t - A_t^2)
    """

    def __init__(
        self,
        eta: float = 0.01,
        scale: float = 1.0,
    ) -> None:
        """
        Initialize Differential Sharpe reward.

        Args:
            eta: Adaptation rate for exponential moving averages.
            scale: Scaling factor.
        """
        self.eta = eta
        self.scale = scale

        self._A: float = 0.0  # EMA of returns
        self._B: float = 0.0  # EMA of squared returns
        self._initialized: bool = False

    def calculate(
        self,
        portfolio_value: float,
        previous_value: float,
        position: float,
        action: int | float | NDArray,
        info: dict[str, Any],
    ) -> float:
        if previous_value <= 0:
            return 0.0

        # Calculate return
        R_t = np.log(portfolio_value / previous_value)

        if not self._initialized:
            self._A = R_t
            self._B = R_t ** 2
            self._initialized = True
            return 0.0

        # Calculate differential Sharpe ratio
        delta_A = R_t - self._A
        delta_B = R_t ** 2 - self._B

        denom = self._B - self._A ** 2
        if denom < 1e-10:
            dS = R_t  # Fall back to simple return
        else:
            denom_sqrt = np.sqrt(denom)
            dS = (self._B * delta_A - 0.5 * self._A * delta_B) / (denom * denom_sqrt + 1e-10)

        # Update EMAs
        self._A = self._A + self.eta * delta_A
        self._B = self._B + self.eta * delta_B

        return float(dS * self.scale)

    def reset(self) -> None:
        self._A = 0.0
        self._B = 0.0
        self._initialized = False


class DrawdownPenalizedReward(RewardFunction):
    """
    Reward with drawdown penalty.

    Based on: "Risk-Sensitive Reinforcement Learning" literature

    Penalizes being in drawdown to encourage capital preservation.

    R_t = r_t - λ_dd * dd_t - λ_mdd * Δmdd_t

    Where:
    - r_t = log return
    - dd_t = current drawdown (normalized)
    - Δmdd_t = increase in max drawdown
    """

    def __init__(
        self,
        drawdown_penalty: float = 0.5,
        max_drawdown_penalty: float = 1.0,
        scale: float = 1.0,
    ) -> None:
        """
        Initialize drawdown-penalized reward.

        Args:
            drawdown_penalty: Penalty for being in drawdown.
            max_drawdown_penalty: Penalty for increasing max drawdown.
            scale: Scaling factor.
        """
        self.drawdown_penalty = drawdown_penalty
        self.max_drawdown_penalty = max_drawdown_penalty
        self.scale = scale

        self._peak: float = 0.0
        self._max_drawdown: float = 0.0
        self._initialized: bool = False

    def calculate(
        self,
        portfolio_value: float,
        previous_value: float,
        position: float,
        action: int | float | NDArray,
        info: dict[str, Any],
    ) -> float:
        if previous_value <= 0:
            return 0.0

        if not self._initialized:
            self._peak = portfolio_value
            self._initialized = True
            return 0.0

        # Calculate return
        log_return = np.log(portfolio_value / previous_value)

        # Update peak
        self._peak = max(self._peak, portfolio_value)

        # Current drawdown
        current_dd = (self._peak - portfolio_value) / self._peak

        # Max drawdown increase
        prev_max_dd = self._max_drawdown
        self._max_drawdown = max(self._max_drawdown, current_dd)
        dd_increase = self._max_drawdown - prev_max_dd

        # Combined reward
        reward = log_return
        reward -= self.drawdown_penalty * current_dd
        reward -= self.max_drawdown_penalty * dd_increase

        return float(reward * self.scale)

    def reset(self) -> None:
        self._peak = 0.0
        self._max_drawdown = 0.0
        self._initialized = False


class TradingCostAwareReward(RewardFunction):
    """
    Reward that explicitly models trading costs.

    Based on: "Optimal Execution" literature (Almgren & Chriss)

    Penalizes excessive trading to encourage efficient execution.
    """

    def __init__(
        self,
        trading_penalty: float = 0.001,
        holding_bonus: float = 0.0001,
        scale: float = 1.0,
    ) -> None:
        """
        Initialize trading cost-aware reward.

        Args:
            trading_penalty: Penalty per trade (as fraction).
            holding_bonus: Small bonus for holding positions (reduces churning).
            scale: Scaling factor.
        """
        self.trading_penalty = trading_penalty
        self.holding_bonus = holding_bonus
        self.scale = scale

        self._last_position: float = 0.0
        self._last_action: int | float = 0

    def calculate(
        self,
        portfolio_value: float,
        previous_value: float,
        position: float,
        action: int | float | NDArray,
        info: dict[str, Any],
    ) -> float:
        if previous_value <= 0:
            return 0.0

        # Base return
        log_return = np.log(portfolio_value / previous_value)

        # Detect trade (position change)
        position_change = abs(position - self._last_position)

        # Trading penalty
        trade_cost = self.trading_penalty * position_change

        # Holding bonus (encourage conviction)
        holding_bonus = self.holding_bonus if position_change == 0 and position != 0 else 0

        # Update state
        self._last_position = position
        if isinstance(action, np.ndarray):
            self._last_action = float(action[0]) if len(action) > 0 else 0
        else:
            self._last_action = action

        reward = log_return - trade_cost + holding_bonus
        return float(reward * self.scale)

    def reset(self) -> None:
        self._last_position = 0.0
        self._last_action = 0


class CompositeReward(RewardFunction):
    """
    Composite reward combining multiple reward functions.
    """

    def __init__(
        self,
        rewards: list[tuple[RewardFunction, float]],
    ) -> None:
        """
        Initialize composite reward.

        Args:
            rewards: List of (reward_function, weight) tuples.
        """
        self.rewards = rewards

    def calculate(
        self,
        portfolio_value: float,
        previous_value: float,
        position: float,
        action: int | float | NDArray,
        info: dict[str, Any],
    ) -> float:
        total = 0.0
        for reward_fn, weight in self.rewards:
            total += weight * reward_fn.calculate(
                portfolio_value, previous_value, position, action, info
            )
        return total

    def calculate_terminal(
        self,
        portfolio_values: list[float],
        returns: list[float],
    ) -> float:
        total = 0.0
        for reward_fn, weight in self.rewards:
            total += weight * reward_fn.calculate_terminal(portfolio_values, returns)
        return total

    def reset(self) -> None:
        for reward_fn, _ in self.rewards:
            reward_fn.reset()


class ProfessionalReward(RewardFunction):
    """
    Professional-grade reward combining best practices.

    Combines:
    - Differential Sharpe for risk-adjusted optimization
    - Drawdown penalty for capital preservation
    - Trading cost awareness for efficient execution

    This is the recommended reward for production use.
    """

    def __init__(
        self,
        sharpe_weight: float = 1.0,
        drawdown_penalty: float = 0.3,
        trading_penalty: float = 0.001,
        eta: float = 0.01,
    ) -> None:
        """
        Initialize professional reward.

        Args:
            sharpe_weight: Weight for Sharpe optimization.
            drawdown_penalty: Penalty for drawdowns.
            trading_penalty: Penalty for trading.
            eta: Adaptation rate for Sharpe calculation.
        """
        self.sharpe_weight = sharpe_weight
        self.drawdown_penalty = drawdown_penalty
        self.trading_penalty = trading_penalty

        self._diff_sharpe = DifferentialSharpeReward(eta=eta)
        self._drawdown = DrawdownPenalizedReward(
            drawdown_penalty=drawdown_penalty,
            max_drawdown_penalty=drawdown_penalty * 2,
        )
        self._trading = TradingCostAwareReward(
            trading_penalty=trading_penalty,
        )

    def calculate(
        self,
        portfolio_value: float,
        previous_value: float,
        position: float,
        action: int | float | NDArray,
        info: dict[str, Any],
    ) -> float:
        # Differential Sharpe component
        sharpe_reward = self._diff_sharpe.calculate(
            portfolio_value, previous_value, position, action, info
        )

        # Drawdown component
        dd_reward = self._drawdown.calculate(
            portfolio_value, previous_value, position, action, info
        )

        # Trading cost component
        trade_reward = self._trading.calculate(
            portfolio_value, previous_value, position, action, info
        )

        # Combine (Sharpe is primary, others are adjustments)
        total = self.sharpe_weight * sharpe_reward + dd_reward + trade_reward

        return float(total)

    def reset(self) -> None:
        self._diff_sharpe.reset()
        self._drawdown.reset()
        self._trading.reset()


def create_reward_function(config: RewardConfig) -> RewardFunction:
    """
    Factory function to create reward function from config.

    Args:
        config: RewardConfig instance.

    Returns:
        Configured RewardFunction.
    """
    reward_type = config.type.value

    if reward_type == "simple":
        return SimpleReward(scale=1.0)

    elif reward_type == "risk_adjusted":
        return RiskAdjustedReward(
            risk_aversion=config.risk_aversion,
            volatility_window=config.volatility_window,
            scale=1.0,
        )

    elif reward_type == "sharpe":
        return SharpeReward(
            window=config.volatility_window,
            scale=1.0,
        )

    elif reward_type == "sortino":
        return SortinoReward(
            window=config.volatility_window,
            scale=1.0,
            terminal_scale=config.terminal_scale,
        )

    elif reward_type == "differential_sharpe":
        return DifferentialSharpeReward(
            eta=0.01,
            scale=1.0,
        )

    elif reward_type == "professional":
        return ProfessionalReward(
            sharpe_weight=1.0,
            drawdown_penalty=config.risk_aversion,
            trading_penalty=0.001,
        )

    else:
        raise ValueError(f"Unknown reward type: {reward_type}")
