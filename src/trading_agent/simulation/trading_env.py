"""
Custom Gymnasium trading environment.

Implements a realistic trading simulation with:
- Configurable observation and action spaces
- Market friction modeling
- Risk-adjusted rewards
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, SupportsFloat

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from numpy.typing import NDArray

from trading_agent.simulation.action_schemes import (
    ActionScheme,
    DiscreteActionScheme,
    create_action_scheme,
)
from trading_agent.simulation.friction import FrictionModel
from trading_agent.simulation.reward_functions import (
    RewardFunction,
    RiskAdjustedReward,
    create_reward_function,
)
from trading_agent.utils.logging import get_logger

if TYPE_CHECKING:
    from trading_agent.utils.config import Config, EnvironmentConfig, RewardConfig

logger = get_logger(__name__)


class TradingEnv(gym.Env):
    """
    Custom Gymnasium environment for trading simulation.

    State Space:
        Continuous tensor of shape (window_size, num_features) containing
        normalized OHLCV data and technical indicators.

    Action Space:
        Either Discrete(3) for {HOLD, BUY, SELL} or
        Box(-1, 1) for continuous position sizing.

    Reward:
        Risk-adjusted returns with optional terminal bonus based on
        Sharpe or Sortino ratio.
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        data: pd.DataFrame,
        window_size: int = 30,
        features: list[str] | None = None,
        action_scheme: ActionScheme | None = None,
        reward_function: RewardFunction | None = None,
        friction_model: FrictionModel | None = None,
        initial_balance: float = 10000.0,
        max_position: float = 1.0,
        episode_length: int | None = None,
        random_start: bool = True,
        render_mode: str | None = None,
    ) -> None:
        """
        Initialize the trading environment.

        Args:
            data: DataFrame with preprocessed features.
            window_size: Number of past observations in state.
            features: Feature columns to include in observation.
            action_scheme: Action space scheme.
            reward_function: Reward calculation function.
            friction_model: Market friction model.
            initial_balance: Starting cash balance.
            max_position: Maximum position as fraction of portfolio.
            episode_length: Steps per episode (None = full data).
            random_start: Whether to start at random position.
            render_mode: Rendering mode.
        """
        super().__init__()

        self.data = data.reset_index(drop=True)
        self.window_size = window_size
        self.initial_balance = initial_balance
        self.max_position = max_position
        self.episode_length = episode_length
        self.random_start = random_start
        self.render_mode = render_mode

        # Determine features
        if features is None:
            # Use all numeric columns except timestamp and internal columns
            numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
            # Exclude timestamp and _price (raw price for trading, not a feature)
            self.features = [c for c in numeric_cols if c not in ("timestamp", "_price")]
        else:
            self.features = [f for f in features if f in data.columns]

        self.n_features = len(self.features)

        # Components
        self.action_scheme = action_scheme or DiscreteActionScheme(max_position)
        self.reward_function = reward_function or RiskAdjustedReward()
        self.friction = friction_model or FrictionModel()

        # Spaces
        self.action_space = self.action_scheme.action_space
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(window_size, self.n_features),
            dtype=np.float32,
        )

        # State variables (initialized in reset)
        self._current_step: int = 0
        self._start_step: int = 0
        self._end_step: int = 0
        self._cash: float = initial_balance
        self._position: float = 0.0  # Units held
        self._portfolio_value: float = initial_balance
        self._previous_value: float = initial_balance

        # History for metrics
        self._portfolio_history: list[float] = []
        self._returns_history: list[float] = []
        self._action_history: list[int | float] = []
        self._position_history: list[float] = []

        # Pending order for execution delay
        self._pending_order: tuple[float, bool] | None = None

        logger.debug(
            f"Initialized TradingEnv: features={self.n_features}, "
            f"window={window_size}, data_len={len(data)}"
        )

    @classmethod
    def from_config(
        cls,
        data: pd.DataFrame,
        config: Config,
    ) -> "TradingEnv":
        """
        Create environment from configuration.

        Args:
            data: Preprocessed data DataFrame.
            config: Full Config instance.

        Returns:
            Configured TradingEnv.
        """
        env_config = config.environment
        reward_config = config.reward

        action_scheme = create_action_scheme(
            env_config.action_space_type.value,
            max_position=env_config.max_position_size,
        )

        reward_function = create_reward_function(reward_config)

        friction_model = FrictionModel.from_config(env_config.friction)

        return cls(
            data=data,
            window_size=env_config.window_size,
            features=env_config.features,
            action_scheme=action_scheme,
            reward_function=reward_function,
            friction_model=friction_model,
            initial_balance=env_config.initial_balance,
            max_position=env_config.max_position_size,
            episode_length=env_config.episode_length,
            random_start=env_config.random_start,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.floating], dict[str, Any]]:
        """
        Reset the environment to initial state.

        Args:
            seed: Random seed.
            options: Additional options.

        Returns:
            Tuple of (observation, info).
        """
        super().reset(seed=seed)

        # Determine episode boundaries
        max_start = len(self.data) - self.window_size - 1
        if self.episode_length is not None:
            max_start = len(self.data) - self.window_size - self.episode_length

        if self.random_start and max_start > self.window_size:
            self._start_step = self.np_random.integers(self.window_size, max_start)
        else:
            self._start_step = self.window_size

        if self.episode_length is not None:
            self._end_step = min(
                self._start_step + self.episode_length, len(self.data) - 1
            )
        else:
            self._end_step = len(self.data) - 1

        self._current_step = self._start_step

        # Reset portfolio
        self._cash = self.initial_balance
        self._position = 0.0
        self._portfolio_value = self.initial_balance
        self._previous_value = self.initial_balance

        # Reset history
        self._portfolio_history = [self.initial_balance]
        self._returns_history = []
        self._action_history = []
        self._position_history = [0.0]

        # Reset pending order
        self._pending_order = None

        # Reset reward function
        self.reward_function.reset()

        observation = self._get_observation()
        info = self._get_info()

        return observation, info

    def step(
        self,
        action: int | float | NDArray,
    ) -> tuple[NDArray[np.floating], SupportsFloat, bool, bool, dict[str, Any]]:
        """
        Execute one step in the environment.

        Args:
            action: Action to take.

        Returns:
            Tuple of (observation, reward, terminated, truncated, info).
        """
        # Execute pending order from previous step (execution delay)
        if self._pending_order is not None and self.friction.execution_delay > 0:
            quantity, is_buy = self._pending_order
            self._execute_trade(quantity, is_buy)
            self._pending_order = None

        # Get current price
        current_price = self._get_current_price()

        # Interpret action
        position_change, is_valid = self.action_scheme.interpret_action(
            action, self._position, current_price, self._cash
        )

        # Handle order
        if is_valid and abs(position_change) > 1e-8:
            is_buy = position_change > 0

            if self.friction.execution_delay > 0:
                # Queue order for next step
                self._pending_order = (position_change, is_buy)
            else:
                # Execute immediately
                self._execute_trade(position_change, is_buy)

        # Record action
        if isinstance(action, np.ndarray):
            self._action_history.append(float(action.item()))
        else:
            self._action_history.append(action)

        # Move to next step
        self._current_step += 1

        # Update portfolio value
        self._previous_value = self._portfolio_value
        new_price = self._get_current_price()
        self._portfolio_value = self._cash + self._position * new_price

        # Record history
        self._portfolio_history.append(self._portfolio_value)
        self._position_history.append(self._position)

        if self._previous_value > 0:
            ret = np.log(self._portfolio_value / self._previous_value)
            self._returns_history.append(float(ret))

        # Calculate reward
        reward = self.reward_function.calculate(
            portfolio_value=self._portfolio_value,
            previous_value=self._previous_value,
            position=self._position,
            action=action,
            info={"price": new_price},
        )

        # Check termination
        terminated = self._current_step >= self._end_step
        truncated = False

        # Add terminal reward if episode ended
        if terminated:
            terminal_reward = self.reward_function.calculate_terminal(
                self._portfolio_history,
                self._returns_history,
            )
            reward += terminal_reward

        observation = self._get_observation()
        info = self._get_info()

        return observation, float(reward), terminated, truncated, info

    def _execute_trade(self, quantity: float, is_buy: bool) -> None:
        """Execute a trade with friction."""
        current_price = self._get_current_price()
        volume = self.data.iloc[self._current_step].get("volume", None)

        # Calculate execution with friction
        result = self.friction.execute_order(
            price=current_price,
            quantity=abs(quantity),
            is_buy=is_buy,
            volume=volume,
        )

        if is_buy:
            cost = result.executed_price * result.executed_quantity + result.total_cost
            if cost <= self._cash:
                self._cash -= cost
                self._position += result.executed_quantity
        else:
            revenue = (
                result.executed_price * result.executed_quantity - result.total_cost
            )
            self._cash += revenue
            self._position -= result.executed_quantity

    def _get_observation(self) -> NDArray[np.floating]:
        """Get current observation."""
        start_idx = self._current_step - self.window_size
        end_idx = self._current_step

        obs = self.data.iloc[start_idx:end_idx][self.features].values

        return obs.astype(np.float32)

    def _get_current_price(self) -> float:
        """Get current close price for trading."""
        # Prefer _price column (original price preserved through preprocessing)
        if "_price" in self.data.columns:
            return float(self.data.iloc[self._current_step]["_price"])
        # Fallback: try to find a price column
        for col in ["price", "close", "Close", "last"]:
            if col in self.data.columns:
                price = float(self.data.iloc[self._current_step][col])
                # Sanity check: price should be positive
                if price > 0:
                    return price
        raise ValueError("No valid price column found in data")

    def _get_info(self) -> dict[str, Any]:
        """Get info dictionary."""
        return {
            "step": self._current_step,
            "cash": self._cash,
            "position": self._position,
            "portfolio_value": self._portfolio_value,
            "price": self._get_current_price(),
            "total_return": (self._portfolio_value / self.initial_balance) - 1,
            "n_trades": sum(
                1 for i in range(1, len(self._position_history))
                if abs(self._position_history[i] - self._position_history[i - 1]) > 1e-8
            ),
        }

    def render(self) -> None:
        """Render the environment."""
        if self.render_mode == "human":
            info = self._get_info()
            print(
                f"Step {info['step']:4d} | "
                f"Price: ${info['price']:,.2f} | "
                f"Position: {info['position']:.4f} | "
                f"Portfolio: ${info['portfolio_value']:,.2f} | "
                f"Return: {info['total_return']*100:+.2f}%"
            )

    def close(self) -> None:
        """Clean up resources."""
        pass

    def get_metrics(self) -> dict[str, float]:
        """Get episode performance metrics."""
        if len(self._returns_history) < 2:
            return {}

        returns = np.array(self._returns_history)

        total_return = (self._portfolio_value / self.initial_balance) - 1
        mean_return = returns.mean()
        std_return = returns.std()

        # Sharpe ratio (annualized, assuming hourly data)
        sharpe = 0.0
        if std_return > 1e-10:
            sharpe = mean_return / std_return * np.sqrt(24 * 365)

        # Sortino ratio
        downside_returns = returns[returns < 0]
        sortino = 0.0
        if len(downside_returns) > 0:
            downside_std = np.sqrt((downside_returns**2).mean())
            if downside_std > 1e-10:
                sortino = mean_return / downside_std * np.sqrt(24 * 365)

        # Maximum drawdown
        portfolio = np.array(self._portfolio_history)
        peak = np.maximum.accumulate(portfolio)
        drawdown = (peak - portfolio) / peak
        max_drawdown = drawdown.max()

        return {
            "total_return": float(total_return),
            "sharpe_ratio": float(sharpe),
            "sortino_ratio": float(sortino),
            "max_drawdown": float(max_drawdown),
            "volatility": float(std_return * np.sqrt(24 * 365)),
            "n_trades": sum(
                1 for i in range(1, len(self._position_history))
                if abs(self._position_history[i] - self._position_history[i - 1]) > 1e-8
            ),
        }


# Register environment with Gymnasium
gym.register(
    id="TradingEnv-v0",
    entry_point="trading_agent.simulation.trading_env:TradingEnv",
)
