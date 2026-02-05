"""
Action space definitions for the trading environment.

Supports both discrete and continuous action spaces.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import IntEnum
from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray


class DiscreteAction(IntEnum):
    """Discrete action enumeration."""

    HOLD = 0
    BUY = 1
    SELL = 2


class ActionScheme(ABC):
    """Abstract base class for action schemes."""

    @property
    @abstractmethod
    def action_space(self) -> gym.Space:
        """Get the Gymnasium action space."""
        pass

    @abstractmethod
    def interpret_action(
        self,
        action: int | float | NDArray,
        current_position: float,
        current_price: float,
        available_cash: float,
    ) -> tuple[float, bool]:
        """
        Interpret action into target position change.

        Args:
            action: Raw action from the agent.
            current_position: Current position size.
            current_price: Current asset price.
            available_cash: Available cash for trading.

        Returns:
            Tuple of (position_change, is_valid).
            position_change > 0 means buy, < 0 means sell.
        """
        pass

    @abstractmethod
    def get_action_meaning(self, action: int | float | NDArray) -> str:
        """Get human-readable action description."""
        pass


class DiscreteActionScheme(ActionScheme):
    """
    Discrete action space: HOLD, BUY_ALL, SELL_ALL.

    Actions:
    - 0 (HOLD): Maintain current position
    - 1 (BUY): Buy maximum possible
    - 2 (SELL): Sell entire position
    """

    def __init__(self, max_position: float = 1.0) -> None:
        """
        Initialize discrete action scheme.

        Args:
            max_position: Maximum position as fraction of portfolio.
        """
        self.max_position = max_position
        self._action_space = gym.spaces.Discrete(3)

    @property
    def action_space(self) -> gym.spaces.Discrete:
        return self._action_space

    def interpret_action(
        self,
        action: int | NDArray,
        current_position: float,
        current_price: float,
        available_cash: float,
    ) -> tuple[float, bool]:
        """
        Interpret discrete action.

        Args:
            action: Discrete action (0, 1, or 2).
            current_position: Current position in units.
            current_price: Current price.
            available_cash: Cash available.

        Returns:
            Tuple of (position_change_in_units, is_valid).
        """
        if isinstance(action, np.ndarray):
            action = int(action.item())

        if action == DiscreteAction.HOLD:
            return 0.0, True

        elif action == DiscreteAction.BUY:
            if available_cash <= 0:
                return 0.0, False

            # Buy as much as possible
            max_buy = available_cash / current_price
            return max_buy, True

        elif action == DiscreteAction.SELL:
            if current_position <= 0:
                return 0.0, False

            # Sell entire position
            return -current_position, True

        return 0.0, False

    def get_action_meaning(self, action: int | NDArray) -> str:
        if isinstance(action, np.ndarray):
            action = int(action.item())

        meanings = {
            DiscreteAction.HOLD: "HOLD",
            DiscreteAction.BUY: "BUY_ALL",
            DiscreteAction.SELL: "SELL_ALL",
        }
        return meanings.get(DiscreteAction(action), "UNKNOWN")


class ContinuousActionScheme(ActionScheme):
    """
    Continuous action space: [-1, 1] for position sizing.

    - -1: Full short position (or sell all for long-only)
    - 0: Flat (no position)
    - +1: Full long position

    The action represents the target position as a fraction of max position.
    """

    def __init__(
        self,
        max_position: float = 1.0,
        long_only: bool = True,
        threshold: float = 0.1,
    ) -> None:
        """
        Initialize continuous action scheme.

        Args:
            max_position: Maximum position as fraction of portfolio.
            long_only: If True, restrict to long positions only.
            threshold: Minimum action magnitude to trigger trade.
        """
        self.max_position = max_position
        self.long_only = long_only
        self.threshold = threshold

        if long_only:
            # [0, 1] for long-only
            self._action_space = gym.spaces.Box(
                low=0.0, high=1.0, shape=(1,), dtype=np.float32
            )
        else:
            # [-1, 1] for long/short
            self._action_space = gym.spaces.Box(
                low=-1.0, high=1.0, shape=(1,), dtype=np.float32
            )

    @property
    def action_space(self) -> gym.spaces.Box:
        return self._action_space

    def interpret_action(
        self,
        action: float | NDArray,
        current_position: float,
        current_price: float,
        available_cash: float,
    ) -> tuple[float, bool]:
        """
        Interpret continuous action as target position.

        Args:
            action: Continuous action in [-1, 1] or [0, 1].
            current_position: Current position in units.
            current_price: Current price.
            available_cash: Cash available.

        Returns:
            Tuple of (position_change_in_units, is_valid).
        """
        if isinstance(action, np.ndarray):
            action = float(action.item())

        # Clip action to valid range
        if self.long_only:
            action = np.clip(action, 0.0, 1.0)
        else:
            action = np.clip(action, -1.0, 1.0)

        # Calculate target position value
        total_portfolio = available_cash + current_position * current_price
        target_position_value = action * self.max_position * total_portfolio

        # Convert to units
        target_position_units = target_position_value / current_price

        # Calculate position change
        position_change = target_position_units - current_position

        # Apply threshold to avoid tiny trades
        if abs(position_change * current_price) < self.threshold * total_portfolio:
            return 0.0, True

        # Check if we have enough cash for buying
        if position_change > 0:
            buy_cost = position_change * current_price
            if buy_cost > available_cash:
                position_change = available_cash / current_price

        return position_change, True

    def get_action_meaning(self, action: float | NDArray) -> str:
        if isinstance(action, np.ndarray):
            action = float(action.item())

        if self.long_only:
            if action < 0.1:
                return "FLAT"
            elif action < 0.5:
                return f"LONG {action*100:.0f}%"
            else:
                return f"FULL LONG {action*100:.0f}%"
        else:
            if abs(action) < 0.1:
                return "FLAT"
            elif action > 0:
                return f"LONG {action*100:.0f}%"
            else:
                return f"SHORT {abs(action)*100:.0f}%"


class MultiAssetActionScheme(ActionScheme):
    """
    Multi-asset action scheme for portfolio allocation.

    Action is a vector of target weights for each asset.
    """

    def __init__(
        self,
        n_assets: int,
        max_position_per_asset: float = 1.0,
        allow_short: bool = False,
    ) -> None:
        """
        Initialize multi-asset action scheme.

        Args:
            n_assets: Number of tradable assets.
            max_position_per_asset: Maximum position per asset.
            allow_short: Whether to allow short positions.
        """
        self.n_assets = n_assets
        self.max_position_per_asset = max_position_per_asset
        self.allow_short = allow_short

        if allow_short:
            self._action_space = gym.spaces.Box(
                low=-1.0, high=1.0, shape=(n_assets,), dtype=np.float32
            )
        else:
            self._action_space = gym.spaces.Box(
                low=0.0, high=1.0, shape=(n_assets,), dtype=np.float32
            )

    @property
    def action_space(self) -> gym.spaces.Box:
        return self._action_space

    def interpret_action(
        self,
        action: NDArray,
        current_position: float,
        current_price: float,
        available_cash: float,
    ) -> tuple[float, bool]:
        """Not implemented for multi-asset (needs different signature)."""
        raise NotImplementedError("Use interpret_multi_action for multi-asset")

    def interpret_multi_action(
        self,
        action: NDArray,
        current_positions: NDArray,
        current_prices: NDArray,
        available_cash: float,
    ) -> tuple[NDArray, bool]:
        """
        Interpret multi-asset action.

        Args:
            action: Target weights for each asset.
            current_positions: Current positions for each asset.
            current_prices: Current prices for each asset.
            available_cash: Available cash.

        Returns:
            Tuple of (position_changes, is_valid).
        """
        # Normalize action to sum to max_position
        if self.allow_short:
            action = np.clip(action, -1.0, 1.0)
        else:
            action = np.clip(action, 0.0, 1.0)
            action = action / (action.sum() + 1e-8)  # Normalize

        # Calculate total portfolio value
        position_values = current_positions * current_prices
        total_value = available_cash + position_values.sum()

        # Target positions
        target_values = action * self.max_position_per_asset * total_value
        target_positions = target_values / current_prices

        # Position changes
        position_changes = target_positions - current_positions

        return position_changes, True

    def get_action_meaning(self, action: NDArray) -> str:
        weights = [f"{w*100:.0f}%" for w in action]
        return f"Weights: [{', '.join(weights)}]"


def create_action_scheme(
    action_type: str,
    max_position: float = 1.0,
    **kwargs: Any,
) -> ActionScheme:
    """
    Factory function to create action scheme.

    Args:
        action_type: "discrete" or "continuous".
        max_position: Maximum position size.
        **kwargs: Additional arguments for specific schemes.

    Returns:
        Configured ActionScheme.
    """
    if action_type == "discrete":
        return DiscreteActionScheme(max_position=max_position)
    elif action_type == "continuous":
        return ContinuousActionScheme(
            max_position=max_position,
            long_only=kwargs.get("long_only", True),
            threshold=kwargs.get("threshold", 0.1),
        )
    else:
        raise ValueError(f"Unknown action type: {action_type}")
