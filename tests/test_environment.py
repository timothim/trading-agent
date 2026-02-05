"""
Tests for trading environment.
"""

import numpy as np
import pandas as pd
import pytest
import gymnasium as gym

from trading_agent.simulation.trading_env import TradingEnv
from trading_agent.simulation.action_schemes import (
    DiscreteActionScheme,
    ContinuousActionScheme,
    DiscreteAction,
)
from trading_agent.simulation.friction import FrictionModel


class TestDiscreteActionScheme:
    """Tests for DiscreteActionScheme."""

    def test_action_space(self) -> None:
        """Test action space definition."""
        scheme = DiscreteActionScheme()
        assert isinstance(scheme.action_space, gym.spaces.Discrete)
        assert scheme.action_space.n == 3

    def test_hold_action(self) -> None:
        """Test HOLD action interpretation."""
        scheme = DiscreteActionScheme()
        change, valid = scheme.interpret_action(
            DiscreteAction.HOLD,
            current_position=1.0,
            current_price=100.0,
            available_cash=1000.0,
        )
        assert change == 0.0
        assert valid is True

    def test_buy_action(self) -> None:
        """Test BUY action interpretation."""
        scheme = DiscreteActionScheme()
        change, valid = scheme.interpret_action(
            DiscreteAction.BUY,
            current_position=0.0,
            current_price=100.0,
            available_cash=1000.0,
        )
        assert change == 10.0  # 1000 / 100
        assert valid is True

    def test_sell_action(self) -> None:
        """Test SELL action interpretation."""
        scheme = DiscreteActionScheme()
        change, valid = scheme.interpret_action(
            DiscreteAction.SELL,
            current_position=5.0,
            current_price=100.0,
            available_cash=0.0,
        )
        assert change == -5.0
        assert valid is True


class TestContinuousActionScheme:
    """Tests for ContinuousActionScheme."""

    def test_action_space(self) -> None:
        """Test action space definition."""
        scheme = ContinuousActionScheme(long_only=True)
        assert isinstance(scheme.action_space, gym.spaces.Box)
        assert scheme.action_space.low[0] == 0.0
        assert scheme.action_space.high[0] == 1.0

    def test_action_space_long_short(self) -> None:
        """Test action space for long/short."""
        scheme = ContinuousActionScheme(long_only=False)
        assert scheme.action_space.low[0] == -1.0
        assert scheme.action_space.high[0] == 1.0


class TestFrictionModel:
    """Tests for FrictionModel."""

    def test_transaction_cost(self) -> None:
        """Test transaction cost calculation."""
        friction = FrictionModel(transaction_cost=0.001)
        fee = friction.calculate_transaction_fee(price=100.0, quantity=10.0)
        assert np.isclose(fee, 1.0)  # 100 * 10 * 0.001

    def test_slippage(self) -> None:
        """Test slippage calculation."""
        friction = FrictionModel(slippage=0.001)

        # Buy slippage (higher price)
        buy_price, buy_cost = friction.calculate_execution_price(
            price=100.0, quantity=10.0, is_buy=True
        )
        assert buy_price > 100.0

        # Sell slippage (lower price)
        sell_price, sell_cost = friction.calculate_execution_price(
            price=100.0, quantity=10.0, is_buy=False
        )
        assert sell_price < 100.0


class TestTradingEnv:
    """Tests for TradingEnv."""

    def test_initialization(self, preprocessed_data: pd.DataFrame, small_config) -> None:
        """Test environment initialization."""
        env = TradingEnv.from_config(preprocessed_data, small_config)

        assert env.observation_space is not None
        assert env.action_space is not None

    def test_reset(self, preprocessed_data: pd.DataFrame, small_config) -> None:
        """Test environment reset."""
        env = TradingEnv.from_config(preprocessed_data, small_config)
        obs, info = env.reset()

        assert obs.shape == env.observation_space.shape
        assert isinstance(info, dict)
        assert info["portfolio_value"] == small_config.environment.initial_balance

    def test_step(self, preprocessed_data: pd.DataFrame, small_config) -> None:
        """Test environment step."""
        env = TradingEnv.from_config(preprocessed_data, small_config)
        env.reset()

        # Take HOLD action
        obs, reward, terminated, truncated, info = env.step(0)

        assert obs.shape == env.observation_space.shape
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)

    def test_episode_completion(self, preprocessed_data: pd.DataFrame, small_config) -> None:
        """Test that episode completes."""
        small_config.environment.episode_length = 50
        env = TradingEnv.from_config(preprocessed_data, small_config)
        env.reset()

        done = False
        steps = 0
        while not done and steps < 100:
            _, _, terminated, truncated, _ = env.step(0)
            done = terminated or truncated
            steps += 1

        assert done
        assert steps <= 51  # episode_length + 1

    def test_gymnasium_check(self, preprocessed_data: pd.DataFrame, small_config) -> None:
        """Test Gymnasium API compliance."""
        from gymnasium.utils.env_checker import check_env

        env = TradingEnv.from_config(preprocessed_data, small_config)
        # This will raise if environment doesn't comply
        check_env(env, skip_render_check=True)

    def test_metrics(self, preprocessed_data: pd.DataFrame, small_config) -> None:
        """Test metrics calculation."""
        small_config.environment.episode_length = 100
        env = TradingEnv.from_config(preprocessed_data, small_config)
        env.reset()

        # Run episode
        done = False
        while not done:
            _, _, terminated, truncated, _ = env.step(0)
            done = terminated or truncated

        metrics = env.get_metrics()

        assert "total_return" in metrics
        assert "sharpe_ratio" in metrics
        assert "max_drawdown" in metrics
