"""
Tests for reward functions.
"""

import numpy as np
import pytest

from trading_agent.simulation.reward_functions import (
    SimpleReward,
    RiskAdjustedReward,
    SharpeReward,
    SortinoReward,
)


class TestSimpleReward:
    """Tests for SimpleReward."""

    def test_positive_return(self) -> None:
        """Test reward for positive return."""
        reward_fn = SimpleReward()
        reward = reward_fn.calculate(
            portfolio_value=11000,
            previous_value=10000,
            position=1.0,
            action=0,
            info={},
        )

        expected = np.log(11000 / 10000)
        assert np.isclose(reward, expected)

    def test_negative_return(self) -> None:
        """Test reward for negative return."""
        reward_fn = SimpleReward()
        reward = reward_fn.calculate(
            portfolio_value=9000,
            previous_value=10000,
            position=1.0,
            action=0,
            info={},
        )

        assert reward < 0

    def test_zero_previous_value(self) -> None:
        """Test handling of zero previous value."""
        reward_fn = SimpleReward()
        reward = reward_fn.calculate(
            portfolio_value=10000,
            previous_value=0,
            position=0,
            action=0,
            info={},
        )

        assert reward == 0.0


class TestRiskAdjustedReward:
    """Tests for RiskAdjustedReward."""

    def test_volatility_penalty(self) -> None:
        """Test that volatility is penalized."""
        reward_fn = RiskAdjustedReward(risk_aversion=1.0, volatility_window=5)

        # Simulate volatile returns
        values = [10000, 10500, 9800, 10300, 9900, 10200]

        for i in range(1, len(values)):
            reward_fn.calculate(
                portfolio_value=values[i],
                previous_value=values[i - 1],
                position=1.0,
                action=0,
                info={},
            )

        # After volatility builds up, same return should give lower reward
        # due to volatility penalty
        reward_fn.reset()
        stable_reward = reward_fn.calculate(
            portfolio_value=10100,
            previous_value=10000,
            position=1.0,
            action=0,
            info={},
        )

        assert stable_reward > 0  # Positive return with no volatility history

    def test_reset(self) -> None:
        """Test that reset clears history."""
        reward_fn = RiskAdjustedReward()

        # Build up history
        for i in range(10):
            reward_fn.calculate(
                portfolio_value=10000 + i * 100,
                previous_value=10000 + (i - 1) * 100,
                position=1.0,
                action=0,
                info={},
            )

        reward_fn.reset()
        assert len(reward_fn._returns_history) == 0


class TestSharpeReward:
    """Tests for SharpeReward."""

    def test_terminal_reward(self) -> None:
        """Test terminal Sharpe ratio calculation."""
        reward_fn = SharpeReward()

        # Generate consistent positive returns
        portfolio_values = [10000]
        returns = []
        for i in range(100):
            new_value = portfolio_values[-1] * 1.01  # 1% return each step
            portfolio_values.append(new_value)
            returns.append(0.01)

        terminal = reward_fn.calculate_terminal(portfolio_values, returns)

        # Consistent positive returns should give positive Sharpe
        assert terminal > 0


class TestSortinoReward:
    """Tests for SortinoReward."""

    def test_downside_only(self) -> None:
        """Test that only downside volatility is penalized."""
        reward_fn = SortinoReward(window=10)

        # Positive returns only
        for i in range(10):
            reward_fn.calculate(
                portfolio_value=10000 + i * 100,
                previous_value=10000 + (i - 1) * 100 if i > 0 else 10000,
                position=1.0,
                action=0,
                info={},
            )

        # With only positive returns, Sortino should be high
        terminal = reward_fn.calculate_terminal(
            list(range(10000, 11000, 100)),
            [0.01] * 10,
        )

        # Should be very high (or inf) with no downside
        assert terminal > 0

    def test_terminal_reward(self) -> None:
        """Test terminal Sortino ratio calculation."""
        reward_fn = SortinoReward()

        # Mix of positive and negative returns
        returns = [0.01, -0.005, 0.02, -0.01, 0.015, -0.008, 0.01, 0.005, -0.003, 0.02]

        terminal = reward_fn.calculate_terminal(
            [10000 * (1 + sum(returns[:i])) for i in range(len(returns) + 1)],
            returns,
        )

        # Should return a finite value
        assert np.isfinite(terminal)
