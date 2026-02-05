"""
Market friction modeling.

Simulates realistic trading costs including:
- Transaction fees (maker/taker)
- Slippage estimation
- Execution delay
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from trading_agent.utils.config import FrictionConfig


@dataclass
class ExecutionResult:
    """Result of order execution with friction applied."""

    executed_price: float
    executed_quantity: float
    total_cost: float
    transaction_fee: float
    slippage_cost: float
    is_delayed: bool


class FrictionModel:
    """
    Model for simulating market frictions.

    Includes:
    - Transaction costs (maker/taker fees)
    - Slippage (price impact)
    - Execution delay (next-bar execution)
    """

    def __init__(
        self,
        transaction_cost: float = 0.001,
        slippage: float = 0.0005,
        execution_delay: int = 1,
        volume_impact: bool = False,
        impact_factor: float = 0.1,
    ) -> None:
        """
        Initialize friction model.

        Args:
            transaction_cost: Base transaction cost as fraction (0.001 = 0.1%).
            slippage: Base slippage as fraction.
            execution_delay: Candles to wait before execution (0 = instant).
            volume_impact: Whether to model volume-based price impact.
            impact_factor: Factor for volume impact calculation.
        """
        self.transaction_cost = transaction_cost
        self.slippage = slippage
        self.execution_delay = execution_delay
        self.volume_impact = volume_impact
        self.impact_factor = impact_factor

    @classmethod
    def from_config(cls, config: FrictionConfig) -> "FrictionModel":
        """Create from configuration."""
        return cls(
            transaction_cost=config.transaction_cost,
            slippage=config.slippage,
            execution_delay=config.execution_delay,
        )

    def calculate_execution_price(
        self,
        price: float,
        quantity: float,
        is_buy: bool,
        volume: float | None = None,
    ) -> tuple[float, float]:
        """
        Calculate execution price with slippage.

        Args:
            price: Base price (e.g., close price).
            quantity: Order quantity.
            is_buy: Whether this is a buy order.
            volume: Optional volume for volume-based impact.

        Returns:
            Tuple of (execution_price, slippage_cost).
        """
        # Base slippage
        slippage_pct = self.slippage

        # Add volume impact if enabled
        if self.volume_impact and volume is not None and volume > 0:
            # Simple linear impact model
            position_ratio = abs(quantity) / volume
            volume_slippage = self.impact_factor * position_ratio
            slippage_pct += volume_slippage

        # Apply slippage direction
        if is_buy:
            execution_price = price * (1 + slippage_pct)
        else:
            execution_price = price * (1 - slippage_pct)

        slippage_cost = abs(execution_price - price) * abs(quantity)

        return execution_price, slippage_cost

    def calculate_transaction_fee(
        self,
        price: float,
        quantity: float,
    ) -> float:
        """
        Calculate transaction fee.

        Args:
            price: Execution price.
            quantity: Order quantity.

        Returns:
            Transaction fee amount.
        """
        notional_value = price * abs(quantity)
        return notional_value * self.transaction_cost

    def execute_order(
        self,
        price: float,
        quantity: float,
        is_buy: bool,
        volume: float | None = None,
    ) -> ExecutionResult:
        """
        Execute an order with all frictions applied.

        Args:
            price: Base execution price.
            quantity: Order quantity.
            is_buy: Whether buying.
            volume: Optional volume for impact.

        Returns:
            ExecutionResult with all costs.
        """
        # Calculate execution price with slippage
        exec_price, slippage_cost = self.calculate_execution_price(
            price, quantity, is_buy, volume
        )

        # Calculate transaction fee
        tx_fee = self.calculate_transaction_fee(exec_price, quantity)

        # Total cost
        total_cost = slippage_cost + tx_fee

        return ExecutionResult(
            executed_price=exec_price,
            executed_quantity=quantity,
            total_cost=total_cost,
            transaction_fee=tx_fee,
            slippage_cost=slippage_cost,
            is_delayed=self.execution_delay > 0,
        )

    def get_total_cost_estimate(
        self,
        price: float,
        quantity: float,
    ) -> float:
        """
        Get estimated total cost for an order (for reward calculation).

        Args:
            price: Order price.
            quantity: Order quantity.

        Returns:
            Estimated total cost as fraction of trade value.
        """
        return self.transaction_cost + self.slippage


class ZeroFrictionModel(FrictionModel):
    """No-friction model for testing and benchmarking."""

    def __init__(self) -> None:
        super().__init__(
            transaction_cost=0.0,
            slippage=0.0,
            execution_delay=0,
        )


class RealisticCryptoFriction(FrictionModel):
    """Realistic friction model for cryptocurrency trading."""

    def __init__(self, exchange: str = "binance") -> None:
        # Exchange-specific defaults
        fees = {
            "binance": 0.001,  # 0.1% maker/taker
            "coinbase": 0.006,  # 0.6% for basic accounts
            "kraken": 0.0026,  # 0.26% maker/taker
        }

        super().__init__(
            transaction_cost=fees.get(exchange.lower(), 0.001),
            slippage=0.0005,  # 0.05% estimated
            execution_delay=1,  # Next candle
            volume_impact=True,
            impact_factor=0.1,
        )
