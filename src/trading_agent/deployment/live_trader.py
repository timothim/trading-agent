"""
Live trading loop implementation.

Provides real-time trading with safety features and monitoring.
"""

from __future__ import annotations

import signal
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from trading_agent.data.fetcher import CCXTFetcher
from trading_agent.deployment.inference import InferenceEngine
from trading_agent.utils.logging import get_logger

if TYPE_CHECKING:
    from trading_agent.utils.config import Config, DeploymentConfig

logger = get_logger(__name__)


class LiveTrader:
    """
    Live trading system with safety controls.

    Features:
    - Real-time data fetching
    - Position management
    - Safety limits (max position, daily loss)
    - Paper trading mode
    - Graceful shutdown
    """

    def __init__(
        self,
        inference_engine: InferenceEngine,
        fetcher: CCXTFetcher,
        config: Config,
        paper_trading: bool = True,
    ) -> None:
        """
        Initialize live trader.

        Args:
            inference_engine: Model inference engine.
            fetcher: Data fetcher for market data.
            config: Configuration.
            paper_trading: Enable paper trading mode.
        """
        self.engine = inference_engine
        self.fetcher = fetcher
        self.config = config
        self.paper_trading = paper_trading

        deploy_config = config.deployment

        # Trading parameters
        self.symbol = config.data.symbol
        self.timeframe = config.data.timeframe
        self.polling_interval = deploy_config.polling_interval
        self.cooldown_period = deploy_config.cooldown_period

        # Safety limits
        self.max_position_size = deploy_config.max_position_size
        self.daily_loss_limit = deploy_config.daily_loss_limit
        self.max_trades_per_day = deploy_config.max_trades_per_day

        # State
        self._running = False
        self._current_position = 0.0
        self._last_trade_time: datetime | None = None
        self._daily_pnl = 0.0
        self._daily_trades = 0
        self._start_balance = 0.0

        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        logger.info(
            f"Initialized LiveTrader: symbol={self.symbol}, "
            f"paper_trading={paper_trading}"
        )

    @classmethod
    def from_config(cls, config: Config) -> "LiveTrader":
        """
        Create live trader from configuration.

        Args:
            config: Configuration.

        Returns:
            Configured LiveTrader.
        """
        # Create inference engine
        engine = InferenceEngine(
            model_path=config.deployment.model_path,
            config=config,
            deterministic=config.deployment.deterministic,
        )

        # Create data fetcher
        fetcher = CCXTFetcher.from_config(config.data)

        return cls(
            inference_engine=engine,
            fetcher=fetcher,
            config=config,
            paper_trading=config.deployment.paper_trading,
        )

    def _signal_handler(self, signum: int, frame: Any) -> None:
        """Handle shutdown signals."""
        logger.info(f"Received signal {signum}, initiating graceful shutdown...")
        self._running = False

    def start(self) -> None:
        """Start the live trading loop."""
        logger.info("Starting live trading loop...")
        self._running = True
        self._reset_daily_stats()

        # Initial data fetch to warm up
        self._warmup()

        try:
            while self._running:
                self._trading_iteration()
                time.sleep(self.polling_interval)

        except Exception as e:
            logger.error(f"Error in trading loop: {e}", exc_info=True)
            raise

        finally:
            self._shutdown()

    def stop(self) -> None:
        """Stop the trading loop."""
        logger.info("Stopping trading loop...")
        self._running = False

    def _warmup(self) -> None:
        """Fetch initial data to warm up the engine."""
        logger.info("Warming up with historical data...")

        window_size = self.config.environment.window_size
        warmup_bars = window_size * 2

        # Fetch recent candles
        from datetime import timedelta

        end_date = datetime.now()
        start_date = end_date - timedelta(hours=warmup_bars)

        data = self.fetcher.fetch_ohlcv(
            symbol=self.symbol,
            timeframe=self.timeframe,
            start_date=start_date,
            end_date=end_date,
        )

        # Feed to engine
        for _, row in data.iterrows():
            candle = {
                "timestamp": row["timestamp"],
                "open": row["open"],
                "high": row["high"],
                "low": row["low"],
                "close": row["close"],
                "volume": row["volume"],
            }
            self.engine.update_history(candle)

        logger.info(f"Warmed up with {len(data)} candles")

    def _trading_iteration(self) -> None:
        """Execute one trading iteration."""
        try:
            # Check if new candle is available
            latest = self._fetch_latest_candle()
            if latest is None:
                return

            # Update history
            self.engine.update_history(latest)

            # Check if ready for prediction
            if not self.engine.is_ready:
                logger.debug("Engine not ready, waiting for more data...")
                return

            # Check safety limits
            if not self._check_safety_limits():
                return

            # Get prediction
            result = self.engine.predict_from_history()
            if result is None:
                return

            action, info = result

            # Log prediction
            logger.info(
                f"Prediction: {info['action_meaning']} "
                f"(value={info['action_value']:.4f})"
            )

            # Execute trade if needed
            self._process_action(action, latest["close"])

        except Exception as e:
            logger.error(f"Error in trading iteration: {e}", exc_info=True)

    def _fetch_latest_candle(self) -> dict[str, Any] | None:
        """Fetch latest candle from exchange."""
        try:
            # Get latest ticker
            ticker = self.fetcher.get_ticker(self.symbol)

            return {
                "timestamp": datetime.now(),
                "open": ticker.get("open", ticker["last"]),
                "high": ticker.get("high", ticker["last"]),
                "low": ticker.get("low", ticker["last"]),
                "close": ticker["last"],
                "volume": ticker.get("baseVolume", 0),
            }

        except Exception as e:
            logger.warning(f"Failed to fetch latest candle: {e}")
            return None

    def _check_safety_limits(self) -> bool:
        """Check if trading is allowed based on safety limits."""
        # Daily loss limit
        if self._daily_pnl < -self.daily_loss_limit * self._start_balance:
            logger.warning(
                f"Daily loss limit reached: {self._daily_pnl:.2f}"
            )
            return False

        # Max trades per day
        if self._daily_trades >= self.max_trades_per_day:
            logger.warning(
                f"Max daily trades reached: {self._daily_trades}"
            )
            return False

        # Cooldown period
        if self._last_trade_time is not None:
            elapsed = (datetime.now() - self._last_trade_time).total_seconds()
            if elapsed < self.cooldown_period:
                logger.debug(f"In cooldown period, {self.cooldown_period - elapsed:.0f}s remaining")
                return False

        return True

    def _process_action(self, action: int | float, current_price: float) -> None:
        """Process action and execute trade if needed."""
        # Determine target position
        if isinstance(action, (int,)):
            # Discrete action
            if action == 0:  # HOLD
                return
            elif action == 1:  # BUY
                target_position = self.max_position_size
            else:  # SELL
                target_position = 0.0
        else:
            # Continuous action
            target_position = float(action) * self.max_position_size

        # Calculate position change
        position_change = target_position - self._current_position

        # Check if significant change
        if abs(position_change) < 0.01:
            return

        # Execute trade
        self._execute_trade(position_change, current_price)

    def _execute_trade(self, quantity: float, price: float) -> None:
        """Execute a trade."""
        if self.paper_trading:
            logger.info(
                f"[PAPER] {'BUY' if quantity > 0 else 'SELL'} "
                f"{abs(quantity):.4f} @ ${price:,.2f}"
            )
        else:
            logger.info(
                f"[LIVE] {'BUY' if quantity > 0 else 'SELL'} "
                f"{abs(quantity):.4f} @ ${price:,.2f}"
            )
            # TODO: Implement actual exchange order execution
            # self.fetcher.exchange.create_order(...)

        # Update state
        self._current_position += quantity
        self._last_trade_time = datetime.now()
        self._daily_trades += 1

    def _reset_daily_stats(self) -> None:
        """Reset daily statistics."""
        self._daily_pnl = 0.0
        self._daily_trades = 0
        self._start_balance = 10000.0  # TODO: Get from exchange

    def _shutdown(self) -> None:
        """Clean up on shutdown."""
        logger.info("Shutting down live trader...")

        # Close positions if needed (in paper mode, just log)
        if abs(self._current_position) > 0.01:
            logger.info(f"Open position at shutdown: {self._current_position:.4f}")

        logger.info("Live trader stopped")


def run_live_trading(config_path: str | Path) -> None:
    """
    Run live trading from config file.

    Args:
        config_path: Path to configuration file.
    """
    from trading_agent.utils.config import load_config

    config = load_config(config_path)
    trader = LiveTrader.from_config(config)
    trader.start()
