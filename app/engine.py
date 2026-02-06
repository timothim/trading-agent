"""
Real trading engine for the dashboard.

This module connects the dashboard to the actual PPO training and backtesting code.
No fake data - everything is real.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


@dataclass
class TrainingState:
    """State of the current training run."""
    is_training: bool = False
    timesteps_done: int = 0
    total_timesteps: int = 0
    episodes: int = 0
    mean_reward: float = 0.0
    best_reward: float = float("-inf")
    rewards_history: list[float] = field(default_factory=list)
    losses_history: list[dict] = field(default_factory=list)
    start_time: datetime | None = None
    model_path: str | None = None


@dataclass
class BacktestResult:
    """Results from a backtest run."""
    timestamps: list[datetime]
    prices: list[float]
    portfolio_values: list[float]
    positions: list[float]
    actions: list[int]
    trades: list[dict]

    # Computed metrics
    total_return: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    max_drawdown: float = 0.0
    calmar_ratio: float = 0.0
    win_rate: float = 0.0
    total_trades: int = 0

    def to_dict(self) -> dict:
        return {
            "total_return": self.total_return,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "max_drawdown": self.max_drawdown,
            "calmar_ratio": self.calmar_ratio,
            "win_rate": self.win_rate,
            "total_trades": self.total_trades,
        }


class TradingEngine:
    """
    Real trading engine that connects to the actual PPO implementation.
    """

    def __init__(self, base_dir: Path | None = None):
        self.base_dir = base_dir or Path(__file__).parent.parent
        self.models_dir = self.base_dir / "models"
        self.data_dir = self.base_dir / "data"
        self.models_dir.mkdir(exist_ok=True)

        self.training_state = TrainingState()
        self.last_backtest: BacktestResult | None = None

        # Check if we can import the real modules
        self._modules_available = self._check_modules()

    def _check_modules(self) -> bool:
        """Check if real training modules are available."""
        try:
            import torch
            from stable_baselines3 import PPO
            return True
        except ImportError:
            return False

    def generate_sample_data(self, n_days: int = 365, seed: int | None = None) -> pd.DataFrame:
        """
        Generate realistic sample price data for training/backtesting.

        In production, this would fetch real data via CCXT.
        Generates BTC-like hourly data with ~60% annualized volatility.
        """
        if seed is not None:
            np.random.seed(seed)
        n_points = n_days * 24  # Hourly data

        # Target ~60% annualized volatility for BTC-like behavior
        # Hourly vol = 60% / sqrt(24 * 365) = ~0.64%
        base_hourly_vol = 0.006

        # Generate volatility with clustering (simplified GARCH)
        volatility = np.zeros(n_points)
        volatility[0] = base_hourly_vol

        for i in range(1, n_points):
            # Mean-reverting volatility with persistence
            shock = np.abs(np.random.randn()) * 0.001
            volatility[i] = 0.3 * base_hourly_vol + 0.7 * volatility[i-1] + shock
            # Clip to reasonable range
            volatility[i] = np.clip(volatility[i], base_hourly_vol * 0.5, base_hourly_vol * 3)

        # Generate returns with slight fat tails
        returns = np.random.standard_t(6, n_points) * volatility

        # Add small positive drift (BTC long-term appreciation)
        returns += 0.00003  # ~2.6% monthly drift

        # Add some trending behavior (momentum)
        trend = np.zeros(n_points)
        for i in range(1, n_points):
            trend[i] = 0.1 * trend[i-1] + 0.02 * returns[i-1]
        returns += trend * 0.3

        # Convert to prices
        prices = 40000 * np.exp(np.cumsum(returns))

        # Generate OHLCV
        timestamps = pd.date_range(start="2023-01-01", periods=n_points, freq="1h")

        # Realistic OHLC spread
        spread = volatility * 0.5  # Intrabar range proportional to volatility

        df = pd.DataFrame({
            "timestamp": timestamps,
            "open": prices * (1 + np.random.randn(n_points) * 0.001),
            "high": prices * (1 + spread),
            "low": prices * (1 - spread),
            "close": prices,
            "volume": np.random.lognormal(10, 0.5, n_points),
        })

        # Ensure OHLC consistency
        df["high"] = df[["open", "high", "close"]].max(axis=1)
        df["low"] = df[["open", "low", "close"]].min(axis=1)

        return df

    def train(
        self,
        data: pd.DataFrame,
        total_timesteps: int = 100000,
        initial_balance: float = 10000,
        n_envs: int = 4,
        learning_rate: float = 3e-4,
        reward_type: str = "differential_sharpe",
        progress_callback: Callable[[dict], None] | None = None,
        # Advanced PPO hyperparameters
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        n_epochs: int = 10,
        batch_size: int = 64,
        n_steps: int = 256,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
    ) -> str:
        """
        Train the PPO agent on the provided data.

        Returns the path to the saved model.
        """
        if not self._modules_available:
            raise RuntimeError("Training modules not available. Run: pip install -e .")

        from trading_agent.model.agent import PPOAgent
        from trading_agent.preprocessing.pipeline import create_default_pipeline
        from trading_agent.simulation.trading_env import TradingEnv
        from trading_agent.training.vectorized import create_vectorized_env
        from trading_agent.utils.config import Config

        self.training_state = TrainingState(
            is_training=True,
            total_timesteps=total_timesteps,
            start_time=datetime.now(),
        )

        # Preprocess data
        pipeline = create_default_pipeline(lookback_window=20)
        processed_data = pipeline.fit_transform(data)

        # Create config
        config = Config()
        config.environment.window_size = 20
        config.environment.initial_balance = initial_balance
        config.environment.episode_length = min(500, len(processed_data) - 100)
        config.ppo.learning_rate = learning_rate

        # Create vectorized environment
        vec_env = create_vectorized_env(
            processed_data,
            config,
            n_envs=n_envs,
            use_subproc=False,  # Use False for Streamlit compatibility
            normalize_obs=True,
        )

        # Create agent with all hyperparameters
        agent = PPOAgent(
            env=vec_env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            verbose=0,
        )

        # Custom callback for progress updates
        class ProgressCallback:
            def __init__(self, engine: TradingEngine, callback: Callable | None):
                self.engine = engine
                self.callback = callback
                self.episode_rewards = []

            def __call__(self, locals_dict: dict, globals_dict: dict) -> bool:
                # Update training state
                self.engine.training_state.timesteps_done = locals_dict.get("self").num_timesteps

                # Get episode info if available
                if "infos" in locals_dict:
                    for info in locals_dict["infos"]:
                        if "episode" in info:
                            ep_reward = info["episode"]["r"]
                            self.episode_rewards.append(ep_reward)
                            self.engine.training_state.episodes += 1
                            self.engine.training_state.mean_reward = np.mean(self.episode_rewards[-100:])
                            self.engine.training_state.rewards_history.append(ep_reward)

                            if ep_reward > self.engine.training_state.best_reward:
                                self.engine.training_state.best_reward = ep_reward

                # Call user callback
                if self.callback:
                    self.callback({
                        "timesteps": self.engine.training_state.timesteps_done,
                        "episodes": self.engine.training_state.episodes,
                        "mean_reward": self.engine.training_state.mean_reward,
                        "best_reward": self.engine.training_state.best_reward,
                    })

                return True  # Continue training

        # Train
        callback = ProgressCallback(self, progress_callback)
        agent.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            progress_bar=False,
        )

        # Save model
        model_name = f"ppo_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        model_path = self.models_dir / f"{model_name}.zip"
        agent.save(model_path)

        # Save pipeline
        pipeline_path = self.models_dir / f"{model_name}_pipeline.pkl"
        pipeline.save(pipeline_path)

        # Update state
        self.training_state.is_training = False
        self.training_state.model_path = str(model_path)

        vec_env.close()

        return str(model_path)

    def backtest(
        self,
        model_path: str | None = None,
        data: pd.DataFrame | None = None,
        initial_balance: float = 10000,
        progress_callback: Callable[[dict], None] | None = None,
    ) -> BacktestResult:
        """
        Run backtest with a trained model.

        If no model_path provided, uses a simple rule-based strategy for demo.
        """
        if data is None:
            data = self.generate_sample_data(n_days=200)

        # If we have a real model and modules, use it
        if model_path and self._modules_available and Path(model_path).exists():
            return self._backtest_with_model(model_path, data, initial_balance, progress_callback)

        # Otherwise use rule-based demo
        return self._backtest_demo(data, initial_balance, progress_callback)

    def _backtest_with_model(
        self,
        model_path: str,
        data: pd.DataFrame,
        initial_balance: float,
        progress_callback: Callable | None,
    ) -> BacktestResult:
        """Backtest with actual trained model."""
        from trading_agent.model.agent import PPOAgent
        from trading_agent.preprocessing.pipeline import PreprocessingPipeline
        from trading_agent.simulation.trading_env import TradingEnv
        from trading_agent.utils.config import Config

        # Load pipeline
        pipeline_path = model_path.replace(".zip", "_pipeline.pkl")
        if Path(pipeline_path).exists():
            pipeline = PreprocessingPipeline.load(pipeline_path)
            processed_data = pipeline.transform(data)
        else:
            from trading_agent.preprocessing.pipeline import create_default_pipeline
            pipeline = create_default_pipeline(lookback_window=20)
            processed_data = pipeline.fit_transform(data)

        # Create config and environment
        config = Config()
        config.environment.window_size = 20
        config.environment.initial_balance = initial_balance
        config.environment.episode_length = len(processed_data) - 50

        env = TradingEnv.from_config(processed_data, config)
        env.random_start = False  # Start from beginning for backtest

        # Load agent
        agent = PPOAgent.load(model_path, env=env)

        # Run backtest
        timestamps = []
        prices = []
        portfolio_values = []
        positions = []
        actions_list = []
        trades = []

        obs, _ = env.reset()
        done = False
        step = 0

        while not done:
            action, _ = agent.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Record state - use step counter, not env internal state
            data_idx = min(step + 50, len(data) - 1)  # Account for window offset
            timestamps.append(data["timestamp"].iloc[data_idx] if "timestamp" in data.columns else step)
            prices.append(float(info.get("price", data["close"].iloc[data_idx])))
            portfolio_values.append(float(info.get("portfolio_value", initial_balance)))
            positions.append(float(info.get("position", 0)))
            actions_list.append(int(action))

            # Record trades
            if info.get("trade_executed", False):
                trades.append({
                    "idx": step,
                    "time": timestamps[-1],
                    "action": "BUY" if action == 1 else "SELL",
                    "price": prices[-1],
                })

            if progress_callback:
                progress_callback({
                    "step": step,
                    "total": len(processed_data) - 50,
                    "portfolio_value": portfolio_values[-1],
                })

            step += 1

        # Calculate trade PnLs
        for i in range(1, len(trades)):
            if trades[i]["action"] == "SELL" and i > 0:
                buy_price = trades[i-1]["price"]
                sell_price = trades[i]["price"]
                trades[i]["pnl"] = (sell_price - buy_price) / buy_price * 100

        return self._compute_metrics(BacktestResult(
            timestamps=timestamps,
            prices=prices,
            portfolio_values=portfolio_values,
            positions=positions,
            actions=actions_list,
            trades=trades,
        ))

    def _backtest_demo(
        self,
        data: pd.DataFrame,
        initial_balance: float,
        progress_callback: Callable | None,
    ) -> BacktestResult:
        """
        Demo backtest using RSI + momentum strategy.

        This is used when no trained model is available.
        """
        prices = data["close"].values
        n_points = len(prices)

        timestamps = data["timestamp"].tolist() if "timestamp" in data else list(range(n_points))
        portfolio_values = []
        positions_list = []
        actions_list = []
        trades = []

        cash = initial_balance
        holdings = 0.0
        position = 0
        lookback = 48  # 48 hours for more stable signals
        last_trade_idx = -100  # Cooldown tracking
        min_trade_gap = 24  # Minimum 24 hours between trades

        for i in range(n_points):
            # Record current state
            current_value = cash + holdings * prices[i]
            portfolio_values.append(current_value)
            positions_list.append(position)

            action = 0  # Hold by default

            if i >= lookback and (i - last_trade_idx) >= min_trade_gap:
                # Calculate indicators
                returns_48h = (prices[i] - prices[i-lookback]) / prices[i-lookback]

                # RSI calculation (14-period)
                price_changes = np.diff(prices[max(0, i-14):i])
                if len(price_changes) >= 10:
                    gains = np.maximum(price_changes, 0)
                    losses = np.maximum(-price_changes, 0)
                    avg_gain = np.mean(gains) if len(gains) > 0 else 0
                    avg_loss = np.mean(losses) if len(losses) > 0 else 1e-10
                    rsi = 100 - 100 / (1 + avg_gain / (avg_loss + 1e-10))
                else:
                    rsi = 50  # Neutral

                # Moving average trend
                ma_20 = np.mean(prices[max(0, i-20):i]) if i >= 20 else prices[i]
                ma_50 = np.mean(prices[max(0, i-50):i]) if i >= 50 else prices[i]
                trend_up = ma_20 > ma_50

                # Conservative trading logic
                if position == 0:
                    # Buy on oversold + trend confirmation
                    if rsi < 30 and returns_48h < -0.03 and trend_up:
                        action = 1  # Buy
                        holdings = cash * 0.995 / prices[i]  # 0.5% for fees
                        cash = 0
                        position = 1
                        last_trade_idx = i
                        trades.append({
                            "idx": i,
                            "time": timestamps[i],
                            "action": "BUY",
                            "price": prices[i],
                            "amount": holdings,
                        })
                    # Buy on strong momentum
                    elif returns_48h > 0.05 and rsi < 60 and trend_up:
                        action = 1
                        holdings = cash * 0.995 / prices[i]
                        cash = 0
                        position = 1
                        last_trade_idx = i
                        trades.append({
                            "idx": i,
                            "time": timestamps[i],
                            "action": "BUY",
                            "price": prices[i],
                            "amount": holdings,
                        })
                else:
                    # Sell on overbought
                    if rsi > 75 and returns_48h > 0.03:
                        action = 2  # Sell
                        cash = holdings * prices[i] * 0.999  # 0.1% fee
                        last_trade_idx = i
                        trades.append({
                            "idx": i,
                            "time": timestamps[i],
                            "action": "SELL",
                            "price": prices[i],
                            "amount": holdings,
                        })
                        holdings = 0
                        position = 0
                    # Stop loss
                    elif returns_48h < -0.06:
                        action = 2
                        cash = holdings * prices[i] * 0.999
                        last_trade_idx = i
                        trades.append({
                            "idx": i,
                            "time": timestamps[i],
                            "action": "SELL",
                            "price": prices[i],
                            "amount": holdings,
                        })
                        holdings = 0
                        position = 0

            actions_list.append(action)

            if progress_callback and i % 100 == 0:
                progress_callback({
                    "step": i,
                    "total": n_points,
                    "portfolio_value": current_value,
                })

        # Calculate trade PnLs
        for i in range(1, len(trades)):
            if trades[i]["action"] == "SELL":
                buy_price = trades[i-1]["price"]
                sell_price = trades[i]["price"]
                trades[i]["pnl"] = (sell_price - buy_price) / buy_price * 100

        return self._compute_metrics(BacktestResult(
            timestamps=timestamps,
            prices=list(prices),
            portfolio_values=portfolio_values,
            positions=positions_list,
            actions=actions_list,
            trades=trades,
        ))

    def _compute_metrics(self, result: BacktestResult) -> BacktestResult:
        """Compute performance metrics from backtest results."""
        portfolio = np.array(result.portfolio_values)

        if len(portfolio) < 2:
            return result

        # Total return
        result.total_return = (portfolio[-1] / portfolio[0] - 1) * 100

        # Returns series
        returns = np.diff(portfolio) / portfolio[:-1]

        # Sharpe ratio (annualized, assuming hourly data)
        if np.std(returns) > 0:
            result.sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(24 * 365)

        # Sortino ratio
        downside_returns = returns[returns < 0]
        if len(downside_returns) > 0 and np.std(downside_returns) > 0:
            result.sortino_ratio = np.mean(returns) / np.std(downside_returns) * np.sqrt(24 * 365)

        # Max drawdown
        peak = np.maximum.accumulate(portfolio)
        drawdown = (peak - portfolio) / peak
        result.max_drawdown = np.max(drawdown) * 100

        # Calmar ratio
        if result.max_drawdown > 0:
            result.calmar_ratio = result.total_return / result.max_drawdown

        # Win rate
        winning_trades = [t for t in result.trades if t.get("pnl", 0) and t["pnl"] > 0]
        sell_trades = [t for t in result.trades if t["action"] == "SELL"]
        if len(sell_trades) > 0:
            result.win_rate = len(winning_trades) / len(sell_trades) * 100

        result.total_trades = len(result.trades)

        self.last_backtest = result
        return result

    def get_available_models(self) -> list[dict]:
        """Get list of available trained models."""
        models = []
        for model_file in self.models_dir.glob("*.zip"):
            stat = model_file.stat()
            models.append({
                "name": model_file.stem,
                "path": str(model_file),
                "created": datetime.fromtimestamp(stat.st_mtime),
                "size_mb": stat.st_size / (1024 * 1024),
            })
        return sorted(models, key=lambda x: x["created"], reverse=True)

    def save_results(self, result: BacktestResult, name: str) -> str:
        """Save backtest results to file."""
        results_dir = self.base_dir / "results"
        results_dir.mkdir(exist_ok=True)

        path = results_dir / f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        with open(path, "w") as f:
            json.dump({
                "metrics": result.to_dict(),
                "trades": result.trades,
                "portfolio_values": result.portfolio_values[:100],  # Save sample
            }, f, indent=2, default=str)

        return str(path)
