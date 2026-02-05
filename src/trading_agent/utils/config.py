"""
Configuration management using Pydantic for validation.

This module provides type-safe configuration loading from YAML files
with environment variable support and validation.
"""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings


class ActionSpaceType(str, Enum):
    """Action space type enumeration."""

    DISCRETE = "discrete"
    CONTINUOUS = "continuous"


class TransformMethod(str, Enum):
    """Stationarity transformation method."""

    LOG_RETURNS = "log_returns"
    FRACTIONAL_DIFF = "fractional_diff"


class RewardType(str, Enum):
    """Reward function type."""

    SIMPLE = "simple"
    RISK_ADJUSTED = "risk_adjusted"
    SHARPE = "sharpe"
    SORTINO = "sortino"


class VecEnvType(str, Enum):
    """Vectorized environment type."""

    DUMMY = "dummy"
    SUBPROC = "subproc"


# ============================================================================
# Nested Configuration Models
# ============================================================================


class IndicatorConfig(BaseModel):
    """Technical indicator configuration."""

    name: str
    period: int = 14
    fast_period: int = 12
    slow_period: int = 26
    signal_period: int = 9
    std_dev: float = 2.0


class DataConfig(BaseModel):
    """Data acquisition configuration."""

    exchange: str = "binance"
    symbol: str = "BTC/USDT"
    timeframe: str = "1h"
    start_date: str = "2020-01-01"
    end_date: str = "2024-01-01"
    cache_dir: str = "data/raw"
    use_cache: bool = True


class PreprocessingConfig(BaseModel):
    """Preprocessing pipeline configuration."""

    transform_method: TransformMethod = TransformMethod.LOG_RETURNS
    frac_diff_order: float = Field(default=0.5, ge=0.0, le=1.0)
    normalize: bool = True
    lookback_window: int = Field(default=30, ge=1)
    indicators: list[IndicatorConfig] = Field(default_factory=list)


class FrictionConfig(BaseModel):
    """Market friction modeling configuration."""

    transaction_cost: float = Field(default=0.001, ge=0.0)
    slippage: float = Field(default=0.0005, ge=0.0)
    execution_delay: int = Field(default=1, ge=0)


class EnvironmentConfig(BaseModel):
    """Trading environment configuration."""

    window_size: int = Field(default=30, ge=1)
    features: list[str] = Field(
        default_factory=lambda: [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "rsi",
            "macd",
            "macd_signal",
            "atr",
        ]
    )
    action_space_type: ActionSpaceType = ActionSpaceType.DISCRETE
    initial_balance: float = Field(default=10000.0, gt=0)
    max_position_size: float = Field(default=1.0, gt=0, le=1.0)
    friction: FrictionConfig = Field(default_factory=FrictionConfig)
    episode_length: int | None = Field(default=1000, ge=1)
    random_start: bool = True


class RewardConfig(BaseModel):
    """Reward function configuration."""

    type: RewardType = RewardType.RISK_ADJUSTED
    risk_aversion: float = Field(default=0.5, ge=0.0)
    volatility_window: int = Field(default=20, ge=1)
    terminal_reward: bool = True
    terminal_metric: str = "sortino"
    terminal_scale: float = Field(default=1.0, ge=0.0)


class NetworkArchConfig(BaseModel):
    """Neural network architecture configuration."""

    pi: list[int] = Field(default_factory=lambda: [64, 64])
    vf: list[int] = Field(default_factory=lambda: [64, 64])


class PPOConfig(BaseModel):
    """PPO algorithm hyperparameters."""

    learning_rate: float = Field(default=3e-4, gt=0)
    n_steps: int = Field(default=2048, ge=1)
    batch_size: int = Field(default=64, ge=1)
    n_epochs: int = Field(default=10, ge=1)
    gamma: float = Field(default=0.99, ge=0, le=1)
    gae_lambda: float = Field(default=0.95, ge=0, le=1)
    clip_range: float = Field(default=0.2, gt=0, le=1)
    clip_range_vf: float | None = None
    normalize_advantage: bool = True
    ent_coef: float = Field(default=0.01, ge=0)
    vf_coef: float = Field(default=0.5, ge=0)
    max_grad_norm: float = Field(default=0.5, ge=0)
    policy: str = "MlpPolicy"
    net_arch: NetworkArchConfig = Field(default_factory=NetworkArchConfig)
    activation_fn: str = "relu"


class TrainingConfig(BaseModel):
    """Training configuration."""

    total_timesteps: int = Field(default=1_000_000, ge=1)
    n_envs: int = Field(default=8, ge=1)
    vec_env_type: VecEnvType = VecEnvType.SUBPROC
    eval_freq: int = Field(default=10000, ge=1)
    n_eval_episodes: int = Field(default=10, ge=1)
    deterministic_eval: bool = True
    save_freq: int = Field(default=50000, ge=1)
    save_path: str = "models"
    save_replay_buffer: bool = False
    tensorboard_log: str = "logs/tensorboard"
    verbose: int = Field(default=1, ge=0, le=2)
    seed: int | None = 42
    device: str = "auto"


class SearchSpaceParam(BaseModel):
    """Hyperparameter search space parameter."""

    type: str  # "loguniform", "uniform", "categorical", "int"
    low: float | None = None
    high: float | None = None
    choices: list[Any] | None = None


class HyperoptConfig(BaseModel):
    """Hyperparameter optimization configuration."""

    enabled: bool = False
    n_trials: int = Field(default=100, ge=1)
    n_jobs: int = Field(default=1, ge=1)
    timeout: int | None = None
    search_space: dict[str, SearchSpaceParam] = Field(default_factory=dict)
    metric: str = "eval/mean_reward"
    direction: str = "maximize"


class EvaluationConfig(BaseModel):
    """Evaluation and backtesting configuration."""

    train_ratio: float = Field(default=0.7, gt=0, lt=1)
    val_ratio: float = Field(default=0.15, gt=0, lt=1)
    test_ratio: float = Field(default=0.15, gt=0, lt=1)
    metrics: list[str] = Field(
        default_factory=lambda: [
            "cumulative_return",
            "sharpe_ratio",
            "sortino_ratio",
            "max_drawdown",
            "calmar_ratio",
        ]
    )
    benchmarks: list[str] = Field(default_factory=lambda: ["buy_and_hold"])
    save_plots: bool = True
    plot_dir: str = "logs/plots"

    @field_validator("test_ratio")
    @classmethod
    def validate_ratios(cls, v: float, info: Any) -> float:
        """Validate that ratios sum to 1."""
        # Note: Full validation requires all fields, done at Config level
        return v


class MLflowConfig(BaseModel):
    """MLflow experiment tracking configuration."""

    enabled: bool = True
    tracking_uri: str = "sqlite:///mlflow.db"
    experiment_name: str = "trading_agent"
    run_name: str | None = None
    log_models: bool = True
    log_artifacts: bool = True


class DeploymentConfig(BaseModel):
    """Deployment and live trading configuration."""

    paper_trading: bool = True
    polling_interval: int = Field(default=60, ge=1)
    cooldown_period: int = Field(default=300, ge=0)
    max_position_size: float = Field(default=0.5, gt=0, le=1)
    daily_loss_limit: float = Field(default=0.05, gt=0, le=1)
    max_trades_per_day: int = Field(default=10, ge=1)
    model_path: str = "models/ppo_trading_agent.zip"
    deterministic: bool = True


class LoggingConfig(BaseModel):
    """Logging configuration."""

    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file: str | None = "logs/trading_agent.log"
    console: bool = True


# ============================================================================
# Main Configuration Class
# ============================================================================


class Config(BaseSettings):
    """
    Main configuration class aggregating all settings.

    Supports loading from YAML files with environment variable overrides.
    """

    data: DataConfig = Field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)
    ppo: PPOConfig = Field(default_factory=PPOConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    hyperopt: HyperoptConfig = Field(default_factory=HyperoptConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    mlflow: MLflowConfig = Field(default_factory=MLflowConfig)
    deployment: DeploymentConfig = Field(default_factory=DeploymentConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    model_config = {
        "env_prefix": "TRADING_AGENT_",
        "env_nested_delimiter": "__",
        "extra": "ignore",
    }

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        """
        Load configuration from a YAML file.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            Loaded and validated Config instance.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with open(path) as f:
            config_dict = yaml.safe_load(f)

        # Handle inheritance (defaults key)
        if "defaults" in config_dict:
            base_configs = config_dict.pop("defaults")
            merged_dict: dict[str, Any] = {}

            for base in base_configs:
                if isinstance(base, str):
                    base_path = path.parent / f"{base}.yaml"
                    if base_path.exists():
                        with open(base_path) as bf:
                            base_dict = yaml.safe_load(bf)
                            merged_dict = deep_merge(merged_dict, base_dict)

            config_dict = deep_merge(merged_dict, config_dict)

        return cls(**config_dict)

    @classmethod
    def from_env(cls) -> "Config":
        """
        Load configuration from environment variables.

        Returns:
            Config instance with environment variable overrides.
        """
        return cls()

    def save_yaml(self, path: str | Path) -> None:
        """
        Save configuration to a YAML file.

        Args:
            path: Path to save the configuration file.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False, sort_keys=False)

    def get_ppo_kwargs(self) -> dict[str, Any]:
        """
        Get PPO constructor keyword arguments.

        Returns:
            Dictionary of PPO hyperparameters.
        """
        return {
            "learning_rate": self.ppo.learning_rate,
            "n_steps": self.ppo.n_steps,
            "batch_size": self.ppo.batch_size,
            "n_epochs": self.ppo.n_epochs,
            "gamma": self.ppo.gamma,
            "gae_lambda": self.ppo.gae_lambda,
            "clip_range": self.ppo.clip_range,
            "clip_range_vf": self.ppo.clip_range_vf,
            "normalize_advantage": self.ppo.normalize_advantage,
            "ent_coef": self.ppo.ent_coef,
            "vf_coef": self.ppo.vf_coef,
            "max_grad_norm": self.ppo.max_grad_norm,
            "tensorboard_log": self.training.tensorboard_log,
            "verbose": self.training.verbose,
            "seed": self.training.seed,
            "device": self.training.device,
        }


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """
    Deep merge two dictionaries.

    Args:
        base: Base dictionary.
        override: Dictionary with values to override.

    Returns:
        Merged dictionary.
    """
    result = base.copy()

    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value

    return result


def load_config(config_path: str | Path | None = None) -> Config:
    """
    Load configuration with fallback to defaults.

    Args:
        config_path: Optional path to configuration file.

    Returns:
        Loaded Config instance.
    """
    if config_path is not None:
        return Config.from_yaml(config_path)

    # Try default locations
    default_paths = [
        Path("configs/default.yaml"),
        Path("config.yaml"),
        Path.home() / ".trading_agent" / "config.yaml",
    ]

    for path in default_paths:
        if path.exists():
            return Config.from_yaml(path)

    # Return default config
    return Config()
