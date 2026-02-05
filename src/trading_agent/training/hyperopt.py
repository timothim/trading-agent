"""
Hyperparameter optimization using Optuna.

Provides automated hyperparameter tuning for PPO agent.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from trading_agent.data.dataset import TradingDataset
from trading_agent.model.agent import PPOAgent
from trading_agent.preprocessing.pipeline import PreprocessingPipeline
from trading_agent.training.vectorized import create_eval_env, create_vectorized_env
from trading_agent.utils.config import Config, load_config
from trading_agent.utils.logging import get_logger

if TYPE_CHECKING:
    import pandas as pd

logger = get_logger(__name__)


class HyperparameterOptimizer:
    """
    Optuna-based hyperparameter optimizer for PPO.

    Searches over:
    - Learning rate
    - Network architecture
    - PPO-specific parameters
    - Reward function parameters
    """

    def __init__(
        self,
        config: Config,
        data: pd.DataFrame,
        preprocessor: PreprocessingPipeline,
        n_trials: int = 100,
        n_timesteps_per_trial: int = 50000,
        n_eval_episodes: int = 5,
        study_name: str = "ppo_optimization",
        storage: str | None = None,
    ) -> None:
        """
        Initialize optimizer.

        Args:
            config: Base configuration.
            data: Preprocessed training data.
            preprocessor: Fitted preprocessor.
            n_trials: Number of optimization trials.
            n_timesteps_per_trial: Training timesteps per trial.
            n_eval_episodes: Episodes for evaluation.
            study_name: Optuna study name.
            storage: Optuna storage URL (for persistence).
        """
        self.config = config
        self.data = data
        self.preprocessor = preprocessor
        self.n_trials = n_trials
        self.n_timesteps_per_trial = n_timesteps_per_trial
        self.n_eval_episodes = n_eval_episodes
        self.study_name = study_name
        self.storage = storage

        # Prepare data splits
        dataset = TradingDataset(data)
        split = dataset.split(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        self.train_data = split.train
        self.eval_data = split.validation

    def optimize(self) -> optuna.Study:
        """
        Run hyperparameter optimization.

        Returns:
            Optuna study with optimization results.
        """
        # Create study
        study = optuna.create_study(
            study_name=self.study_name,
            storage=self.storage,
            direction="maximize",
            sampler=TPESampler(n_startup_trials=10),
            pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10),
            load_if_exists=True,
        )

        logger.info(f"Starting optimization with {self.n_trials} trials")

        study.optimize(
            self._objective,
            n_trials=self.n_trials,
            catch=(Exception,),
            show_progress_bar=True,
        )

        # Log best results
        logger.info(f"Best trial: {study.best_trial.number}")
        logger.info(f"Best value: {study.best_value:.4f}")
        logger.info(f"Best params: {study.best_params}")

        return study

    def _objective(self, trial: optuna.Trial) -> float:
        """
        Optuna objective function.

        Args:
            trial: Optuna trial.

        Returns:
            Mean evaluation reward.
        """
        # Sample hyperparameters
        params = self._sample_params(trial)

        # Create modified config
        config = self._create_trial_config(params)

        # Create environments
        train_env = create_vectorized_env(
            self.train_data,
            config,
            n_envs=4,  # Reduced for faster trials
            use_subproc=False,  # DummyVecEnv for trials
        )

        eval_env = create_eval_env(
            self.eval_data,
            config,
        )

        try:
            # Create and train agent
            agent = PPOAgent(
                env=train_env,
                learning_rate=params["learning_rate"],
                n_steps=params["n_steps"],
                batch_size=params["batch_size"],
                n_epochs=params["n_epochs"],
                gamma=params["gamma"],
                gae_lambda=params["gae_lambda"],
                clip_range=params["clip_range"],
                ent_coef=params["ent_coef"],
                vf_coef=params["vf_coef"],
                verbose=0,
            )

            # Train with pruning callback
            agent.learn(
                total_timesteps=self.n_timesteps_per_trial,
                progress_bar=False,
            )

            # Evaluate
            eval_results = agent.evaluate(
                eval_env,
                n_episodes=self.n_eval_episodes,
                deterministic=True,
            )

            mean_reward = eval_results["mean_reward"]

            # Report intermediate value for pruning
            trial.report(mean_reward, step=self.n_timesteps_per_trial)

            if trial.should_prune():
                raise optuna.TrialPruned()

            return mean_reward

        finally:
            train_env.close()
            eval_env.close()

    def _sample_params(self, trial: optuna.Trial) -> dict[str, Any]:
        """Sample hyperparameters for a trial."""
        return {
            # Learning rate (log scale)
            "learning_rate": trial.suggest_float(
                "learning_rate", 1e-5, 1e-2, log=True
            ),
            # PPO parameters
            "n_steps": trial.suggest_categorical(
                "n_steps", [512, 1024, 2048, 4096]
            ),
            "batch_size": trial.suggest_categorical(
                "batch_size", [32, 64, 128, 256]
            ),
            "n_epochs": trial.suggest_int("n_epochs", 3, 30),
            "gamma": trial.suggest_float("gamma", 0.9, 0.9999, log=True),
            "gae_lambda": trial.suggest_float("gae_lambda", 0.8, 1.0),
            "clip_range": trial.suggest_float("clip_range", 0.1, 0.4),
            # Entropy and value coefficients
            "ent_coef": trial.suggest_float("ent_coef", 1e-5, 0.1, log=True),
            "vf_coef": trial.suggest_float("vf_coef", 0.1, 1.0),
            # Network architecture
            "net_arch_size": trial.suggest_categorical(
                "net_arch_size", ["small", "medium", "large"]
            ),
        }

    def _create_trial_config(self, params: dict[str, Any]) -> Config:
        """Create configuration for trial."""
        import copy

        config = copy.deepcopy(self.config)

        # Update PPO parameters
        config.ppo.learning_rate = params["learning_rate"]
        config.ppo.n_steps = params["n_steps"]
        config.ppo.batch_size = params["batch_size"]
        config.ppo.n_epochs = params["n_epochs"]
        config.ppo.gamma = params["gamma"]
        config.ppo.gae_lambda = params["gae_lambda"]
        config.ppo.clip_range = params["clip_range"]
        config.ppo.ent_coef = params["ent_coef"]
        config.ppo.vf_coef = params["vf_coef"]

        # Update network architecture
        net_arch_map = {
            "small": [32, 32],
            "medium": [64, 64],
            "large": [128, 128],
        }
        arch = net_arch_map[params["net_arch_size"]]
        config.ppo.net_arch.pi = arch
        config.ppo.net_arch.vf = arch

        return config

    def get_best_config(self, study: optuna.Study) -> Config:
        """
        Get configuration with best hyperparameters.

        Args:
            study: Completed Optuna study.

        Returns:
            Config with best parameters.
        """
        return self._create_trial_config(study.best_params)


def run_hyperopt(
    config_path: str | Path | None = None,
    n_trials: int = 100,
    n_timesteps_per_trial: int = 50000,
) -> optuna.Study:
    """
    Convenience function to run hyperparameter optimization.

    Args:
        config_path: Path to configuration file.
        n_trials: Number of optimization trials.
        n_timesteps_per_trial: Timesteps per trial.

    Returns:
        Optuna study with results.
    """
    from trading_agent.data.fetcher import CCXTFetcher

    config = load_config(config_path)

    # Load data
    fetcher = CCXTFetcher.from_config(config.data)
    data = fetcher.fetch_ohlcv(
        symbol=config.data.symbol,
        timeframe=config.data.timeframe,
        start_date=config.data.start_date,
        end_date=config.data.end_date,
    )

    # Preprocess
    preprocessor = PreprocessingPipeline.from_config(config.preprocessing)
    processed_data = preprocessor.fit_transform(data)

    # Run optimization
    optimizer = HyperparameterOptimizer(
        config=config,
        data=processed_data,
        preprocessor=preprocessor,
        n_trials=n_trials,
        n_timesteps_per_trial=n_timesteps_per_trial,
    )

    return optimizer.optimize()
