"""
Training orchestration module.

Provides high-level training interface with support for
experiment tracking, checkpointing, and evaluation.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from trading_agent.data.dataset import TradingDataset
from trading_agent.model.agent import PPOAgent
from trading_agent.model.callbacks import create_callback_list
from trading_agent.preprocessing.pipeline import PreprocessingPipeline
from trading_agent.training.vectorized import (
    create_eval_env,
    create_vectorized_env,
    get_vec_normalize,
    save_vec_normalize,
)
from trading_agent.utils.config import Config, load_config
from trading_agent.utils.logging import get_logger, setup_logging
from trading_agent.utils.serialization import save_model

if TYPE_CHECKING:
    from stable_baselines3.common.vec_env import VecEnv

logger = get_logger(__name__)


class Trainer:
    """
    Training orchestrator for PPO agent.

    Handles the full training pipeline:
    1. Data loading and preprocessing
    2. Environment creation
    3. Agent training with callbacks
    4. Model saving and experiment tracking
    """

    def __init__(
        self,
        config: Config,
        data: pd.DataFrame | None = None,
        preprocessor: PreprocessingPipeline | None = None,
    ) -> None:
        """
        Initialize trainer.

        Args:
            config: Training configuration.
            data: Optional preprocessed data (if not provided, will be fetched).
            preprocessor: Optional fitted preprocessor.
        """
        self.config = config
        self.data = data
        self.preprocessor = preprocessor

        # Will be initialized during setup
        self.train_data: pd.DataFrame | None = None
        self.eval_data: pd.DataFrame | None = None
        self.train_env: VecEnv | None = None
        self.eval_env: VecEnv | None = None
        self.agent: PPOAgent | None = None

        # Training state
        self._is_setup = False
        self._run_id: str | None = None

    @classmethod
    def from_config_path(cls, config_path: str | Path) -> "Trainer":
        """
        Create trainer from config file path.

        Args:
            config_path: Path to configuration file.

        Returns:
            Configured Trainer instance.
        """
        config = load_config(config_path)
        return cls(config)

    def setup(self) -> "Trainer":
        """
        Set up training components.

        Initializes data, preprocessing, environments, and agent.

        Returns:
            Self for chaining.
        """
        logger.info("Setting up training...")

        # Setup logging
        setup_logging(self.config.logging)

        # Generate run ID
        self._run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Load and preprocess data if not provided
        if self.data is None:
            self.data = self._load_data()

        if self.preprocessor is None:
            self.preprocessor = self._create_preprocessor()

        # Preprocess data
        processed_data = self.preprocessor.fit_transform(self.data)
        logger.info(f"Preprocessed data shape: {processed_data.shape}")

        # Split data
        dataset = TradingDataset(processed_data)
        split = dataset.split(
            train_ratio=self.config.evaluation.train_ratio,
            val_ratio=self.config.evaluation.val_ratio,
            test_ratio=self.config.evaluation.test_ratio,
        )
        self.train_data = split.train
        self.eval_data = split.validation

        logger.info(
            f"Data split: train={len(self.train_data)}, "
            f"eval={len(self.eval_data)}"
        )

        # Create environments
        self.train_env = create_vectorized_env(
            self.train_data,
            self.config,
            use_subproc=self.config.training.vec_env_type.value == "subproc",
        )

        self.eval_env = create_eval_env(
            self.eval_data,
            self.config,
            training_vec_env=get_vec_normalize(self.train_env),
        )

        # Create agent
        self.agent = PPOAgent.from_config(self.train_env, self.config)

        self._is_setup = True
        logger.info("Training setup complete")

        return self

    def _load_data(self) -> pd.DataFrame:
        """Load training data."""
        from trading_agent.data.fetcher import CCXTFetcher

        logger.info("Loading data from exchange...")

        fetcher = CCXTFetcher.from_config(self.config.data)
        data = fetcher.fetch_ohlcv(
            symbol=self.config.data.symbol,
            timeframe=self.config.data.timeframe,
            start_date=self.config.data.start_date,
            end_date=self.config.data.end_date,
        )

        logger.info(f"Loaded {len(data)} candles")
        return data

    def _create_preprocessor(self) -> PreprocessingPipeline:
        """Create preprocessing pipeline."""
        return PreprocessingPipeline.from_config(self.config.preprocessing)

    def train(
        self,
        total_timesteps: int | None = None,
        progress_bar: bool = True,
    ) -> dict[str, Any]:
        """
        Run training.

        Args:
            total_timesteps: Override total timesteps from config.
            progress_bar: Whether to show progress bar.

        Returns:
            Training results dictionary.
        """
        if not self._is_setup:
            self.setup()

        if total_timesteps is None:
            total_timesteps = self.config.training.total_timesteps

        logger.info(f"Starting training for {total_timesteps:,} timesteps")

        # Create callbacks
        save_path = Path(self.config.training.save_path) / self._run_id
        callbacks = create_callback_list(
            save_path=save_path,
            save_freq=self.config.training.save_freq,
            eval_env=self.eval_env,
            eval_freq=self.config.training.eval_freq,
            n_eval_episodes=self.config.training.n_eval_episodes,
            use_mlflow=self.config.mlflow.enabled,
            verbose=self.config.training.verbose,
        )

        # Start MLflow run if enabled
        if self.config.mlflow.enabled:
            self._start_mlflow_run()

        # Train
        self.agent.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=progress_bar,
        )

        # Save final model
        final_model_path = save_path / "final_model"
        self._save_training_artifacts(final_model_path)

        # Get final metrics
        results = self._get_training_results()

        # End MLflow run
        if self.config.mlflow.enabled:
            self._end_mlflow_run(results)

        logger.info(f"Training complete. Model saved to {final_model_path}")
        return results

    def _save_training_artifacts(self, path: Path) -> None:
        """Save model and training artifacts."""
        path.mkdir(parents=True, exist_ok=True)

        # Save model with config and preprocessor
        save_model(
            model=self.agent.model,
            path=path,
            config=self.config,
            preprocessor=self.preprocessor,
            metadata={
                "run_id": self._run_id,
                "timesteps": self.agent.num_timesteps,
            },
        )

        # Save VecNormalize stats
        if self.train_env is not None:
            save_vec_normalize(self.train_env, str(path / "vec_normalize.pkl"))

    def _get_training_results(self) -> dict[str, Any]:
        """Get training results and metrics."""
        results = {
            "run_id": self._run_id,
            "timesteps": self.agent.num_timesteps,
        }

        # Evaluate on eval environment
        if self.eval_env is not None and self.agent is not None:
            eval_results = self.agent.evaluate(
                self.eval_env,
                n_episodes=self.config.training.n_eval_episodes,
                deterministic=True,
            )
            results.update(eval_results)

        return results

    def _start_mlflow_run(self) -> None:
        """Start MLflow tracking run."""
        try:
            import mlflow

            mlflow.set_tracking_uri(self.config.mlflow.tracking_uri)
            mlflow.set_experiment(self.config.mlflow.experiment_name)

            run_name = self.config.mlflow.run_name or f"run_{self._run_id}"
            mlflow.start_run(run_name=run_name)

            # Log config
            mlflow.log_params(
                {
                    "learning_rate": self.config.ppo.learning_rate,
                    "n_steps": self.config.ppo.n_steps,
                    "batch_size": self.config.ppo.batch_size,
                    "n_epochs": self.config.ppo.n_epochs,
                    "gamma": self.config.ppo.gamma,
                    "gae_lambda": self.config.ppo.gae_lambda,
                    "clip_range": self.config.ppo.clip_range,
                    "ent_coef": self.config.ppo.ent_coef,
                    "n_envs": self.config.training.n_envs,
                    "total_timesteps": self.config.training.total_timesteps,
                }
            )

            logger.info(f"Started MLflow run: {run_name}")

        except ImportError:
            logger.warning("MLflow not installed, skipping tracking")

    def _end_mlflow_run(self, results: dict[str, Any]) -> None:
        """End MLflow tracking run."""
        try:
            import mlflow

            # Log final metrics
            for key, value in results.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(f"final_{key}", value)

            mlflow.end_run()
            logger.info("Ended MLflow run")

        except ImportError:
            pass

    def close(self) -> None:
        """Clean up resources."""
        if self.train_env is not None:
            self.train_env.close()
        if self.eval_env is not None:
            self.eval_env.close()


def train(
    config_path: str | Path | None = None,
    total_timesteps: int | None = None,
) -> dict[str, Any]:
    """
    Convenience function to run training.

    Args:
        config_path: Path to configuration file.
        total_timesteps: Override total timesteps.

    Returns:
        Training results.
    """
    config = load_config(config_path)
    trainer = Trainer(config)

    try:
        results = trainer.train(total_timesteps=total_timesteps)
        return results
    finally:
        trainer.close()
