"""
Training callbacks for PPO agent.

Provides callbacks for logging, checkpointing, and early stopping.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    CheckpointCallback as SB3CheckpointCallback,
    EvalCallback,
)

from trading_agent.utils.logging import get_logger

if TYPE_CHECKING:
    import gymnasium as gym

logger = get_logger(__name__)


class TrainingCallback(BaseCallback):
    """
    Custom training callback for logging and monitoring.

    Logs training progress, metrics, and episode statistics.
    """

    def __init__(
        self,
        log_freq: int = 1000,
        verbose: int = 1,
    ) -> None:
        """
        Initialize callback.

        Args:
            log_freq: Logging frequency in timesteps.
            verbose: Verbosity level.
        """
        super().__init__(verbose)
        self.log_freq = log_freq

        self._episode_rewards: list[float] = []
        self._episode_lengths: list[int] = []

    def _on_step(self) -> bool:
        """Called on each step."""
        # Log periodically
        if self.num_timesteps % self.log_freq == 0:
            self._log_progress()

        return True

    def _on_rollout_end(self) -> None:
        """Called at the end of a rollout."""
        # Log rollout statistics
        if self.verbose > 0 and len(self._episode_rewards) > 0:
            mean_reward = np.mean(self._episode_rewards[-100:])
            mean_length = np.mean(self._episode_lengths[-100:])
            logger.debug(
                f"Rollout end: mean_reward={mean_reward:.2f}, "
                f"mean_length={mean_length:.0f}"
            )

    def _log_progress(self) -> None:
        """Log training progress."""
        if self.verbose > 0:
            logger.info(
                f"Timesteps: {self.num_timesteps:,} | "
                f"Episodes: {len(self._episode_rewards)}"
            )


class CheckpointCallback(SB3CheckpointCallback):
    """
    Extended checkpoint callback with additional features.

    Saves model checkpoints with metadata.
    """

    def __init__(
        self,
        save_freq: int,
        save_path: str | Path,
        name_prefix: str = "ppo_checkpoint",
        save_replay_buffer: bool = False,
        save_vecnormalize: bool = True,
        verbose: int = 1,
    ) -> None:
        """
        Initialize checkpoint callback.

        Args:
            save_freq: Save frequency in timesteps.
            save_path: Directory to save checkpoints.
            name_prefix: Checkpoint file prefix.
            save_replay_buffer: Whether to save replay buffer.
            save_vecnormalize: Whether to save VecNormalize stats.
            verbose: Verbosity level.
        """
        super().__init__(
            save_freq=save_freq,
            save_path=str(save_path),
            name_prefix=name_prefix,
            save_replay_buffer=save_replay_buffer,
            save_vecnormalize=save_vecnormalize,
            verbose=verbose,
        )

    def _on_step(self) -> bool:
        """Called on each step."""
        if self.n_calls % self.save_freq == 0:
            if self.verbose > 0:
                logger.info(
                    f"Saving checkpoint at timestep {self.num_timesteps:,}"
                )
        return super()._on_step()


class EarlyStoppingCallback(BaseCallback):
    """
    Early stopping callback based on evaluation performance.

    Stops training if evaluation reward doesn't improve for
    a specified number of evaluations.
    """

    def __init__(
        self,
        eval_env: gym.Env,
        eval_freq: int = 10000,
        n_eval_episodes: int = 5,
        patience: int = 10,
        min_improvement: float = 0.01,
        verbose: int = 1,
    ) -> None:
        """
        Initialize early stopping callback.

        Args:
            eval_env: Evaluation environment.
            eval_freq: Evaluation frequency in timesteps.
            n_eval_episodes: Number of evaluation episodes.
            patience: Evaluations without improvement before stopping.
            min_improvement: Minimum improvement threshold.
            verbose: Verbosity level.
        """
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.patience = patience
        self.min_improvement = min_improvement

        self._best_reward: float = float("-inf")
        self._no_improvement_count: int = 0
        self._last_eval_timesteps: int = 0

    def _on_step(self) -> bool:
        """Called on each step."""
        if self.num_timesteps - self._last_eval_timesteps >= self.eval_freq:
            self._evaluate()
            self._last_eval_timesteps = self.num_timesteps

            if self._no_improvement_count >= self.patience:
                if self.verbose > 0:
                    logger.info(
                        f"Early stopping at timestep {self.num_timesteps:,} "
                        f"(no improvement for {self.patience} evaluations)"
                    )
                return False

        return True

    def _evaluate(self) -> None:
        """Run evaluation."""
        episode_rewards = []

        for _ in range(self.n_eval_episodes):
            obs, _ = self.eval_env.reset()
            done = False
            episode_reward = 0.0

            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = self.eval_env.step(action)
                episode_reward += reward
                done = terminated or truncated

            episode_rewards.append(episode_reward)

        mean_reward = np.mean(episode_rewards)

        if mean_reward > self._best_reward * (1 + self.min_improvement):
            self._best_reward = mean_reward
            self._no_improvement_count = 0
            if self.verbose > 0:
                logger.info(f"New best reward: {mean_reward:.2f}")
        else:
            self._no_improvement_count += 1

        if self.verbose > 0:
            logger.info(
                f"Eval at {self.num_timesteps:,}: "
                f"mean_reward={mean_reward:.2f}, "
                f"best={self._best_reward:.2f}, "
                f"no_improve={self._no_improvement_count}"
            )


class MLflowCallback(BaseCallback):
    """
    MLflow logging callback.

    Logs training metrics to MLflow.
    """

    def __init__(
        self,
        log_freq: int = 1000,
        verbose: int = 1,
    ) -> None:
        """
        Initialize MLflow callback.

        Args:
            log_freq: Logging frequency in timesteps.
            verbose: Verbosity level.
        """
        super().__init__(verbose)
        self.log_freq = log_freq
        self._mlflow_available = False

        try:
            import mlflow

            self._mlflow = mlflow
            self._mlflow_available = True
        except ImportError:
            logger.warning("MLflow not available, skipping MLflow logging")

    def _on_step(self) -> bool:
        """Called on each step."""
        if not self._mlflow_available:
            return True

        if self.num_timesteps % self.log_freq == 0:
            # Log training metrics
            if hasattr(self.model, "logger") and self.model.logger is not None:
                for key, value in self.model.logger.name_to_value.items():
                    if isinstance(value, (int, float)):
                        self._mlflow.log_metric(key, value, step=self.num_timesteps)

        return True

    def _on_training_end(self) -> None:
        """Called at the end of training."""
        if self._mlflow_available and self.verbose > 0:
            logger.info("MLflow logging completed")


def create_callback_list(
    save_path: str | Path,
    save_freq: int = 50000,
    eval_env: gym.Env | None = None,
    eval_freq: int = 10000,
    n_eval_episodes: int = 5,
    early_stopping: bool = False,
    patience: int = 10,
    use_mlflow: bool = False,
    verbose: int = 1,
) -> CallbackList:
    """
    Create a list of training callbacks.

    Args:
        save_path: Directory for checkpoints.
        save_freq: Checkpoint save frequency.
        eval_env: Evaluation environment.
        eval_freq: Evaluation frequency.
        n_eval_episodes: Episodes per evaluation.
        early_stopping: Whether to use early stopping.
        patience: Early stopping patience.
        use_mlflow: Whether to log to MLflow.
        verbose: Verbosity level.

    Returns:
        CallbackList with configured callbacks.
    """
    callbacks = []

    # Training progress callback
    callbacks.append(TrainingCallback(log_freq=1000, verbose=verbose))

    # Checkpoint callback
    callbacks.append(
        CheckpointCallback(
            save_freq=save_freq,
            save_path=save_path,
            verbose=verbose,
        )
    )

    # Evaluation callback
    if eval_env is not None:
        if early_stopping:
            callbacks.append(
                EarlyStoppingCallback(
                    eval_env=eval_env,
                    eval_freq=eval_freq,
                    n_eval_episodes=n_eval_episodes,
                    patience=patience,
                    verbose=verbose,
                )
            )
        else:
            callbacks.append(
                EvalCallback(
                    eval_env=eval_env,
                    n_eval_episodes=n_eval_episodes,
                    eval_freq=eval_freq,
                    best_model_save_path=str(Path(save_path) / "best_model"),
                    deterministic=True,
                    verbose=verbose,
                )
            )

    # MLflow callback
    if use_mlflow:
        callbacks.append(MLflowCallback(verbose=verbose))

    return CallbackList(callbacks)
