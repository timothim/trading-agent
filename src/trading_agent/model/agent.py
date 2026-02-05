"""
PPO Agent wrapper using Stable-Baselines3.

Provides a high-level interface for training and inference.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy

from trading_agent.model.networks import FeatureExtractor, get_activation_fn
from trading_agent.utils.logging import get_logger

if TYPE_CHECKING:
    import gymnasium as gym

    from trading_agent.utils.config import Config, PPOConfig

logger = get_logger(__name__)


class PPOAgent:
    """
    PPO Agent wrapper for trading.

    Wraps Stable-Baselines3 PPO with custom configuration and
    provides simplified interface for training and inference.
    """

    def __init__(
        self,
        env: gym.Env,
        learning_rate: float = 3e-4,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        clip_range_vf: float | None = None,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        net_arch: dict[str, list[int]] | None = None,
        activation_fn: str = "relu",
        features_dim: int = 64,
        tensorboard_log: str | None = None,
        verbose: int = 1,
        seed: int | None = None,
        device: str = "auto",
    ) -> None:
        """
        Initialize PPO agent.

        Args:
            env: Gymnasium environment.
            learning_rate: Learning rate.
            n_steps: Steps per environment per update.
            batch_size: Minibatch size.
            n_epochs: Epochs per update.
            gamma: Discount factor.
            gae_lambda: GAE lambda.
            clip_range: PPO clipping range.
            clip_range_vf: Value function clipping range.
            ent_coef: Entropy coefficient.
            vf_coef: Value function coefficient.
            max_grad_norm: Maximum gradient norm.
            net_arch: Network architecture.
            activation_fn: Activation function name.
            features_dim: Feature extractor output dimension.
            tensorboard_log: TensorBoard log directory.
            verbose: Verbosity level.
            seed: Random seed.
            device: Device (auto, cpu, cuda, mps).
        """
        self.env = env
        self.device = device
        self.seed = seed

        # Default network architecture
        net_arch = net_arch or {"pi": [64, 64], "vf": [64, 64]}

        # Configure policy kwargs
        policy_kwargs = {
            "features_extractor_class": FeatureExtractor,
            "features_extractor_kwargs": {
                "features_dim": features_dim,
                "net_arch": net_arch.get("pi", [64, 64]),
                "activation_fn": get_activation_fn(activation_fn),
            },
            "net_arch": net_arch,
            "activation_fn": get_activation_fn(activation_fn),
        }

        # Create PPO model
        self.model = PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            clip_range_vf=clip_range_vf,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            policy_kwargs=policy_kwargs,
            tensorboard_log=tensorboard_log,
            verbose=verbose,
            seed=seed,
            device=device,
        )

        logger.info(f"Initialized PPO agent on device: {self.model.device}")

    @classmethod
    def from_config(cls, env: gym.Env, config: Config) -> "PPOAgent":
        """
        Create agent from configuration.

        Args:
            env: Gymnasium environment.
            config: Full Config instance.

        Returns:
            Configured PPOAgent.
        """
        ppo_config = config.ppo
        training_config = config.training

        net_arch = {
            "pi": ppo_config.net_arch.pi,
            "vf": ppo_config.net_arch.vf,
        }

        return cls(
            env=env,
            learning_rate=ppo_config.learning_rate,
            n_steps=ppo_config.n_steps,
            batch_size=ppo_config.batch_size,
            n_epochs=ppo_config.n_epochs,
            gamma=ppo_config.gamma,
            gae_lambda=ppo_config.gae_lambda,
            clip_range=ppo_config.clip_range,
            clip_range_vf=ppo_config.clip_range_vf,
            ent_coef=ppo_config.ent_coef,
            vf_coef=ppo_config.vf_coef,
            max_grad_norm=ppo_config.max_grad_norm,
            net_arch=net_arch,
            activation_fn=ppo_config.activation_fn,
            tensorboard_log=training_config.tensorboard_log,
            verbose=training_config.verbose,
            seed=training_config.seed,
            device=training_config.device,
        )

    def learn(
        self,
        total_timesteps: int,
        callback: Any | None = None,
        log_interval: int = 1,
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
    ) -> "PPOAgent":
        """
        Train the agent.

        Args:
            total_timesteps: Total training timesteps.
            callback: Training callback.
            log_interval: Logging interval.
            reset_num_timesteps: Whether to reset timestep counter.
            progress_bar: Whether to show progress bar.

        Returns:
            Self.
        """
        logger.info(f"Starting training for {total_timesteps} timesteps")

        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )

        logger.info("Training completed")
        return self

    def predict(
        self,
        observation: NDArray[np.floating],
        state: Any | None = None,
        episode_start: NDArray[np.bool_] | None = None,
        deterministic: bool = True,
    ) -> tuple[NDArray, Any]:
        """
        Predict action for given observation.

        Args:
            observation: Current observation.
            state: RNN state (if applicable).
            episode_start: Episode start flags.
            deterministic: Whether to use deterministic policy.

        Returns:
            Tuple of (action, state).
        """
        return self.model.predict(
            observation,
            state=state,
            episode_start=episode_start,
            deterministic=deterministic,
        )

    def save(self, path: str | Path) -> None:
        """
        Save the model.

        Args:
            path: Path to save the model.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(path)
        logger.info(f"Saved model to {path}")

    @classmethod
    def load(
        cls,
        path: str | Path,
        env: gym.Env | None = None,
        device: str = "auto",
    ) -> "PPOAgent":
        """
        Load a saved model.

        Args:
            path: Path to the saved model.
            env: Optional environment to set.
            device: Device to load on.

        Returns:
            Loaded PPOAgent.
        """
        path = Path(path)
        model = PPO.load(path, env=env, device=device)

        agent = cls.__new__(cls)
        agent.model = model
        agent.env = env
        agent.device = device
        agent.seed = None

        logger.info(f"Loaded model from {path}")
        return agent

    def set_env(self, env: gym.Env) -> None:
        """Set the environment."""
        self.env = env
        self.model.set_env(env)

    def get_env(self) -> gym.Env | None:
        """Get the current environment."""
        return self.model.get_env()

    @property
    def num_timesteps(self) -> int:
        """Get number of timesteps trained."""
        return self.model.num_timesteps

    @property
    def policy(self) -> ActorCriticPolicy:
        """Get the policy network."""
        return self.model.policy

    def evaluate(
        self,
        env: gym.Env,
        n_episodes: int = 10,
        deterministic: bool = True,
    ) -> dict[str, float]:
        """
        Evaluate the agent on an environment.

        Args:
            env: Evaluation environment.
            n_episodes: Number of evaluation episodes.
            deterministic: Whether to use deterministic policy.

        Returns:
            Dictionary with evaluation metrics.
        """
        episode_rewards = []
        episode_lengths = []

        for _ in range(n_episodes):
            obs, _ = env.reset()
            done = False
            episode_reward = 0.0
            episode_length = 0

            while not done:
                action, _ = self.predict(obs, deterministic=deterministic)
                obs, reward, terminated, truncated, _ = env.step(action)
                episode_reward += reward
                episode_length += 1
                done = terminated or truncated

            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)

        return {
            "mean_reward": float(np.mean(episode_rewards)),
            "std_reward": float(np.std(episode_rewards)),
            "mean_length": float(np.mean(episode_lengths)),
            "n_episodes": n_episodes,
        }
