"""
Vectorized environment utilities.

Provides functions for creating parallel training environments
using SubprocVecEnv for faster training.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np
import pandas as pd
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecEnv,
    VecMonitor,
    VecNormalize,
)

from trading_agent.simulation.trading_env import TradingEnv
from trading_agent.utils.logging import get_logger

if TYPE_CHECKING:
    from trading_agent.utils.config import Config

logger = get_logger(__name__)


def make_env(
    data: pd.DataFrame,
    config: Config,
    seed: int | None = None,
    rank: int = 0,
) -> Callable[[], TradingEnv]:
    """
    Create environment factory function.

    Args:
        data: Preprocessed data DataFrame.
        config: Configuration.
        seed: Random seed.
        rank: Environment rank (for seeding).

    Returns:
        Factory function that creates TradingEnv.
    """

    def _init() -> TradingEnv:
        env = TradingEnv.from_config(data, config)
        if seed is not None:
            env.reset(seed=seed + rank)
        return env

    return _init


def create_vectorized_env(
    data: pd.DataFrame,
    config: Config,
    n_envs: int | None = None,
    use_subproc: bool = True,
    normalize_obs: bool = True,
    normalize_reward: bool = True,
    seed: int | None = None,
) -> VecEnv:
    """
    Create vectorized training environment.

    Args:
        data: Preprocessed data DataFrame.
        config: Configuration.
        n_envs: Number of parallel environments (default from config).
        use_subproc: Whether to use SubprocVecEnv (True) or DummyVecEnv (False).
        normalize_obs: Whether to normalize observations.
        normalize_reward: Whether to normalize rewards.
        seed: Random seed.

    Returns:
        Vectorized environment.
    """
    if n_envs is None:
        n_envs = config.training.n_envs

    if seed is None:
        seed = config.training.seed

    # Create environment factories
    env_fns = [make_env(data, config, seed, rank=i) for i in range(n_envs)]

    # Create vectorized environment
    if use_subproc and n_envs > 1:
        vec_env = SubprocVecEnv(env_fns, start_method="fork")
        logger.info(f"Created SubprocVecEnv with {n_envs} environments")
    else:
        vec_env = DummyVecEnv(env_fns)
        logger.info(f"Created DummyVecEnv with {n_envs} environments")

    # Add monitoring
    vec_env = VecMonitor(vec_env)

    # Add normalization
    if normalize_obs or normalize_reward:
        vec_env = VecNormalize(
            vec_env,
            training=True,
            norm_obs=normalize_obs,
            norm_reward=normalize_reward,
            clip_obs=10.0,
            clip_reward=10.0,
            gamma=config.ppo.gamma,
        )
        logger.debug(
            f"Added VecNormalize: obs={normalize_obs}, reward={normalize_reward}"
        )

    return vec_env


def create_eval_env(
    data: pd.DataFrame,
    config: Config,
    normalize_obs: bool = True,
    training_vec_env: VecNormalize | None = None,
) -> VecEnv:
    """
    Create evaluation environment.

    Args:
        data: Preprocessed data DataFrame.
        config: Configuration.
        normalize_obs: Whether to normalize observations.
        training_vec_env: Training VecNormalize to sync stats from.

    Returns:
        Evaluation environment.
    """
    # Single environment for evaluation
    env_fn = make_env(data, config, seed=config.training.seed)
    eval_env = DummyVecEnv([env_fn])
    eval_env = VecMonitor(eval_env)

    # Add normalization synced with training
    if normalize_obs:
        eval_env = VecNormalize(
            eval_env,
            training=False,  # Don't update stats during eval
            norm_obs=True,
            norm_reward=False,  # Don't normalize reward for true eval
        )

        # Sync normalization stats if training env provided
        if training_vec_env is not None and isinstance(
            training_vec_env, VecNormalize
        ):
            eval_env.obs_rms = training_vec_env.obs_rms
            eval_env.ret_rms = training_vec_env.ret_rms
            logger.debug("Synced normalization stats from training env")

    return eval_env


def get_vec_normalize(env: VecEnv) -> VecNormalize | None:
    """
    Get VecNormalize wrapper from a vectorized environment.

    Args:
        env: Vectorized environment.

    Returns:
        VecNormalize wrapper if present, None otherwise.
    """
    while isinstance(env, VecEnv):
        if isinstance(env, VecNormalize):
            return env
        env = env.venv if hasattr(env, "venv") else None
    return None


def save_vec_normalize(env: VecEnv, path: str) -> None:
    """
    Save VecNormalize statistics.

    Args:
        env: Vectorized environment with VecNormalize.
        path: Path to save statistics.
    """
    vec_normalize = get_vec_normalize(env)
    if vec_normalize is not None:
        vec_normalize.save(path)
        logger.info(f"Saved VecNormalize stats to {path}")
    else:
        logger.warning("No VecNormalize found in environment")


def load_vec_normalize(env: VecEnv, path: str) -> VecEnv:
    """
    Load VecNormalize statistics.

    Args:
        env: Vectorized environment with VecNormalize.
        path: Path to load statistics from.

    Returns:
        Environment with loaded statistics.
    """
    vec_normalize = get_vec_normalize(env)
    if vec_normalize is not None:
        vec_normalize.load(path, env)
        logger.info(f"Loaded VecNormalize stats from {path}")
    else:
        logger.warning("No VecNormalize found in environment")
    return env
