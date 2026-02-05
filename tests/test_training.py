"""
Tests for training module.
"""

import numpy as np
import pytest

from trading_agent.model.agent import PPOAgent
from trading_agent.model.networks import FeatureExtractor, ActorCriticNetwork
from trading_agent.simulation.trading_env import TradingEnv


class TestFeatureExtractor:
    """Tests for FeatureExtractor."""

    def test_output_shape(self, preprocessed_data, small_config) -> None:
        """Test feature extractor output shape."""
        import torch
        import gymnasium as gym

        # Create observation space
        window_size = small_config.environment.window_size
        n_features = 10  # Approximate
        obs_space = gym.spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(window_size, n_features),
            dtype=np.float32,
        )

        extractor = FeatureExtractor(
            observation_space=obs_space,
            features_dim=64,
        )

        # Test forward pass
        batch_size = 4
        obs = torch.randn(batch_size, window_size, n_features)
        output = extractor(obs)

        assert output.shape == (batch_size, 64)


class TestPPOAgent:
    """Tests for PPOAgent."""

    def test_initialization(self, preprocessed_data, small_config) -> None:
        """Test agent initialization."""
        env = TradingEnv.from_config(preprocessed_data, small_config)
        agent = PPOAgent.from_config(env, small_config)

        assert agent.model is not None

    def test_predict(self, preprocessed_data, small_config) -> None:
        """Test action prediction."""
        env = TradingEnv.from_config(preprocessed_data, small_config)
        agent = PPOAgent.from_config(env, small_config)

        obs, _ = env.reset()
        action, _ = agent.predict(obs, deterministic=True)

        assert action is not None
        assert env.action_space.contains(action)

    @pytest.mark.slow
    def test_learn_short(self, preprocessed_data, small_config) -> None:
        """Test short training run."""
        from trading_agent.training.vectorized import create_vectorized_env

        # Create vectorized environment
        vec_env = create_vectorized_env(
            preprocessed_data,
            small_config,
            n_envs=2,
            use_subproc=False,
        )

        agent = PPOAgent.from_config(vec_env, small_config)

        # Short training
        initial_timesteps = agent.num_timesteps
        agent.learn(total_timesteps=500)

        assert agent.num_timesteps > initial_timesteps

        vec_env.close()

    def test_save_load(self, preprocessed_data, small_config, tmp_path) -> None:
        """Test model save/load."""
        env = TradingEnv.from_config(preprocessed_data, small_config)
        agent = PPOAgent.from_config(env, small_config)

        # Get initial prediction
        obs, _ = env.reset()
        action1, _ = agent.predict(obs, deterministic=True)

        # Save
        save_path = tmp_path / "model.zip"
        agent.save(save_path)

        # Load
        loaded_agent = PPOAgent.load(save_path, env=env)
        action2, _ = loaded_agent.predict(obs, deterministic=True)

        # Predictions should be identical
        np.testing.assert_array_equal(action1, action2)


class TestVectorizedEnv:
    """Tests for vectorized environments."""

    def test_dummy_vec_env(self, preprocessed_data, small_config) -> None:
        """Test DummyVecEnv creation."""
        from trading_agent.training.vectorized import create_vectorized_env

        vec_env = create_vectorized_env(
            preprocessed_data,
            small_config,
            n_envs=2,
            use_subproc=False,
            normalize_obs=False,
            normalize_reward=False,
        )

        assert vec_env.num_envs == 2

        # Test reset
        obs = vec_env.reset()
        assert obs.shape[0] == 2

        vec_env.close()

    def test_subproc_vec_env(self, preprocessed_data, small_config) -> None:
        """Test SubprocVecEnv creation."""
        from trading_agent.training.vectorized import create_vectorized_env

        vec_env = create_vectorized_env(
            preprocessed_data,
            small_config,
            n_envs=2,
            use_subproc=True,
            normalize_obs=False,
            normalize_reward=False,
        )

        assert vec_env.num_envs == 2

        # Test step
        obs = vec_env.reset()
        actions = [0, 0]
        obs, rewards, dones, infos = vec_env.step(actions)

        assert obs.shape[0] == 2
        assert len(rewards) == 2

        vec_env.close()

    def test_vec_normalize(self, preprocessed_data, small_config) -> None:
        """Test VecNormalize wrapper."""
        from trading_agent.training.vectorized import (
            create_vectorized_env,
            get_vec_normalize,
        )

        vec_env = create_vectorized_env(
            preprocessed_data,
            small_config,
            n_envs=2,
            use_subproc=False,
            normalize_obs=True,
            normalize_reward=True,
        )

        vec_normalize = get_vec_normalize(vec_env)
        assert vec_normalize is not None

        vec_env.close()
