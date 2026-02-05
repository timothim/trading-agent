"""
Custom neural network architectures for the PPO agent.

Implements Actor-Critic networks with configurable feature extractors.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import Tensor

if TYPE_CHECKING:
    import gymnasium as gym


class FeatureExtractor(BaseFeaturesExtractor):
    """
    Custom feature extractor for trading observations.

    Handles 2D observations (window_size, n_features) and produces
    a flat feature vector for the policy and value networks.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        features_dim: int = 64,
        net_arch: list[int] | None = None,
        activation_fn: type[nn.Module] = nn.ReLU,
        flatten_input: bool = True,
    ) -> None:
        """
        Initialize feature extractor.

        Args:
            observation_space: Gymnasium observation space.
            features_dim: Output feature dimension.
            net_arch: Hidden layer sizes.
            activation_fn: Activation function class.
            flatten_input: Whether to flatten 2D input.
        """
        super().__init__(observation_space, features_dim)

        self.flatten_input = flatten_input
        self.net_arch = net_arch or [64, 64]

        # Calculate input dimension
        obs_shape = observation_space.shape
        if flatten_input and len(obs_shape) == 2:
            input_dim = obs_shape[0] * obs_shape[1]
        else:
            input_dim = obs_shape[-1]

        # Build network
        layers: list[nn.Module] = []
        prev_dim = input_dim

        for hidden_dim in self.net_arch:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(activation_fn())
            prev_dim = hidden_dim

        # Final layer to features_dim
        layers.append(nn.Linear(prev_dim, features_dim))
        layers.append(activation_fn())

        self.network = nn.Sequential(*layers)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialize network weights using orthogonal initialization."""
        for module in self.network.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=nn.init.calculate_gain("relu"))
                nn.init.constant_(module.bias, 0.0)

    def forward(self, observations: Tensor) -> Tensor:
        """
        Extract features from observations.

        Args:
            observations: Input tensor of shape (batch, window, features).

        Returns:
            Feature tensor of shape (batch, features_dim).
        """
        if self.flatten_input and observations.dim() == 3:
            # Flatten (batch, window, features) -> (batch, window * features)
            observations = observations.flatten(start_dim=1)

        return self.network(observations)


class ActorCriticNetwork(nn.Module):
    """
    Combined Actor-Critic network for PPO.

    Shared feature extractor with separate policy (actor) and value (critic) heads.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        action_space: gym.spaces.Space,
        features_dim: int = 64,
        net_arch: dict[str, list[int]] | None = None,
        activation_fn: type[nn.Module] = nn.ReLU,
    ) -> None:
        """
        Initialize Actor-Critic network.

        Args:
            observation_space: Observation space.
            action_space: Action space.
            features_dim: Feature extractor output dimension.
            net_arch: Architecture for policy ("pi") and value ("vf") networks.
            activation_fn: Activation function.
        """
        super().__init__()

        net_arch = net_arch or {"pi": [64, 64], "vf": [64, 64]}

        # Feature extractor
        self.feature_extractor = FeatureExtractor(
            observation_space,
            features_dim=features_dim,
            activation_fn=activation_fn,
        )

        # Policy network (Actor)
        policy_layers: list[nn.Module] = []
        prev_dim = features_dim

        for hidden_dim in net_arch.get("pi", [64, 64]):
            policy_layers.append(nn.Linear(prev_dim, hidden_dim))
            policy_layers.append(activation_fn())
            prev_dim = hidden_dim

        self.policy_net = nn.Sequential(*policy_layers)
        self.policy_dim = prev_dim

        # Value network (Critic)
        value_layers: list[nn.Module] = []
        prev_dim = features_dim

        for hidden_dim in net_arch.get("vf", [64, 64]):
            value_layers.append(nn.Linear(prev_dim, hidden_dim))
            value_layers.append(activation_fn())
            prev_dim = hidden_dim

        value_layers.append(nn.Linear(prev_dim, 1))
        self.value_net = nn.Sequential(*value_layers)

        # Action head (depends on action space)
        if hasattr(action_space, "n"):
            # Discrete action space
            self.action_net = nn.Linear(self.policy_dim, action_space.n)
            self.is_discrete = True
        else:
            # Continuous action space
            action_dim = action_space.shape[0]
            self.action_net = nn.Linear(self.policy_dim, action_dim)
            self.log_std = nn.Parameter(torch.zeros(action_dim))
            self.is_discrete = False

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=0.01)
                nn.init.constant_(module.bias, 0.0)

    def forward(self, observations: Tensor) -> tuple[Tensor, Tensor]:
        """
        Forward pass through the network.

        Args:
            observations: Input observations.

        Returns:
            Tuple of (action_logits/mean, value).
        """
        features = self.feature_extractor(observations)

        # Policy head
        policy_features = self.policy_net(features)
        action_output = self.action_net(policy_features)

        # Value head
        value = self.value_net(features)

        return action_output, value

    def get_action_distribution(self, observations: Tensor) -> torch.distributions.Distribution:
        """
        Get action distribution from observations.

        Args:
            observations: Input observations.

        Returns:
            Action distribution.
        """
        features = self.feature_extractor(observations)
        policy_features = self.policy_net(features)
        action_output = self.action_net(policy_features)

        if self.is_discrete:
            return torch.distributions.Categorical(logits=action_output)
        else:
            return torch.distributions.Normal(action_output, self.log_std.exp())

    def evaluate_actions(
        self,
        observations: Tensor,
        actions: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """
        Evaluate actions for PPO update.

        Args:
            observations: Batch of observations.
            actions: Batch of actions.

        Returns:
            Tuple of (log_prob, value, entropy).
        """
        features = self.feature_extractor(observations)

        # Policy
        policy_features = self.policy_net(features)
        action_output = self.action_net(policy_features)

        if self.is_discrete:
            distribution = torch.distributions.Categorical(logits=action_output)
            log_prob = distribution.log_prob(actions)
        else:
            distribution = torch.distributions.Normal(action_output, self.log_std.exp())
            log_prob = distribution.log_prob(actions).sum(dim=-1)

        entropy = distribution.entropy()
        if not self.is_discrete:
            entropy = entropy.sum(dim=-1)

        # Value
        value = self.value_net(features).squeeze(-1)

        return log_prob, value, entropy


def get_activation_fn(name: str) -> type[nn.Module]:
    """Get activation function by name."""
    activations = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "leaky_relu": nn.LeakyReLU,
        "elu": nn.ELU,
        "gelu": nn.GELU,
        "silu": nn.SiLU,
    }
    return activations.get(name.lower(), nn.ReLU)
