"""
Inference engine for model serving.

Provides lightweight prediction service for live trading.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from trading_agent.model.agent import PPOAgent
from trading_agent.preprocessing.pipeline import PreprocessingPipeline
from trading_agent.utils.logging import get_logger
from trading_agent.utils.serialization import load_model

if TYPE_CHECKING:
    from trading_agent.utils.config import Config

logger = get_logger(__name__)


class InferenceEngine:
    """
    Lightweight inference engine for predictions.

    Handles model loading, preprocessing, and action prediction
    with minimal overhead for real-time usage.
    """

    def __init__(
        self,
        model_path: str | Path,
        config: Config | None = None,
        preprocessor: PreprocessingPipeline | None = None,
        device: str = "cpu",
        deterministic: bool = True,
    ) -> None:
        """
        Initialize inference engine.

        Args:
            model_path: Path to saved model.
            config: Optional configuration.
            preprocessor: Optional fitted preprocessor.
            device: Inference device.
            deterministic: Use deterministic predictions.
        """
        self.model_path = Path(model_path)
        self.device = device
        self.deterministic = deterministic

        # Load model and components
        model, loaded_config, loaded_preprocessor, metadata = load_model(
            model_path, device=device
        )

        self.model = model
        self.config = config or loaded_config
        self.preprocessor = preprocessor or loaded_preprocessor
        self.metadata = metadata or {}

        # State for maintaining observation window
        self._history: list[dict[str, float]] = []
        self._window_size = (
            self.config.environment.window_size if self.config else 30
        )

        logger.info(f"Initialized inference engine from {model_path}")

    def predict(
        self,
        observation: NDArray[np.floating],
        deterministic: bool | None = None,
    ) -> tuple[int | float, float]:
        """
        Get action prediction for observation.

        Args:
            observation: Observation array of shape (window, features).
            deterministic: Override deterministic setting.

        Returns:
            Tuple of (action, action_value).
        """
        if deterministic is None:
            deterministic = self.deterministic

        # Ensure correct shape
        if observation.ndim == 2:
            observation = observation[np.newaxis, ...]  # Add batch dim

        action, _ = self.model.predict(observation, deterministic=deterministic)

        # Get action value (for logging)
        if hasattr(action, "item"):
            action_value = float(action.item())
        else:
            action_value = float(action)

        return action, action_value

    def predict_from_ohlcv(
        self,
        ohlcv_data: pd.DataFrame,
        deterministic: bool | None = None,
    ) -> tuple[int | float, dict[str, Any]]:
        """
        Get prediction from raw OHLCV data.

        Args:
            ohlcv_data: DataFrame with OHLCV columns.
            deterministic: Override deterministic setting.

        Returns:
            Tuple of (action, info_dict).
        """
        # Preprocess
        if self.preprocessor is not None:
            processed = self.preprocessor.transform(ohlcv_data)
        else:
            processed = ohlcv_data

        # Get features
        features = self._get_feature_columns(processed)
        observation = processed[features].values[-self._window_size:]

        # Predict
        action, action_value = self.predict(observation, deterministic)

        # Action interpretation
        action_meaning = self._get_action_meaning(action)

        return action, {
            "action_value": action_value,
            "action_meaning": action_meaning,
            "window_size": self._window_size,
        }

    def update_history(self, candle: dict[str, float]) -> None:
        """
        Update internal history with new candle.

        Args:
            candle: Dictionary with OHLCV values.
        """
        self._history.append(candle)

        # Maintain window size
        if len(self._history) > self._window_size * 2:
            self._history = self._history[-self._window_size * 2:]

    def predict_from_history(
        self,
        deterministic: bool | None = None,
    ) -> tuple[int | float, dict[str, Any]] | None:
        """
        Get prediction using internal history.

        Args:
            deterministic: Override deterministic setting.

        Returns:
            Tuple of (action, info_dict) or None if insufficient history.
        """
        if len(self._history) < self._window_size:
            logger.warning(
                f"Insufficient history: {len(self._history)}/{self._window_size}"
            )
            return None

        # Convert to DataFrame
        df = pd.DataFrame(self._history[-self._window_size * 2:])

        return self.predict_from_ohlcv(df, deterministic)

    def _get_feature_columns(self, df: pd.DataFrame) -> list[str]:
        """Get feature columns from dataframe."""
        if self.config is not None:
            return [f for f in self.config.environment.features if f in df.columns]

        # Default: all numeric except timestamp
        numeric = df.select_dtypes(include=[np.number]).columns.tolist()
        return [c for c in numeric if c != "timestamp"]

    def _get_action_meaning(self, action: int | float) -> str:
        """Get human-readable action meaning."""
        if isinstance(action, (int, np.integer)):
            meanings = {0: "HOLD", 1: "BUY", 2: "SELL"}
            return meanings.get(int(action), "UNKNOWN")
        else:
            # Continuous action
            action = float(action)
            if action > 0.1:
                return f"LONG {action*100:.0f}%"
            elif action < -0.1:
                return f"SHORT {abs(action)*100:.0f}%"
            else:
                return "FLAT"

    def reset(self) -> None:
        """Reset internal state."""
        self._history.clear()

    @property
    def is_ready(self) -> bool:
        """Check if engine has enough history for prediction."""
        return len(self._history) >= self._window_size


def create_inference_engine(
    model_path: str | Path,
    device: str = "cpu",
) -> InferenceEngine:
    """
    Create inference engine from model path.

    Args:
        model_path: Path to saved model.
        device: Inference device.

    Returns:
        Configured InferenceEngine.
    """
    return InferenceEngine(model_path=model_path, device=device)
