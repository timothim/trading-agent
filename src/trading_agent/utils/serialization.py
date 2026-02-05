"""
Model serialization utilities.

Provides functions for saving and loading models with their
associated preprocessing pipelines and configurations.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Any

from trading_agent.utils.logging import get_logger

if TYPE_CHECKING:
    from stable_baselines3 import PPO

    from trading_agent.preprocessing.pipeline import PreprocessingPipeline
    from trading_agent.utils.config import Config


logger = get_logger(__name__)


def save_model(
    model: PPO,
    path: str | Path,
    config: Config | None = None,
    preprocessor: PreprocessingPipeline | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """
    Save a trained model with optional config and preprocessor.

    Creates a directory structure:
        path/
        ├── model.zip           # Stable-Baselines3 model
        ├── config.json         # Configuration
        ├── preprocessor.pkl    # Fitted preprocessor
        └── metadata.json       # Additional metadata

    Args:
        model: Trained PPO model.
        path: Directory path to save the model.
        config: Optional configuration to save.
        preprocessor: Optional fitted preprocessing pipeline.
        metadata: Optional additional metadata.

    Returns:
        Path to the saved model directory.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    # Save the model
    model_path = path / "model.zip"
    model.save(model_path)
    logger.info(f"Saved model to {model_path}")

    # Save configuration
    if config is not None:
        config_path = path / "config.json"
        with open(config_path, "w") as f:
            json.dump(config.model_dump(), f, indent=2, default=str)
        logger.info(f"Saved config to {config_path}")

    # Save preprocessor
    if preprocessor is not None:
        preprocessor_path = path / "preprocessor.pkl"
        with open(preprocessor_path, "wb") as f:
            pickle.dump(preprocessor, f)
        logger.info(f"Saved preprocessor to {preprocessor_path}")

    # Save metadata
    if metadata is not None:
        metadata_path = path / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2, default=str)
        logger.info(f"Saved metadata to {metadata_path}")

    return path


def load_model(
    path: str | Path,
    device: str = "auto",
) -> tuple[PPO, Config | None, PreprocessingPipeline | None, dict[str, Any] | None]:
    """
    Load a saved model with its config and preprocessor.

    Args:
        path: Path to the model directory or model.zip file.
        device: Device to load the model on.

    Returns:
        Tuple of (model, config, preprocessor, metadata).
        Any component may be None if not found.
    """
    from stable_baselines3 import PPO

    from trading_agent.utils.config import Config

    path = Path(path)

    # Handle direct .zip path
    if path.suffix == ".zip":
        model = PPO.load(path, device=device)
        return model, None, None, None

    # Handle directory path
    model_path = path / "model.zip"
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = PPO.load(model_path, device=device)
    logger.info(f"Loaded model from {model_path}")

    # Load configuration
    config = None
    config_path = path / "config.json"
    if config_path.exists():
        with open(config_path) as f:
            config_dict = json.load(f)
            config = Config(**config_dict)
        logger.info(f"Loaded config from {config_path}")

    # Load preprocessor
    preprocessor = None
    preprocessor_path = path / "preprocessor.pkl"
    if preprocessor_path.exists():
        with open(preprocessor_path, "rb") as f:
            preprocessor = pickle.load(f)
        logger.info(f"Loaded preprocessor from {preprocessor_path}")

    # Load metadata
    metadata = None
    metadata_path = path / "metadata.json"
    if metadata_path.exists():
        with open(metadata_path) as f:
            metadata = json.load(f)
        logger.info(f"Loaded metadata from {metadata_path}")

    return model, config, preprocessor, metadata


def get_model_info(path: str | Path) -> dict[str, Any]:
    """
    Get information about a saved model without loading it.

    Args:
        path: Path to the model directory.

    Returns:
        Dictionary with model information.
    """
    path = Path(path)

    info: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
        "has_model": False,
        "has_config": False,
        "has_preprocessor": False,
        "has_metadata": False,
    }

    if not path.exists():
        return info

    if path.suffix == ".zip":
        info["has_model"] = True
        info["model_size_mb"] = path.stat().st_size / (1024 * 1024)
        return info

    model_path = path / "model.zip"
    if model_path.exists():
        info["has_model"] = True
        info["model_size_mb"] = model_path.stat().st_size / (1024 * 1024)

    info["has_config"] = (path / "config.json").exists()
    info["has_preprocessor"] = (path / "preprocessor.pkl").exists()
    info["has_metadata"] = (path / "metadata.json").exists()

    if info["has_metadata"]:
        with open(path / "metadata.json") as f:
            info["metadata"] = json.load(f)

    return info
