"""
MLflow integration utilities.

Provides helper functions for experiment tracking, model registry,
and artifact management.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generator

from trading_agent.utils.logging import get_logger

if TYPE_CHECKING:
    from trading_agent.utils.config import Config, MLflowConfig

logger = get_logger(__name__)


# Check MLflow availability
try:
    import mlflow
    from mlflow.tracking import MlflowClient

    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    logger.warning("MLflow not installed. Install with: pip install mlflow")


def check_mlflow() -> bool:
    """Check if MLflow is available."""
    return MLFLOW_AVAILABLE


def setup_mlflow(config: MLflowConfig) -> None:
    """
    Set up MLflow tracking.

    Args:
        config: MLflow configuration.
    """
    if not MLFLOW_AVAILABLE:
        logger.warning("MLflow not available, skipping setup")
        return

    mlflow.set_tracking_uri(config.tracking_uri)
    mlflow.set_experiment(config.experiment_name)

    logger.info(
        f"MLflow configured: uri={config.tracking_uri}, "
        f"experiment={config.experiment_name}"
    )


@contextmanager
def mlflow_run(
    run_name: str | None = None,
    config: Config | None = None,
    nested: bool = False,
) -> Generator[Any, None, None]:
    """
    Context manager for MLflow run.

    Args:
        run_name: Optional run name.
        config: Optional configuration to log.
        nested: Whether this is a nested run.

    Yields:
        MLflow run object.
    """
    if not MLFLOW_AVAILABLE:
        yield None
        return

    with mlflow.start_run(run_name=run_name, nested=nested) as run:
        if config is not None:
            log_config(config)
        yield run


def log_config(config: Config) -> None:
    """
    Log configuration to MLflow.

    Args:
        config: Configuration to log.
    """
    if not MLFLOW_AVAILABLE:
        return

    # Log key parameters (flatten nested config)
    params = {
        # Data
        "data.symbol": config.data.symbol,
        "data.timeframe": config.data.timeframe,
        # Environment
        "env.window_size": config.environment.window_size,
        "env.action_space": config.environment.action_space_type.value,
        # PPO
        "ppo.learning_rate": config.ppo.learning_rate,
        "ppo.n_steps": config.ppo.n_steps,
        "ppo.batch_size": config.ppo.batch_size,
        "ppo.n_epochs": config.ppo.n_epochs,
        "ppo.gamma": config.ppo.gamma,
        "ppo.gae_lambda": config.ppo.gae_lambda,
        "ppo.clip_range": config.ppo.clip_range,
        "ppo.ent_coef": config.ppo.ent_coef,
        # Training
        "training.n_envs": config.training.n_envs,
        "training.total_timesteps": config.training.total_timesteps,
        # Reward
        "reward.type": config.reward.type.value,
        "reward.risk_aversion": config.reward.risk_aversion,
    }

    mlflow.log_params(params)

    # Log full config as artifact
    config_dict = config.model_dump()
    mlflow.log_dict(config_dict, "config.json")


def log_metrics(metrics: dict[str, float], step: int | None = None) -> None:
    """
    Log metrics to MLflow.

    Args:
        metrics: Dictionary of metric name -> value.
        step: Optional step number.
    """
    if not MLFLOW_AVAILABLE:
        return

    for name, value in metrics.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            mlflow.log_metric(name, value, step=step)


def log_model(
    model_path: str | Path,
    artifact_path: str = "model",
    registered_name: str | None = None,
) -> None:
    """
    Log model to MLflow.

    Args:
        model_path: Path to saved model.
        artifact_path: Artifact path in MLflow.
        registered_name: Optional name for model registry.
    """
    if not MLFLOW_AVAILABLE:
        return

    model_path = Path(model_path)

    if model_path.is_dir():
        mlflow.log_artifacts(str(model_path), artifact_path)
    else:
        mlflow.log_artifact(str(model_path), artifact_path)

    if registered_name is not None:
        # Register model
        run_id = mlflow.active_run().info.run_id
        model_uri = f"runs:/{run_id}/{artifact_path}"
        mlflow.register_model(model_uri, registered_name)
        logger.info(f"Registered model as: {registered_name}")


def log_artifact(path: str | Path, artifact_path: str | None = None) -> None:
    """
    Log artifact to MLflow.

    Args:
        path: Path to artifact file or directory.
        artifact_path: Optional artifact path in MLflow.
    """
    if not MLFLOW_AVAILABLE:
        return

    path = Path(path)

    if path.is_dir():
        mlflow.log_artifacts(str(path), artifact_path)
    else:
        mlflow.log_artifact(str(path), artifact_path)


def log_figure(figure: Any, filename: str) -> None:
    """
    Log matplotlib/plotly figure to MLflow.

    Args:
        figure: Figure object.
        filename: Filename for the figure.
    """
    if not MLFLOW_AVAILABLE:
        return

    mlflow.log_figure(figure, filename)


def get_best_model_uri(
    experiment_name: str,
    metric: str = "mean_reward",
    ascending: bool = False,
) -> str | None:
    """
    Get URI of best model from experiment.

    Args:
        experiment_name: Experiment name.
        metric: Metric to sort by.
        ascending: Sort ascending (False = highest first).

    Returns:
        Model URI or None if not found.
    """
    if not MLFLOW_AVAILABLE:
        return None

    client = MlflowClient()

    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        return None

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=[f"metrics.{metric} {'ASC' if ascending else 'DESC'}"],
        max_results=1,
    )

    if not runs:
        return None

    run = runs[0]
    return f"runs:/{run.info.run_id}/model"


def load_model_from_registry(
    model_name: str,
    stage: str = "Production",
) -> Any:
    """
    Load model from MLflow registry.

    Args:
        model_name: Registered model name.
        stage: Model stage (Production, Staging, etc.).

    Returns:
        Loaded model.
    """
    if not MLFLOW_AVAILABLE:
        raise RuntimeError("MLflow not available")

    model_uri = f"models:/{model_name}/{stage}"
    return mlflow.pyfunc.load_model(model_uri)


def transition_model_stage(
    model_name: str,
    version: int,
    stage: str,
    archive_existing: bool = True,
) -> None:
    """
    Transition model version to a new stage.

    Args:
        model_name: Registered model name.
        version: Model version number.
        stage: Target stage.
        archive_existing: Whether to archive existing models in that stage.
    """
    if not MLFLOW_AVAILABLE:
        return

    client = MlflowClient()

    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage=stage,
        archive_existing_versions=archive_existing,
    )

    logger.info(f"Transitioned {model_name} v{version} to {stage}")
