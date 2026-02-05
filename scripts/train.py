#!/usr/bin/env python3
"""
Training script for PPO trading agent.

Usage:
    python scripts/train.py --config configs/training.yaml
    python scripts/train.py --config configs/training.yaml --hpo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from trading_agent.training.trainer import Trainer
from trading_agent.training.hyperopt import run_hyperopt
from trading_agent.utils.config import load_config
from trading_agent.utils.logging import setup_logging, get_logger


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train PPO trading agent",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file",
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Override total timesteps from config",
    )

    parser.add_argument(
        "--hpo",
        action="store_true",
        help="Run hyperparameter optimization",
    )

    parser.add_argument(
        "--hpo-trials",
        type=int,
        default=100,
        help="Number of HPO trials",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override random seed",
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["auto", "cpu", "cuda", "mps"],
        help="Override device",
    )

    parser.add_argument(
        "--verbose",
        "-v",
        action="count",
        default=0,
        help="Increase verbosity",
    )

    return parser.parse_args()


def main() -> int:
    """Main entry point."""
    args = parse_args()

    # Load configuration
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        return 1

    config = load_config(config_path)

    # Override config with CLI arguments
    if args.timesteps is not None:
        config.training.total_timesteps = args.timesteps

    if args.seed is not None:
        config.training.seed = args.seed

    if args.device is not None:
        config.training.device = args.device

    # Setup logging
    log_level = ["WARNING", "INFO", "DEBUG"][min(args.verbose, 2)]
    config.logging.level = log_level
    setup_logging(config.logging)

    logger = get_logger(__name__)
    logger.info(f"Configuration loaded from {config_path}")

    try:
        if args.hpo:
            # Run hyperparameter optimization
            logger.info(f"Starting hyperparameter optimization with {args.hpo_trials} trials")
            study = run_hyperopt(
                config_path=config_path,
                n_trials=args.hpo_trials,
            )

            logger.info(f"Best trial: {study.best_trial.number}")
            logger.info(f"Best value: {study.best_value:.4f}")
            logger.info(f"Best params: {study.best_params}")

        else:
            # Run training
            trainer = Trainer(config)
            results = trainer.train(
                total_timesteps=args.timesteps,
                progress_bar=True,
            )

            logger.info("Training completed!")
            logger.info(f"Results: {results}")

    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        return 130

    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
