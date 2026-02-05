#!/usr/bin/env python3
"""
Evaluation script for trained models.

Usage:
    python scripts/evaluate.py --model models/best_model --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from trading_agent.model.agent import PPOAgent
from trading_agent.utils.config import load_config
from trading_agent.utils.logging import setup_logging, get_logger


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate trained PPO agent",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to saved model",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file",
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of evaluation episodes",
    )

    parser.add_argument(
        "--deterministic",
        action="store_true",
        default=True,
        help="Use deterministic policy",
    )

    parser.add_argument(
        "--render",
        action="store_true",
        help="Render environment",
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
    config = load_config(args.config)

    # Setup logging
    log_level = ["WARNING", "INFO", "DEBUG"][min(args.verbose, 2)]
    config.logging.level = log_level
    setup_logging(config.logging)

    logger = get_logger(__name__)
    logger.info(f"Evaluating model: {args.model}")

    try:
        # Load model
        model = PPOAgent.load(args.model)

        # Create evaluation environment
        from trading_agent.data.fetcher import CCXTFetcher
        from trading_agent.preprocessing.pipeline import PreprocessingPipeline
        from trading_agent.simulation.trading_env import TradingEnv

        # Load data
        fetcher = CCXTFetcher.from_config(config.data)
        data = fetcher.fetch_ohlcv(
            symbol=config.data.symbol,
            timeframe=config.data.timeframe,
            start_date=config.data.start_date,
            end_date=config.data.end_date,
        )

        # Preprocess
        preprocessor = PreprocessingPipeline.from_config(config.preprocessing)
        processed_data = preprocessor.fit_transform(data)

        # Split - use test portion
        test_start = int(len(processed_data) * (1 - config.evaluation.test_ratio))
        test_data = processed_data.iloc[test_start:].reset_index(drop=True)

        # Create environment
        env = TradingEnv.from_config(test_data, config)
        env.random_start = False

        # Evaluate
        results = model.evaluate(
            env,
            n_episodes=args.episodes,
            deterministic=args.deterministic,
        )

        logger.info("Evaluation Results:")
        logger.info(f"  Mean Reward: {results['mean_reward']:.2f}")
        logger.info(f"  Std Reward: {results['std_reward']:.2f}")
        logger.info(f"  Mean Length: {results['mean_length']:.0f}")

        # Get detailed metrics from last episode
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=args.deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if args.render:
                env.render()

        metrics = env.get_metrics()
        logger.info("\nPerformance Metrics:")
        for key, value in metrics.items():
            if isinstance(value, float):
                logger.info(f"  {key}: {value:.4f}")
            else:
                logger.info(f"  {key}: {value}")

    except Exception as e:
        logger.error(f"Evaluation failed: {e}", exc_info=True)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
