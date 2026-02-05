#!/usr/bin/env python3
"""
Backtesting script for trained models.

Usage:
    python scripts/backtest.py --model models/best_model --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from trading_agent.model.agent import PPOAgent
from trading_agent.evaluation.backtester import WalkForwardBacktester
from trading_agent.evaluation.visualization import PerformanceVisualizer
from trading_agent.utils.config import load_config
from trading_agent.utils.logging import setup_logging, get_logger


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Backtest trained PPO agent",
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
        "--start",
        type=str,
        default=None,
        help="Override start date (YYYY-MM-DD)",
    )

    parser.add_argument(
        "--end",
        type=str,
        default=None,
        help="Override end date (YYYY-MM-DD)",
    )

    parser.add_argument(
        "--walk-forward",
        action="store_true",
        help="Run walk-forward validation",
    )

    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Number of walk-forward folds",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="logs/backtest",
        help="Output directory for plots",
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

    # Override dates if provided
    if args.start:
        config.data.start_date = args.start
    if args.end:
        config.data.end_date = args.end

    # Setup logging
    log_level = ["WARNING", "INFO", "DEBUG"][min(args.verbose, 2)]
    config.logging.level = log_level
    setup_logging(config.logging)

    logger = get_logger(__name__)
    logger.info(f"Backtesting model: {args.model}")

    try:
        # Load model
        model = PPOAgent.load(args.model)

        # Load and preprocess data
        from trading_agent.data.fetcher import CCXTFetcher
        from trading_agent.preprocessing.pipeline import PreprocessingPipeline

        fetcher = CCXTFetcher.from_config(config.data)
        data = fetcher.fetch_ohlcv(
            symbol=config.data.symbol,
            timeframe=config.data.timeframe,
            start_date=config.data.start_date,
            end_date=config.data.end_date,
        )

        preprocessor = PreprocessingPipeline.from_config(config.preprocessing)
        processed_data = preprocessor.fit_transform(data)

        logger.info(f"Data: {len(processed_data)} samples")

        # Create backtester
        backtester = WalkForwardBacktester(
            model=model,
            data=processed_data,
            config=config,
        )

        # Create visualizer
        output_dir = Path(args.output)
        visualizer = PerformanceVisualizer(save_dir=output_dir)

        if args.walk_forward:
            # Walk-forward validation
            logger.info(f"Running walk-forward validation with {args.folds} folds")
            wf_result = backtester.run_walk_forward(n_folds=args.folds)

            print("\n" + wf_result.summary())

            # Plot results
            visualizer.plot_walk_forward_results(
                wf_result,
                save_name="walk_forward_results.png",
            )

        else:
            # Single backtest
            logger.info("Running single backtest")
            result = backtester.run_backtest()

            print("\n" + result.metrics.summary())

            # Compare with benchmarks
            comparison = backtester.compare_with_benchmark(result)
            print("\nBenchmark Comparison:")
            for key, value in comparison.items():
                print(f"  {key}: {value*100:.2f}%")

            # Generate plots
            visualizer.create_full_report(result)

        logger.info(f"Results saved to {output_dir}")

    except Exception as e:
        logger.error(f"Backtest failed: {e}", exc_info=True)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
