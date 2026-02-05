#!/usr/bin/env python3
"""
Live trading script.

Usage:
    python scripts/live.py --config configs/inference.yaml
    python scripts/live.py --config configs/inference.yaml --paper
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from trading_agent.deployment.live_trader import LiveTrader
from trading_agent.utils.config import load_config
from trading_agent.utils.logging import setup_logging, get_logger


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run live trading with trained agent",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/inference.yaml",
        help="Path to configuration file",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override model path",
    )

    parser.add_argument(
        "--paper",
        action="store_true",
        default=True,
        help="Enable paper trading mode (default: True)",
    )

    parser.add_argument(
        "--live",
        action="store_true",
        help="Enable LIVE trading (use with caution!)",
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

    # Override model path if provided
    if args.model:
        config.deployment.model_path = args.model

    # Set paper trading mode
    if args.live:
        config.deployment.paper_trading = False
        print("\n" + "=" * 60)
        print("WARNING: LIVE TRADING MODE ENABLED!")
        print("Real money will be used for trades.")
        print("=" * 60 + "\n")

        response = input("Are you sure you want to continue? (yes/no): ")
        if response.lower() != "yes":
            print("Aborted.")
            return 0
    else:
        config.deployment.paper_trading = True

    # Setup logging
    log_level = ["WARNING", "INFO", "DEBUG"][min(args.verbose, 2)]
    config.logging.level = log_level
    setup_logging(config.logging)

    logger = get_logger(__name__)

    mode = "PAPER" if config.deployment.paper_trading else "LIVE"
    logger.info(f"Starting {mode} trading...")

    try:
        trader = LiveTrader.from_config(config)
        trader.start()

    except KeyboardInterrupt:
        logger.info("Trading stopped by user")
        return 130

    except Exception as e:
        logger.error(f"Trading failed: {e}", exc_info=True)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
