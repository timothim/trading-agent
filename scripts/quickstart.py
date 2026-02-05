#!/usr/bin/env python3
"""
Quick Start Script for Trading Agent.

This script helps new users get started quickly by:
1. Checking dependencies
2. Generating sample data
3. Running a quick training demo
4. Launching the dashboard

Usage:
    python scripts/quickstart.py
    python scripts/quickstart.py --demo
    python scripts/quickstart.py --dashboard
"""

import argparse
import subprocess
import sys
from pathlib import Path

# Colors for terminal output
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'


def print_header(text: str) -> None:
    """Print colored header."""
    print(f"\n{Colors.HEADER}{Colors.BOLD}{'='*60}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}  {text}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{'='*60}{Colors.ENDC}\n")


def print_step(step: int, text: str) -> None:
    """Print step indicator."""
    print(f"{Colors.CYAN}[{step}]{Colors.ENDC} {text}")


def print_success(text: str) -> None:
    """Print success message."""
    print(f"{Colors.GREEN}✓ {text}{Colors.ENDC}")


def print_error(text: str) -> None:
    """Print error message."""
    print(f"{Colors.FAIL}✗ {text}{Colors.ENDC}")


def print_info(text: str) -> None:
    """Print info message."""
    print(f"{Colors.BLUE}ℹ {text}{Colors.ENDC}")


def check_dependencies() -> bool:
    """Check if required packages are installed."""
    print_step(1, "Checking dependencies...")

    required = [
        "torch",
        "stable_baselines3",
        "gymnasium",
        "pandas",
        "numpy",
        "streamlit",
        "plotly",
    ]

    missing = []
    for package in required:
        try:
            __import__(package)
            print_success(f"{package} installed")
        except ImportError:
            print_error(f"{package} NOT installed")
            missing.append(package)

    if missing:
        print_info(f"\nMissing packages: {', '.join(missing)}")
        print_info("Run: pip install -e . to install all dependencies")
        return False

    return True


def generate_sample_data() -> None:
    """Generate sample data for testing."""
    print_step(2, "Generating sample data...")

    import numpy as np
    import pandas as pd

    np.random.seed(42)
    n_samples = 5000

    # Generate realistic price data
    returns = np.random.randn(n_samples) * 0.02
    prices = 40000 * np.exp(np.cumsum(returns))

    data = pd.DataFrame({
        "timestamp": pd.date_range("2023-01-01", periods=n_samples, freq="1h"),
        "open": prices * (1 + np.random.randn(n_samples) * 0.002),
        "high": prices * (1 + np.abs(np.random.randn(n_samples)) * 0.01),
        "low": prices * (1 - np.abs(np.random.randn(n_samples)) * 0.01),
        "close": prices,
        "volume": np.random.randint(100, 10000, n_samples).astype(float),
    })

    # Fix OHLC consistency
    data["high"] = data[["open", "high", "close"]].max(axis=1)
    data["low"] = data[["open", "low", "close"]].min(axis=1)

    # Save
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)
    data.to_parquet(output_dir / "sample_btc_usdt_1h.parquet", index=False)

    print_success(f"Generated {n_samples} samples of BTC/USDT data")
    print_info(f"Saved to: {output_dir / 'sample_btc_usdt_1h.parquet'}")


def run_demo_training() -> None:
    """Run a quick training demo."""
    print_step(3, "Running quick training demo...")

    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

    import numpy as np
    import pandas as pd

    # Generate data
    np.random.seed(42)
    n_samples = 2000

    returns = np.random.randn(n_samples) * 0.02
    prices = 40000 * np.exp(np.cumsum(returns))

    data = pd.DataFrame({
        "timestamp": pd.date_range("2023-01-01", periods=n_samples, freq="1h"),
        "open": prices,
        "high": prices * 1.01,
        "low": prices * 0.99,
        "close": prices,
        "volume": np.random.randint(100, 10000, n_samples).astype(float),
    })

    print_info("Preprocessing data...")

    from trading_agent.preprocessing.pipeline import create_default_pipeline

    pipeline = create_default_pipeline(lookback_window=20)
    processed = pipeline.fit_transform(data)

    print_success(f"Processed data: {processed.shape}")

    print_info("Creating environment...")

    from trading_agent.utils.config import Config
    from trading_agent.simulation.trading_env import TradingEnv
    from trading_agent.training.vectorized import create_vectorized_env

    config = Config()
    config.environment.window_size = 20
    config.environment.episode_length = 200
    config.training.n_envs = 4

    vec_env = create_vectorized_env(
        processed,
        config,
        n_envs=4,
        use_subproc=False,
        normalize_obs=True,
    )

    print_success("Environment created")

    print_info("Training agent (5000 timesteps - quick demo)...")

    from trading_agent.model.agent import PPOAgent

    agent = PPOAgent(
        env=vec_env,
        learning_rate=3e-4,
        n_steps=256,
        batch_size=64,
        verbose=1,
    )

    agent.learn(total_timesteps=5000, progress_bar=True)

    print_success("Training complete!")

    # Save model
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    agent.save(models_dir / "demo_model.zip")
    print_success(f"Model saved to: {models_dir / 'demo_model.zip'}")

    # Quick evaluation
    print_info("Running quick evaluation...")

    eval_env = TradingEnv.from_config(processed, config)
    eval_env.random_start = False

    results = agent.evaluate(eval_env, n_episodes=3, deterministic=True)

    print_success(f"Mean Reward: {results['mean_reward']:.2f}")

    vec_env.close()


def launch_dashboard() -> None:
    """Launch the Streamlit dashboard."""
    print_step(4, "Launching dashboard...")

    dashboard_path = Path(__file__).parent.parent / "app" / "dashboard.py"

    print_info(f"Starting Streamlit server...")
    print_info(f"Dashboard will open at: http://localhost:8501")
    print_info("Press Ctrl+C to stop\n")

    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        str(dashboard_path),
        "--server.port", "8501",
        "--browser.gatherUsageStats", "false",
    ])


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Quick Start for Trading Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/quickstart.py              # Full setup + dashboard
  python scripts/quickstart.py --demo       # Run training demo only
  python scripts/quickstart.py --dashboard  # Launch dashboard only
        """,
    )

    parser.add_argument("--demo", action="store_true", help="Run training demo")
    parser.add_argument("--dashboard", action="store_true", help="Launch dashboard")
    parser.add_argument("--skip-deps", action="store_true", help="Skip dependency check")

    args = parser.parse_args()

    # ASCII Art Header
    print(f"""{Colors.CYAN}
    ╔═══════════════════════════════════════════════════════════╗
    ║                                                           ║
    ║    🤖  DRL TRADING AGENT - QUICK START  📈               ║
    ║                                                           ║
    ║    Proximal Policy Optimization for Trading               ║
    ║                                                           ║
    ╚═══════════════════════════════════════════════════════════╝
    {Colors.ENDC}""")

    if args.dashboard:
        launch_dashboard()
        return

    if not args.skip_deps:
        print_header("Checking Environment")
        if not check_dependencies():
            print_error("\nPlease install missing dependencies first:")
            print_info("  pip install -e .")
            sys.exit(1)

    if args.demo:
        print_header("Running Training Demo")
        run_demo_training()
        return

    # Full setup
    print_header("Setting Up Sample Data")
    generate_sample_data()

    print_header("Running Quick Demo")
    try:
        run_demo_training()
    except Exception as e:
        print_error(f"Demo failed: {e}")
        print_info("You can still launch the dashboard for visualization")

    print_header("Ready to Launch!")

    print(f"""
{Colors.GREEN}Setup complete!{Colors.ENDC}

{Colors.BOLD}Next steps:{Colors.ENDC}

  1. {Colors.CYAN}Launch the dashboard:{Colors.ENDC}
     make dashboard
     {Colors.BLUE}# or: streamlit run app/dashboard.py{Colors.ENDC}

  2. {Colors.CYAN}Train a full model:{Colors.ENDC}
     make train
     {Colors.BLUE}# or: python scripts/train.py --config configs/training.yaml{Colors.ENDC}

  3. {Colors.CYAN}Run backtest:{Colors.ENDC}
     python scripts/backtest.py --model models/demo_model.zip

{Colors.WARNING}Dashboard URL: http://localhost:8501{Colors.ENDC}
    """)

    # Ask to launch dashboard
    try:
        response = input(f"\n{Colors.BOLD}Launch dashboard now? (Y/n): {Colors.ENDC}")
        if response.lower() != 'n':
            launch_dashboard()
    except KeyboardInterrupt:
        print("\n\nGoodbye! 👋")


if __name__ == "__main__":
    main()
