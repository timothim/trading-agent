"""
Trading Agent Dashboard.

Professional interface for training, backtesting, and evaluating the PPO agent.
All data is real - training actually trains, backtest uses real models.

Launch: streamlit run app/dashboard.py
"""

import io
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from engine import TradingEngine, BacktestResult


def get_model_download_data(model_path: str) -> bytes | None:
    """Read model file for download."""
    try:
        with open(model_path, "rb") as f:
            return f.read()
    except Exception:
        return None


def export_backtest_to_csv(result: BacktestResult) -> str:
    """Export backtest results to CSV string."""
    # Create trades dataframe
    trades_df = pd.DataFrame(result.trades) if result.trades else pd.DataFrame()

    # Create summary
    summary = f"""# Backtest Results
# Generated: {datetime.now().isoformat()}
# Total Return: {result.total_return:.2f}%
# Sharpe Ratio: {result.sharpe_ratio:.2f}
# Sortino Ratio: {result.sortino_ratio:.2f}
# Max Drawdown: {result.max_drawdown:.2f}%
# Win Rate: {result.win_rate:.1f}%
# Total Trades: {result.total_trades}

"""
    if not trades_df.empty:
        return summary + trades_df.to_csv(index=False)
    return summary + "No trades executed."

st.set_page_config(
    page_title="Trading Agent",
    page_icon="chart_with_upwards_trend",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Professional dark theme CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');

    * { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
    .main { background-color: #0a0a0a; }
    .stApp { background-color: #0a0a0a; }

    section[data-testid="stSidebar"] {
        background-color: #111111;
        border-right: 1px solid #1a1a1a;
    }

    h1, h2, h3, h4, h5, h6 {
        color: #ffffff !important;
        font-weight: 500 !important;
        letter-spacing: -0.02em;
    }

    p, span, label { color: #a0a0a0; }

    .section-header {
        font-size: 0.7rem;
        font-weight: 600;
        color: #444444;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin: 24px 0 16px 0;
        padding-bottom: 8px;
        border-bottom: 1px solid #1a1a1a;
    }

    .info-box {
        background: linear-gradient(145deg, #141414, #0d0d0d);
        border: 1px solid #1a1a1a;
        border-radius: 8px;
        padding: 16px;
        margin: 8px 0;
    }

    .highlight-box {
        background: linear-gradient(145deg, #0d1a0d, #0a0a0a);
        border: 1px solid #1a3a1a;
        border-radius: 8px;
        padding: 16px;
        margin: 8px 0;
    }

    .warning-box {
        background: linear-gradient(145deg, #1a1a0d, #0a0a0a);
        border: 1px solid #3a3a1a;
        border-radius: 8px;
        padding: 16px;
        margin: 8px 0;
    }

    .explanation-box {
        background: linear-gradient(145deg, #0d0d1a, #0a0a0a);
        border: 1px solid #1a1a3a;
        border-radius: 8px;
        padding: 16px;
        margin: 8px 0;
    }

    .signal-box {
        background: #141414;
        border: 1px solid #1a1a1a;
        border-radius: 6px;
        padding: 16px;
        text-align: center;
    }

    .signal-buy { border-color: #22c55e33; background: linear-gradient(145deg, #0d1f12, #0a0a0a); }
    .signal-sell { border-color: #ef444433; background: linear-gradient(145deg, #1f0d0d, #0a0a0a); }

    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #141414, #0d0d0d);
        border: 1px solid #1a1a1a;
        border-radius: 8px;
        padding: 16px;
    }

    div[data-testid="stMetric"] label {
        color: #666666 !important;
        font-size: 0.75rem !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 1.5rem !important;
        font-weight: 600 !important;
    }

    .stButton > button {
        background: #1a1a1a;
        color: #ffffff;
        border: 1px solid #2a2a2a;
        border-radius: 6px;
        font-weight: 500;
        transition: all 0.2s ease;
    }

    .stButton > button:hover { background: #2a2a2a; border-color: #3a3a3a; }
    .stButton > button[kind="primary"] { background: #ffffff; color: #000000; border: none; }

    div[data-testid="stExpander"] {
        background: #111111;
        border: 1px solid #1a1a1a;
        border-radius: 8px;
    }

    .log-entry {
        font-family: 'SF Mono', 'Fira Code', monospace;
        font-size: 0.8rem;
        color: #888888;
        padding: 4px 0;
        border-bottom: 1px solid #1a1a1a;
    }

    .methodology-item { padding: 12px 0; border-bottom: 1px solid #1a1a1a; }
    .methodology-title { color: #ffffff; font-weight: 500; margin-bottom: 4px; }
    .methodology-desc { color: #666666; font-size: 0.85rem; }

    /* Sidebar radio styling - more standard look */
    section[data-testid="stSidebar"] [data-testid="stRadio"] > div {
        gap: 0 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label {
        background: transparent !important;
        padding: 10px 12px !important;
        margin: 0 !important;
        border-radius: 6px !important;
        cursor: pointer !important;
        transition: background 0.15s ease !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: #1a1a1a !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label[data-checked="true"] {
        background: #1a1a1a !important;
        border-left: 2px solid #ffffff !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label span {
        color: #888888 !important;
        font-size: 0.9rem !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label[data-checked="true"] span {
        color: #ffffff !important;
    }
    /* Hide the radio circle */
    section[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {
        display: none !important;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# Tooltips dictionary - comprehensive explanations
TOOLTIPS = {
    "symbol": "The trading pair. BTC/USDT has highest liquidity. ETH/USDT is second-best.",
    "timeframe": "Candle timeframe. 1h balances noise vs signal. 4h reduces noise but fewer samples.",
    "timesteps": "Total environment interactions. Each timestep = 1 trading decision. 500K minimum for learning, 2M+ for production.",
    "n_envs": "Parallel environments. 4-8 optimal. More = faster but more RAM. Each env runs independently.",
    "learning_rate": "How fast the agent updates its policy. 3e-4 is standard. Lower = slower but more stable.",
    "reward": "Reward function shapes what the agent optimizes for. Differential Sharpe directly optimizes risk-adjusted returns.",
    "initial_balance": "Starting portfolio value for simulation.",
    "sharpe": "Risk-adjusted return: (Return - Risk-free) / Volatility. Above 1.0 is good, above 2.0 excellent.",
    "sortino": "Like Sharpe but only penalizes downside. Better for asymmetric returns. Above 2.0 excellent.",
    "max_dd": "Maximum Drawdown: largest peak-to-trough decline. Below 20% acceptable, below 10% excellent.",
    "calmar": "Annual Return / Max Drawdown. Measures return per unit of tail risk. Above 1.0 is good.",
    "win_rate": "Percentage of profitable trades. Not meaningful alone without reward-risk ratio.",
    "mean_reward": "Average reward per episode (complete trading session). Negative at start is NORMAL - the agent is exploring randomly. Should trend toward 0 or positive with training. Target: > 0 after sufficient training.",
    "best_reward": "Highest episode reward achieved. Shows the agent's best performance so far. Early negative values are expected. Should improve as agent learns profitable patterns.",
    "episodes": "Complete trading sessions. Each episode = agent trades from start to end of a data segment. More episodes = more learning.",
    "timesteps_metric": "Total environment steps completed. Each step = one trading decision (hold/buy/sell).",
    # PPO Hyperparameters
    "gamma": "Discount factor (0-1). How much future rewards matter vs immediate rewards. 0.99 = agent cares about long-term. Lower values make agent more short-sighted. Recommended: 0.99",
    "gae_lambda": "GAE lambda (0-1). Bias-variance tradeoff in advantage estimation. 1.0 = high variance, 0.0 = high bias. 0.95 balances both. Recommended: 0.95",
    "clip_range": "PPO clipping epsilon. Limits how much the policy can change per update. Prevents destructive updates. 0.2 means policy ratio stays in [0.8, 1.2]. Recommended: 0.2",
    "n_epochs": "Number of passes over the collected data per update. More epochs = better use of data but risk of overfitting. 10 is standard. Range: 3-30. Recommended: 10",
    "batch_size": "Mini-batch size for gradient updates. Smaller = noisier gradients but more updates. Must divide n_steps * n_envs evenly. Recommended: 64",
    "n_steps": "Steps per environment before policy update. More steps = more data per update but slower learning. n_steps * n_envs = total samples per update. Recommended: 256-2048",
    "ent_coef": "Entropy coefficient. Encourages exploration by penalizing certainty. Higher = more random actions, helps avoid local optima. 0 = pure exploitation. Recommended: 0.01",
    "vf_coef": "Value function loss coefficient. Weight of critic loss vs actor loss. 0.5 = equal importance. Higher = prioritize value estimation. Recommended: 0.5",
}


def get_engine() -> TradingEngine:
    """Get or create the trading engine singleton."""
    if "engine" not in st.session_state:
        st.session_state.engine = TradingEngine()
    return st.session_state.engine


def main():
    engine = get_engine()

    with st.sidebar:
        st.markdown("### Trading Agent")
        st.markdown("<p style='color: #444; font-size: 0.8rem; margin-top: -10px;'>PPO for Quantitative Trading</p>", unsafe_allow_html=True)

        st.markdown("<div class='section-header'>Navigation</div>", unsafe_allow_html=True)

        page = st.radio(
            "",
            ["Dashboard", "Train", "Backtest", "How It Works", "Verify"],
            index=0,
            label_visibility="collapsed",
        )

        st.markdown("<div class='section-header'>System</div>", unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<p style='color: #666; font-size: 0.75rem;'>Status</p>", unsafe_allow_html=True)
            status_color = "#22c55e" if engine._modules_available else "#f59e0b"
            status_text = "Ready" if engine._modules_available else "Demo Mode"
            st.markdown(f"<p style='color: {status_color}; font-size: 0.85rem;'>{status_text}</p>", unsafe_allow_html=True)
        with col2:
            st.markdown("<p style='color: #666; font-size: 0.75rem;'>Models</p>", unsafe_allow_html=True)
            model_count = len(engine.get_available_models())
            st.markdown(f"<p style='color: #888; font-size: 0.85rem;'>{model_count} saved</p>", unsafe_allow_html=True)

    if page == "Dashboard":
        show_dashboard(engine)
    elif page == "Train":
        show_training(engine)
    elif page == "Backtest":
        show_backtest(engine)
    elif page == "How It Works":
        show_how_it_works()
    elif page == "Verify":
        show_verification()


def show_dashboard(engine: TradingEngine):
    """Show dashboard with last backtest results or prompt to run one."""
    st.markdown("# Dashboard")

    result = engine.last_backtest

    if result is None:
        st.markdown("""
        <div class='warning-box'>
            <p style='color: #f59e0b; margin: 0;'>
                <strong style='color: #fff;'>No backtest results yet.</strong><br><br>
                Go to the <strong>Train</strong> page to train a model, or the <strong>Backtest</strong> page
                to run a simulation and see real portfolio performance.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div class='section-header'>How This Works</div>", unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("""
            <div class='info-box'>
                <div class='methodology-title'>1. Train a Model</div>
                <div class='methodology-desc' style='margin-top: 8px;'>
                    The PPO agent learns by interacting with historical market data.
                    It tries different actions (buy/hold/sell) and learns which patterns
                    lead to profitable trades. Training takes 5-30 minutes depending on settings.
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class='info-box'>
                <div class='methodology-title'>2. Backtest the Model</div>
                <div class='methodology-desc' style='margin-top: 8px;'>
                    Run the trained agent on new data it hasn't seen.
                    Watch it make trading decisions in real-time.
                    See exactly when and why it buys or sells.
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown("""
            <div class='info-box'>
                <div class='methodology-title'>3. Analyze Results</div>
                <div class='methodology-desc' style='margin-top: 8px;'>
                    Review performance metrics: Sharpe ratio, max drawdown, win rate.
                    Compare against buy-and-hold. Understand where the agent excels
                    and where it struggles.
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Show available models
        models = engine.get_available_models()
        if models:
            st.markdown("<div class='section-header'>Available Trained Models</div>", unsafe_allow_html=True)
            for model in models[:5]:
                st.markdown(f"""
                <div class='info-box'>
                    <div class='methodology-title'>{model['name']}</div>
                    <div class='methodology-desc'>
                        Created: {model['created'].strftime('%Y-%m-%d %H:%M')} |
                        Size: {model['size_mb']:.1f} MB
                    </div>
                </div>
                """, unsafe_allow_html=True)
        return

    # Show actual backtest results
    st.markdown("""
    <div class='info-box'>
        <p style='color: #888; margin: 0;'>
            Results from the last backtest run. These are <strong style='color: #fff;'>real metrics</strong>
            computed from actual simulated trading, not placeholder data.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Total Return", f"{result.total_return:.1f}%", help="Cumulative return over backtest period")
    with col2:
        st.metric("Sharpe Ratio", f"{result.sharpe_ratio:.2f}", help=TOOLTIPS["sharpe"])
    with col3:
        st.metric("Sortino Ratio", f"{result.sortino_ratio:.2f}", help=TOOLTIPS["sortino"])
    with col4:
        st.metric("Max Drawdown", f"{result.max_drawdown:.1f}%", help=TOOLTIPS["max_dd"])
    with col5:
        st.metric("Win Rate", f"{result.win_rate:.0f}%", help=TOOLTIPS["win_rate"])

    st.markdown("<div class='section-header'>Portfolio Evolution</div>", unsafe_allow_html=True)

    # Plot portfolio value
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=list(range(len(result.portfolio_values))),
        y=result.portfolio_values,
        mode='lines',
        name='Portfolio',
        line=dict(color='#ffffff', width=2),
        fill='tozeroy',
        fillcolor='rgba(255, 255, 255, 0.03)',
    ))

    # Add buy/sell markers
    buy_trades = [t for t in result.trades if t['action'] == 'BUY']
    sell_trades = [t for t in result.trades if t['action'] == 'SELL']

    if buy_trades:
        fig.add_trace(go.Scatter(
            x=[t['idx'] for t in buy_trades],
            y=[result.portfolio_values[t['idx']] for t in buy_trades if t['idx'] < len(result.portfolio_values)],
            mode='markers',
            name='Buy',
            marker=dict(color='#22c55e', size=8, symbol='triangle-up'),
        ))

    if sell_trades:
        fig.add_trace(go.Scatter(
            x=[t['idx'] for t in sell_trades],
            y=[result.portfolio_values[t['idx']] for t in sell_trades if t['idx'] < len(result.portfolio_values)],
            mode='markers',
            name='Sell',
            marker=dict(color='#ef4444', size=8, symbol='triangle-down'),
        ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=400,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11, color='#666666')),
        xaxis=dict(showgrid=False, zeroline=False, color='#444444', title="Time Step"),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.03)', zeroline=False, color='#444444', tickformat='$,.0f'),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Drawdown chart
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='section-header'>Drawdown</div>", unsafe_allow_html=True)

        portfolio = np.array(result.portfolio_values)
        peak = np.maximum.accumulate(portfolio)
        drawdown = (peak - portfolio) / peak * 100

        fig_dd = go.Figure()
        fig_dd.add_trace(go.Scatter(
            x=list(range(len(drawdown))),
            y=-drawdown,
            mode='lines',
            line=dict(color='#ef4444', width=1),
            fill='tozeroy',
            fillcolor='rgba(239, 68, 68, 0.2)',
        ))
        fig_dd.update_layout(
            template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=200,
            margin=dict(l=0, r=0, t=10, b=0),
            showlegend=False,
            xaxis=dict(showgrid=False, color='#333333'),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.03)', color='#444444', ticksuffix='%'),
        )
        st.plotly_chart(fig_dd, use_container_width=True)

    with col2:
        st.markdown("<div class='section-header'>Trade Log</div>", unsafe_allow_html=True)

        if result.trades:
            log_html = ""
            for t in result.trades[-10:]:
                color = "#22c55e" if t['action'] == 'BUY' else "#ef4444"
                pnl_text = f" | {t['pnl']:+.1f}%" if t.get('pnl') else ""
                log_html += f"<div class='log-entry'><span style='color: {color};'>{t['action']}</span> ${t['price']:,.0f}{pnl_text}</div>"
            st.markdown(f"<div class='info-box'>{log_html}</div>", unsafe_allow_html=True)
        else:
            st.markdown("<p style='color: #444;'>No trades recorded</p>", unsafe_allow_html=True)


def show_training(engine: TradingEngine):
    """Training page with real PPO training."""
    st.markdown("# Train Agent")

    if not engine._modules_available:
        st.markdown("""
        <div class='warning-box'>
            <p style='color: #f59e0b; margin: 0;'>
                <strong style='color: #fff;'>Training modules not available.</strong><br><br>
                Install the full package with: <code>pip install -e .</code><br>
                This requires PyTorch and Stable-Baselines3.
            </p>
        </div>
        """, unsafe_allow_html=True)
        return

    # Explanation of what training does
    st.markdown("""
    <div class='explanation-box'>
        <div class='methodology-title'>What happens during training?</div>
        <div class='methodology-desc' style='margin-top: 8px;'>
            The PPO agent plays thousands of trading "games" on historical data. Each game:<br><br>
            1. <strong style='color: #fff;'>Observe</strong> - Agent sees price patterns, indicators, and its current position<br>
            2. <strong style='color: #fff;'>Decide</strong> - Neural network outputs action probabilities (buy/hold/sell)<br>
            3. <strong style='color: #fff;'>Execute</strong> - Action is taken in the simulated market<br>
            4. <strong style='color: #fff;'>Learn</strong> - Reward signal tells agent if decision was good or bad<br><br>
            Over time, the agent learns which patterns predict profitable trades.
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("Training Configuration", expanded=True):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Portfolio**")
            initial_balance = st.number_input(
                "Initial Balance ($)",
                min_value=1000,
                max_value=1000000,
                value=10000,
                step=1000,
                help=TOOLTIPS["initial_balance"],
            )

            data_days = st.slider(
                "Training Data (days)",
                min_value=60,
                max_value=730,
                value=365,
                help="More data = more market regimes to learn from. 365 days recommended.",
            )

        with col2:
            st.markdown("**Training**")
            total_timesteps = st.select_slider(
                "Total Timesteps",
                options=[50000, 100000, 250000, 500000, 1000000, 2000000],
                value=250000,
                format_func=lambda x: f"{x//1000}K" if x < 1000000 else f"{x//1000000}M",
                help=TOOLTIPS["timesteps"],
            )
            n_envs = st.slider("Parallel Environments", 1, 8, 4, help=TOOLTIPS["n_envs"])

        with col3:
            st.markdown("**Hyperparameters**")
            learning_rate = st.select_slider(
                "Learning Rate",
                options=[1e-5, 3e-5, 1e-4, 3e-4, 1e-3],
                value=3e-4,
                format_func=lambda x: f"{x:.0e}",
                help=TOOLTIPS["learning_rate"],
            )
            reward_type = st.selectbox(
                "Reward Function",
                ["Differential Sharpe", "Sortino", "Risk Adjusted"],
                help=TOOLTIPS["reward"],
            )

    # Advanced PPO Hyperparameters
    with st.expander("Advanced PPO Hyperparameters", expanded=False):
        st.markdown("""
        <div class='info-box' style='margin-bottom: 16px;'>
            <span style='color: #f59e0b;'>These are expert settings.</span>
            Default values are recommended for most use cases. Changing these affects how the agent learns.
        </div>
        """, unsafe_allow_html=True)

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.markdown("**Discount & Advantage**")
            gamma = st.slider(
                "Gamma (γ)",
                min_value=0.9,
                max_value=0.999,
                value=0.99,
                step=0.01,
                format="%.3f",
                help=TOOLTIPS["gamma"],
            )
            gae_lambda = st.slider(
                "GAE Lambda (λ)",
                min_value=0.8,
                max_value=1.0,
                value=0.95,
                step=0.01,
                format="%.2f",
                help=TOOLTIPS["gae_lambda"],
            )

        with col2:
            st.markdown("**PPO Clipping**")
            clip_range = st.slider(
                "Clip Range (ε)",
                min_value=0.1,
                max_value=0.4,
                value=0.2,
                step=0.05,
                format="%.2f",
                help=TOOLTIPS["clip_range"],
            )
            n_epochs = st.slider(
                "Epochs per Update",
                min_value=1,
                max_value=30,
                value=10,
                help=TOOLTIPS["n_epochs"],
            )

        with col3:
            st.markdown("**Batch Settings**")
            n_steps = st.select_slider(
                "Steps per Env (n_steps)",
                options=[64, 128, 256, 512, 1024, 2048],
                value=256,
                help=TOOLTIPS["n_steps"],
            )
            batch_size = st.select_slider(
                "Batch Size",
                options=[32, 64, 128, 256, 512],
                value=64,
                help=TOOLTIPS["batch_size"],
            )

        with col4:
            st.markdown("**Loss Coefficients**")
            ent_coef = st.select_slider(
                "Entropy Coef",
                options=[0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1],
                value=0.01,
                format_func=lambda x: f"{x:.3f}",
                help=TOOLTIPS["ent_coef"],
            )
            vf_coef = st.slider(
                "Value Function Coef",
                min_value=0.1,
                max_value=1.0,
                value=0.5,
                step=0.1,
                format="%.1f",
                help=TOOLTIPS["vf_coef"],
            )

        # Show current config summary
        st.markdown("---")
        st.markdown("**Current Configuration Summary:**")
        config_text = f"""
        - **Samples per update:** {n_steps} × {n_envs} = {n_steps * n_envs} timesteps
        - **Mini-batches per epoch:** {(n_steps * n_envs) // batch_size}
        - **Total gradient updates per PPO update:** {((n_steps * n_envs) // batch_size) * n_epochs}
        - **Effective clip range:** [{1 - clip_range:.2f}, {1 + clip_range:.2f}]
        """
        st.markdown(config_text)

    # Model naming
    model_name = st.text_input(
        "Model Name (optional)",
        value="",
        placeholder="e.g., btc_aggressive_v1",
        help="Give your model a memorable name. Leave empty for auto-generated name."
    )

    # Training controls
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        start_training = st.button("Start Training", type="primary", use_container_width=True)
    with col2:
        if st.button("View Saved Models", use_container_width=True):
            st.session_state.show_models = True

    # Show saved models with download buttons
    if st.session_state.get("show_models", False):
        models = engine.get_available_models()
        if models:
            st.markdown("<div class='section-header'>Saved Models</div>", unsafe_allow_html=True)
            for i, m in enumerate(models):
                col1, col2, col3 = st.columns([3, 1, 1])
                with col1:
                    st.markdown(f"""
                    <div class='info-box' style='padding: 12px;'>
                        <strong style='color: #fff;'>{m['name']}</strong><br>
                        <span style='color: #666; font-size: 0.8rem;'>
                            Created: {m['created'].strftime('%Y-%m-%d %H:%M')} | Size: {m['size_mb']:.1f} MB
                        </span>
                    </div>
                    """, unsafe_allow_html=True)
                with col2:
                    model_data = get_model_download_data(m['path'])
                    if model_data:
                        st.download_button(
                            label="Download",
                            data=model_data,
                            file_name=f"{m['name']}.zip",
                            mime="application/zip",
                            key=f"download_model_{i}",
                            use_container_width=True,
                        )
                with col3:
                    # Delete button (optional - just visual for now)
                    if st.button("Use in Backtest", key=f"use_model_{i}", use_container_width=True):
                        st.session_state.selected_model_for_backtest = m['name']
                        st.info(f"Go to Backtest page and select '{m['name']}'")
        else:
            st.info("No models saved yet. Train one first!")

    if start_training:
        st.markdown("<div class='section-header'>Training Progress</div>", unsafe_allow_html=True)

        # Explanation of metrics
        st.markdown("""
        <div class='info-box'>
            <div class='methodology-desc'>
                <strong style='color: #fff;'>Understanding the metrics below:</strong><br>
                - <strong style='color: #fff;'>Timesteps</strong>: Trading decisions made so far<br>
                - <strong style='color: #fff;'>Episodes</strong>: Complete trading sessions completed<br>
                - <strong style='color: #fff;'>Mean Reward</strong>: Average performance. <span style='color: #f59e0b;'>Negative at start is NORMAL</span> - agent is exploring<br>
                - <strong style='color: #fff;'>Best Reward</strong>: Best episode so far. Should gradually improve
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Generate training data
        with st.spinner(f"Generating {data_days} days of market data..."):
            data = engine.generate_sample_data(n_days=data_days)

        st.success(f"Generated {len(data):,} hourly candles for training")

        progress_bar = st.progress(0)
        status_text = st.empty()

        metric_cols = st.columns(4)
        metric_placeholders = {
            "timesteps": metric_cols[0].empty(),
            "episodes": metric_cols[1].empty(),
            "mean_reward": metric_cols[2].empty(),
            "best_reward": metric_cols[3].empty(),
        }

        col1, col2 = st.columns(2)
        with col1:
            chart_placeholder = st.empty()
        with col2:
            explanation_placeholder = st.empty()

        rewards_history = []
        last_update_time = [time.time()]

        def progress_callback(info: dict):
            current_time = time.time()
            # Update UI every 0.5 seconds to avoid too frequent updates
            if current_time - last_update_time[0] < 0.5:
                return
            last_update_time[0] = current_time

            progress = info["timesteps"] / total_timesteps
            progress_bar.progress(min(progress, 1.0))

            elapsed = current_time - st.session_state.get("training_start_time", current_time)
            if progress > 0:
                eta = elapsed / progress * (1 - progress)
                eta_str = f" | ETA: {int(eta//60)}m {int(eta%60)}s" if eta > 0 else ""
            else:
                eta_str = ""

            status_text.markdown(
                f"<p style='color: #666;'>Step {info['timesteps']:,} / {total_timesteps:,} ({progress*100:.1f}%){eta_str}</p>",
                unsafe_allow_html=True
            )

            metric_placeholders["timesteps"].metric("Timesteps", f"{info['timesteps']:,}", help=TOOLTIPS["timesteps_metric"])
            metric_placeholders["episodes"].metric("Episodes", f"{info['episodes']:,}", help=TOOLTIPS["episodes"])
            metric_placeholders["mean_reward"].metric("Mean Reward", f"{info['mean_reward']:.2f}", help=TOOLTIPS["mean_reward"])
            metric_placeholders["best_reward"].metric("Best Reward", f"{info['best_reward']:.2f}", help=TOOLTIPS["best_reward"])

            if info["mean_reward"] != 0:
                rewards_history.append(info["mean_reward"])

                if len(rewards_history) > 1:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        y=rewards_history,
                        mode='lines',
                        line=dict(color='#ffffff', width=1.5),
                    ))
                    # Add zero line
                    fig.add_hline(y=0, line_dash="dash", line_color="#444444")
                    fig.update_layout(
                        template="plotly_dark",
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        height=250,
                        margin=dict(l=0, r=0, t=30, b=0),
                        showlegend=False,
                        title=dict(text="Reward Over Time", font=dict(size=12, color='#666')),
                        xaxis=dict(showgrid=False, color='#333333', title="Episode"),
                        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.03)', color='#444444', title="Reward"),
                    )
                    chart_placeholder.plotly_chart(fig, use_container_width=True)

                    # Dynamic explanation
                    if info["mean_reward"] < -1:
                        status = "Agent is exploring - trying random actions to discover what works"
                        color = "#f59e0b"
                    elif info["mean_reward"] < 0:
                        status = "Agent is learning - starting to find profitable patterns"
                        color = "#3b82f6"
                    else:
                        status = "Agent is profitable on average - has learned useful strategies"
                        color = "#22c55e"

                    explanation_placeholder.markdown(f"""
                    <div class='info-box'>
                        <div class='methodology-title' style='color: {color};'>Training Status</div>
                        <div class='methodology-desc' style='margin-top: 8px;'>
                            {status}<br><br>
                            <strong>Mean Reward: {info['mean_reward']:.2f}</strong><br>
                            Episodes completed: {info['episodes']}<br>
                            Improvement from start: {info['mean_reward'] - rewards_history[0]:+.2f}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

        reward_map = {
            "Differential Sharpe": "differential_sharpe",
            "Sortino": "sortino",
            "Risk Adjusted": "risk_adjusted",
        }

        st.session_state.training_start_time = time.time()

        try:
            model_path = engine.train(
                data=data,
                total_timesteps=total_timesteps,
                initial_balance=initial_balance,
                n_envs=n_envs,
                learning_rate=learning_rate,
                reward_type=reward_map.get(reward_type, "risk_adjusted"),
                progress_callback=progress_callback,
                # Advanced PPO hyperparameters
                gamma=gamma,
                gae_lambda=gae_lambda,
                clip_range=clip_range,
                n_epochs=n_epochs,
                batch_size=batch_size,
                n_steps=n_steps,
                ent_coef=ent_coef,
                vf_coef=vf_coef,
            )

            # Rename model if custom name provided
            if model_name and model_path:
                import shutil
                old_path = Path(model_path)
                new_path = old_path.parent / f"{model_name}.zip"
                if old_path.exists():
                    shutil.move(str(old_path), str(new_path))
                    # Also move pipeline
                    old_pipeline = str(old_path).replace(".zip", "_pipeline.pkl")
                    new_pipeline = str(new_path).replace(".zip", "_pipeline.pkl")
                    if Path(old_pipeline).exists():
                        shutil.move(old_pipeline, new_pipeline)
                    model_path = str(new_path)

            elapsed = time.time() - st.session_state.training_start_time
            st.success(f"Training complete in {int(elapsed//60)}m {int(elapsed%60)}s. Model saved: {Path(model_path).name}")

            # Download button for the model
            col1, col2, col3 = st.columns([1, 1, 2])
            with col1:
                model_data = get_model_download_data(model_path)
                if model_data:
                    st.download_button(
                        label="Download Model (.zip)",
                        data=model_data,
                        file_name=Path(model_path).name,
                        mime="application/zip",
                        use_container_width=True,
                    )
            with col2:
                # Also offer pipeline download if exists
                pipeline_path = model_path.replace(".zip", "_pipeline.pkl")
                if Path(pipeline_path).exists():
                    pipeline_data = get_model_download_data(pipeline_path)
                    if pipeline_data:
                        st.download_button(
                            label="Download Pipeline (.pkl)",
                            data=pipeline_data,
                            file_name=Path(pipeline_path).name,
                            mime="application/octet-stream",
                            use_container_width=True,
                        )

            st.markdown("""
            <div class='highlight-box'>
                <div class='methodology-title'>Next Steps</div>
                <div class='methodology-desc' style='margin-top: 8px;'>
                    Go to the <strong style='color: #fff;'>Backtest</strong> page to test your trained model on new data!<br>
                    You can also download the model to use it elsewhere or share it.
                </div>
            </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Training failed: {e}")
            import traceback
            st.code(traceback.format_exc())


def show_backtest(engine: TradingEngine):
    """Backtest page with detailed, slower visualization."""
    st.markdown("# Backtest")

    st.markdown("""
    <div class='explanation-box'>
        <div class='methodology-title'>What is backtesting?</div>
        <div class='methodology-desc' style='margin-top: 8px;'>
            Backtesting runs your trained agent on historical data it <strong style='color: #fff;'>hasn't seen before</strong>.
            This shows how the agent would have performed in real trading conditions.<br><br>
            Watch the agent make decisions: when it sees familiar patterns, it will buy or sell based on what it learned during training.
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        initial_balance = st.number_input(
            "Initial Balance ($)",
            min_value=1000,
            max_value=1000000,
            value=10000,
            step=1000,
            help=TOOLTIPS["initial_balance"],
        )

    with col2:
        n_days = st.slider("Backtest Duration (days)", 30, 365, 100)

    with col3:
        models = engine.get_available_models()
        model_names = ["Demo (Rule-based)"] + [m["name"] for m in models]
        selected_model = st.selectbox("Model", model_names, help="Select a trained model or use the demo rule-based strategy")

    with col4:
        playback_speed = st.select_slider(
            "Visualization Speed",
            options=["Detailed", "Normal", "Fast", "Instant"],
            value="Normal",
            help="How fast to show the backtest. Detailed shows every trade with explanations."
        )

    speed_map = {"Detailed": 0.3, "Normal": 0.1, "Fast": 0.02, "Instant": 0.0}
    delay = speed_map[playback_speed]

    col1, col2 = st.columns([1, 3])
    with col1:
        run_backtest = st.button("Run Backtest", type="primary", use_container_width=True)

    if run_backtest:
        st.markdown("<div class='section-header'>Backtest Simulation</div>", unsafe_allow_html=True)

        # Explain what model is being used
        if selected_model == "Demo (Rule-based)":
            st.markdown("""
            <div class='info-box'>
                <div class='methodology-desc'>
                    <strong style='color: #fff;'>Using Demo Strategy</strong>: A simple RSI + momentum rule-based approach.
                    This is NOT the trained PPO agent - just a baseline to compare against.
                    Train a model first to see the real AI in action!
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='highlight-box'>
                <div class='methodology-desc'>
                    <strong style='color: #fff;'>Using Trained Model: {selected_model}</strong><br>
                    The PPO agent will make trading decisions based on patterns it learned during training.
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Get model path
        model_path = None
        if selected_model != "Demo (Rule-based)":
            for m in models:
                if m["name"] == selected_model:
                    model_path = m["path"]
                    break

        # Generate data
        with st.spinner("Generating market data..."):
            data = engine.generate_sample_data(n_days=n_days)

        st.info(f"Generated {len(data):,} hourly candles ({n_days} days)")

        progress_bar = st.progress(0)
        status_text = st.empty()

        # Layout for visualization
        col_chart, col_info = st.columns([2, 1])

        with col_chart:
            main_chart = st.empty()
        with col_info:
            st.markdown("<div class='section-header'>Live Metrics</div>", unsafe_allow_html=True)
            metric_value = st.empty()
            metric_return = st.empty()
            metric_trades = st.empty()

            st.markdown("<div class='section-header'>Current Action</div>", unsafe_allow_html=True)
            action_display = st.empty()

            st.markdown("<div class='section-header'>Recent Trades</div>", unsafe_allow_html=True)
            trade_log = st.empty()

        # Storage for visualization
        portfolio_history = []
        prices_history = []
        trade_markers = {"buy_x": [], "buy_y": [], "sell_x": [], "sell_y": []}
        trade_log_entries = []

        def progress_callback(info: dict):
            step = info["step"]
            total = info["total"]
            portfolio_value = info["portfolio_value"]

            progress = step / total
            progress_bar.progress(min(progress, 1.0))
            status_text.markdown(
                f"<p style='color: #666;'>Step {step:,} / {total:,} | Time: Hour {step}</p>",
                unsafe_allow_html=True
            )

            portfolio_history.append(portfolio_value)

            # Update metrics
            metric_value.metric("Portfolio", f"${portfolio_value:,.0f}")
            if len(portfolio_history) > 1:
                ret = (portfolio_history[-1] / portfolio_history[0] - 1) * 100
                delta_color = "normal" if ret >= 0 else "inverse"
                metric_return.metric("Return", f"{ret:+.1f}%")

            # Update chart periodically
            if len(portfolio_history) > 10 and (step % max(1, total // 50) == 0 or delay >= 0.1):
                fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                   vertical_spacing=0.05, row_heights=[0.7, 0.3])

                # Portfolio value
                fig.add_trace(go.Scatter(
                    y=portfolio_history,
                    mode='lines',
                    name='Portfolio',
                    line=dict(color='#ffffff', width=1.5),
                ), row=1, col=1)

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    height=350,
                    margin=dict(l=0, r=0, t=10, b=0),
                    showlegend=False,
                )
                fig.update_xaxes(showgrid=False, color='#333333')
                fig.update_yaxes(showgrid=True, gridcolor='rgba(255,255,255,0.03)', color='#444444', tickformat='$,.0f', row=1)

                main_chart.plotly_chart(fig, use_container_width=True, key=f"chart_{step}")

            if delay > 0:
                time.sleep(delay)

        # Run backtest
        result = engine.backtest(
            model_path=model_path,
            data=data,
            initial_balance=initial_balance,
            progress_callback=progress_callback,
        )

        progress_bar.progress(1.0)
        status_text.markdown("<p style='color: #22c55e;'>Backtest complete</p>", unsafe_allow_html=True)

        # Show final results
        st.markdown("<div class='section-header'>Final Results</div>", unsafe_allow_html=True)

        # Calculate annualized return
        total_hours = len(result.portfolio_values)
        years = total_hours / (24 * 365)
        if years > 0 and result.total_return > -100:
            annualized_return = ((1 + result.total_return / 100) ** (1 / years) - 1) * 100
        else:
            annualized_return = 0

        col1, col2, col3, col4, col5, col6 = st.columns(6)
        col1.metric("Total Return", f"{result.total_return:.1f}%", help="Total percentage gain/loss")
        col2.metric("Annualized", f"{annualized_return:.1f}%", help="Return extrapolated to 1 year")
        col3.metric("Sharpe Ratio", f"{result.sharpe_ratio:.2f}", help=TOOLTIPS["sharpe"])
        col4.metric("Sortino Ratio", f"{result.sortino_ratio:.2f}", help=TOOLTIPS["sortino"])
        col5.metric("Max Drawdown", f"{result.max_drawdown:.1f}%", help=TOOLTIPS["max_dd"])
        col6.metric("Total Trades", f"{result.total_trades}")

        # Performance interpretation
        if result.sharpe_ratio > 1.5:
            perf_color = "#22c55e"
            perf_text = "Excellent risk-adjusted performance"
        elif result.sharpe_ratio > 0.5:
            perf_color = "#3b82f6"
            perf_text = "Decent performance, but room for improvement"
        elif result.sharpe_ratio > 0:
            perf_color = "#f59e0b"
            perf_text = "Marginal performance - consider more training"
        else:
            perf_color = "#ef4444"
            perf_text = "Poor performance - the model needs more training or different parameters"

        st.markdown(f"""
        <div class='info-box'>
            <div class='methodology-title' style='color: {perf_color};'>Performance Assessment</div>
            <div class='methodology-desc' style='margin-top: 8px;'>
                {perf_text}<br><br>
                <strong style='color: #fff;'>What the metrics mean:</strong><br>
                - Sharpe {result.sharpe_ratio:.2f}: {"Good" if result.sharpe_ratio > 1 else "Needs improvement"} risk-adjusted return<br>
                - Max DD {result.max_drawdown:.1f}%: {"Acceptable" if result.max_drawdown < 30 else "High"} worst-case loss<br>
                - {result.total_trades} trades over {n_days} days = {result.total_trades/n_days:.1f} trades/day average
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Buy-and-hold benchmark comparison
        st.markdown("<div class='section-header'>Benchmark Comparison</div>", unsafe_allow_html=True)

        # Calculate buy-and-hold performance
        if len(result.portfolio_values) > 1:
            prices = data["close"].values
            # Normalize to same starting value
            bh_returns = (prices / prices[0] - 1) * 100
            # Match lengths
            bh_final = bh_returns[min(len(bh_returns)-1, len(result.portfolio_values)-1)]
            agent_return = result.total_return

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Agent Return", f"{agent_return:+.1f}%")
            with col2:
                st.metric("Buy & Hold Return", f"{bh_final:+.1f}%")
            with col3:
                alpha = agent_return - bh_final
                alpha_color = "normal" if alpha >= 0 else "inverse"
                st.metric("Alpha (vs B&H)", f"{alpha:+.1f}%",
                         help="Outperformance vs simple buy-and-hold strategy")

            # Comparison chart
            fig_compare = make_subplots(rows=1, cols=1)

            # Agent portfolio (normalized to 100)
            agent_normalized = np.array(result.portfolio_values) / result.portfolio_values[0] * 100
            fig_compare.add_trace(go.Scatter(
                y=agent_normalized,
                mode='lines',
                name='Agent',
                line=dict(color='#22c55e', width=2),
            ))

            # Buy and hold (normalized to 100)
            bh_normalized = prices[:len(agent_normalized)] / prices[0] * 100
            fig_compare.add_trace(go.Scatter(
                y=bh_normalized,
                mode='lines',
                name='Buy & Hold',
                line=dict(color='#888888', width=1, dash='dash'),
            ))

            fig_compare.update_layout(
                template="plotly_dark",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                height=300,
                margin=dict(l=0, r=0, t=10, b=0),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                xaxis=dict(showgrid=False, color='#333333', title="Time Step"),
                yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.03)', color='#444444', title="Value (base 100)"),
            )
            st.plotly_chart(fig_compare, use_container_width=True)

            # Interpretation
            if alpha > 5:
                comparison_text = f"The agent <strong style='color: #22c55e;'>outperformed</strong> buy-and-hold by {alpha:.1f}%. This suggests the model learned useful trading patterns."
            elif alpha > 0:
                comparison_text = f"The agent <strong style='color: #3b82f6;'>slightly outperformed</strong> buy-and-hold by {alpha:.1f}%. Marginal improvement."
            elif alpha > -5:
                comparison_text = f"The agent <strong style='color: #f59e0b;'>performed similarly</strong> to buy-and-hold ({alpha:.1f}%). Consider more training."
            else:
                comparison_text = f"The agent <strong style='color: #ef4444;'>underperformed</strong> buy-and-hold by {abs(alpha):.1f}%. The model may need different parameters or more training."

            st.markdown(f"""
            <div class='info-box'>
                <div class='methodology-desc'>{comparison_text}</div>
            </div>
            """, unsafe_allow_html=True)

        # Trade analysis
        if result.trades:
            st.markdown("<div class='section-header'>Trade Analysis</div>", unsafe_allow_html=True)

            winning = [t for t in result.trades if t.get('pnl', 0) and t['pnl'] > 0]
            losing = [t for t in result.trades if t.get('pnl', 0) and t['pnl'] < 0]

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Winning Trades", len(winning))
            with col2:
                st.metric("Losing Trades", len(losing))
            with col3:
                avg_win = np.mean([t['pnl'] for t in winning]) if winning else 0
                avg_loss = np.mean([abs(t['pnl']) for t in losing]) if losing else 0
                if avg_loss > 0:
                    st.metric("Win/Loss Ratio", f"{avg_win/avg_loss:.2f}x")
                else:
                    st.metric("Win/Loss Ratio", "N/A")
            with col4:
                if winning:
                    st.metric("Avg Win", f"+{avg_win:.1f}%")

            # Action distribution chart
            buy_count = len([t for t in result.trades if t['action'] == 'BUY'])
            sell_count = len([t for t in result.trades if t['action'] == 'SELL'])
            hold_count = len(result.portfolio_values) - buy_count - sell_count

            col1, col2 = st.columns(2)
            with col1:
                fig_actions = go.Figure(data=[go.Pie(
                    labels=['HOLD', 'BUY', 'SELL'],
                    values=[hold_count, buy_count, sell_count],
                    hole=0.4,
                    marker_colors=['#444444', '#22c55e', '#ef4444'],
                )])
                fig_actions.update_layout(
                    template="plotly_dark",
                    paper_bgcolor='rgba(0,0,0,0)',
                    height=200,
                    margin=dict(l=0, r=0, t=30, b=0),
                    title=dict(text="Action Distribution", font=dict(size=12, color='#666')),
                    showlegend=True,
                    legend=dict(font=dict(size=10)),
                )
                st.plotly_chart(fig_actions, use_container_width=True)

            with col2:
                # Trade timing analysis
                if len(result.trades) >= 2:
                    trade_gaps = []
                    for i in range(1, len(result.trades)):
                        gap = result.trades[i]['idx'] - result.trades[i-1]['idx']
                        trade_gaps.append(gap)
                    avg_gap = np.mean(trade_gaps) if trade_gaps else 0

                    st.markdown(f"""
                    <div class='info-box'>
                        <div class='methodology-title'>Trading Frequency</div>
                        <div class='methodology-desc' style='margin-top: 8px;'>
                            Average time between trades: <strong style='color: #fff;'>{avg_gap:.0f} hours</strong><br>
                            ({avg_gap/24:.1f} days)<br><br>
                            Total actions: {len(result.portfolio_values)}<br>
                            Active trades: {len(result.trades)} ({len(result.trades)/len(result.portfolio_values)*100:.1f}%)
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

        # Export section
        st.markdown("<div class='section-header'>Export Results</div>", unsafe_allow_html=True)

        col1, col2, col3 = st.columns([1, 1, 2])
        with col1:
            csv_data = export_backtest_to_csv(result)
            st.download_button(
                label="Download Results (CSV)",
                data=csv_data,
                file_name=f"backtest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with col2:
            # Download portfolio values as JSON
            portfolio_json = pd.DataFrame({
                'step': range(len(result.portfolio_values)),
                'portfolio_value': result.portfolio_values,
            }).to_json(orient='records')
            st.download_button(
                label="Download Portfolio (JSON)",
                data=portfolio_json,
                file_name=f"portfolio_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                use_container_width=True,
            )

        st.markdown("""
        <div class='highlight-box'>
            <p style='color: #888; margin: 0;'>
                Results saved. Go to <strong style='color: #fff;'>Dashboard</strong> to see the full analysis
                with portfolio chart and drawdown visualization.
            </p>
        </div>
        """, unsafe_allow_html=True)


def show_how_it_works():
    """Comprehensive explanation of how the system works with three tabs."""
    st.markdown("# How It Works")

    st.success("**This is REAL machine learning.** Not fake, not simulated results. The neural network actually trains, and you can verify every step.")

    tab_general, tab_training, tab_backtest = st.tabs(["General", "Training", "Backtesting"])

    # ==================== GENERAL TAB ====================
    with tab_general:
        st.markdown("---")
        st.markdown("### System Architecture Overview")

        st.markdown("""
This project implements a **Proximal Policy Optimization (PPO)** agent for autonomous trading.
The system is built with production-grade architecture, using industry-standard libraries and best practices.
""")

        st.markdown("#### Technology Stack")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.info("""
**Deep Learning**
- **PyTorch** - Neural network framework
- **Stable-Baselines3** - RL algorithms
- **Gymnasium** - Environment API
""")
        with col2:
            st.info("""
**Data & Features**
- **Pandas** - Data manipulation
- **NumPy** - Numerical computing
- **TA-Lib** - Technical indicators
""")
        with col3:
            st.info("""
**Interface**
- **Streamlit** - Dashboard UI
- **Plotly** - Interactive charts
- **CCXT** - Exchange API
""")

        st.markdown("#### Project Structure")

        st.code("""trading-ai/
├── app/
│   ├── dashboard.py          # Streamlit UI (this interface)
│   └── engine.py             # Training & backtest orchestration
│
├── src/trading_agent/
│   ├── preprocessing/        # Feature engineering pipeline
│   │   ├── pipeline.py       # Main orchestrator
│   │   ├── transformers.py   # Log-returns, fractional diff
│   │   ├── normalizers.py    # Rolling Z-score normalization
│   │   └── indicators.py     # RSI, MACD, ATR, Bollinger
│   │
│   ├── simulation/           # Trading environment
│   │   ├── trading_env.py    # Gymnasium environment
│   │   ├── action_schemes.py # Discrete/continuous actions
│   │   ├── reward_functions.py # Differential Sharpe, etc.
│   │   └── friction.py       # Costs, slippage, latency
│   │
│   ├── model/                # Neural network
│   │   ├── networks.py       # Actor-Critic MLP
│   │   ├── agent.py          # PPO wrapper
│   │   └── callbacks.py      # Training callbacks
│   │
│   └── evaluation/           # Performance analysis
│       ├── metrics.py        # Sharpe, Sortino, drawdown
│       └── backtester.py     # Walk-forward validation
│
├── models/                   # Saved trained models (.zip)
├── configs/                  # YAML configuration files
└── tests/                    # Unit tests""", language="")

        st.markdown("#### The Neural Network Architecture")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
**Actor Network (Policy)**

| Layer | Description |
|-------|-------------|
| Input | Observation vector (flattened features) |
| Hidden 1 | 64 neurons + ReLU |
| Hidden 2 | 64 neurons + ReLU |
| Output | 3 logits [HOLD, BUY, SELL] |

**During training:** Samples from softmax distribution (exploration)

**During inference:** Picks argmax (exploitation)
""")

        with col2:
            st.markdown("""
**Critic Network (Value)**

| Layer | Description |
|-------|-------------|
| Input | Same observation as Actor |
| Hidden 1 | 64 neurons + ReLU |
| Hidden 2 | 64 neurons + ReLU |
| Output | Single scalar V(s) |

**Used for:** Computing advantages (GAE)

**Effect:** Reduces variance in policy gradient
""")

        st.markdown("#### Why PPO?")

        st.markdown("""
**Proximal Policy Optimization** (Schulman et al., 2017) is the industry standard for continuous
control and has several advantages for trading:

1. **Sample Efficiency** - Uses multiple epochs per batch, extracting more learning from each sample
2. **Stability** - Clipped objective prevents destructive large policy updates
3. **Parallelization** - Naturally supports multiple parallel environments
4. **Simplicity** - Unlike TRPO, doesn't require second-order optimization
""")

        st.markdown("#### Why Cryptocurrency?")

        st.markdown("""
**Current choice: Cryptocurrency (BTC/USDT)**

**Advantages:**
- **24/7 markets** - More data, faster iteration cycles
- **High volatility** - More trading opportunities, clearer signals
- **Free data via CCXT** - No expensive Bloomberg/Reuters subscriptions
- **Low barriers** - Easy to paper trade and test strategies

**Could also work with:**
- **Stocks** - Lower volatility, need market hours handling
- **Forex** - 24/5 markets, lower volatility than crypto
- **Commodities** - Futures markets, different dynamics

The architecture is **asset-agnostic** - the same code works for any time series with OHLCV data.
""")

        st.markdown("#### Academic References")

        st.markdown("""
| Topic | Reference |
|-------|-----------|
| **PPO** | Schulman, J., et al. (2017). "Proximal Policy Optimization Algorithms." arXiv:1707.06347 |
| **Diff. Sharpe** | Moody, J. & Saffell, M. (2001). "Learning to Trade via Direct Reinforcement." IEEE Trans. Neural Networks |
| **Financial ML** | Lopez de Prado, M. (2018). "Advances in Financial Machine Learning." Wiley |
| **Execution** | Almgren, R. & Chriss, N. (2001). "Optimal Execution of Portfolio Transactions." J. Risk |
| **GAE** | Schulman, J., et al. (2015). "High-Dimensional Continuous Control Using GAE." arXiv:1506.02438 |
""")

    # ==================== TRAINING TAB ====================
    with tab_training:
        st.markdown("---")
        st.markdown("### Training Pipeline - Step by Step")

        st.markdown("When you click **Start Training**, here's exactly what happens:")

        # Step 1
        st.markdown("#### Step 1: Data Generation")
        st.caption("`app/engine.py:generate_sample_data()`")

        st.markdown("""
Creates realistic synthetic price data with properties matching real markets:

**GARCH(1,1) Volatility Model:**
""")
        st.code("σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}", language="")
        st.markdown("""
This creates volatility clustering - periods of high volatility followed by more high volatility,
matching the behavior seen in real markets.

**Fat-Tailed Returns (Student-t):** Real market returns have more extreme events than a normal
distribution would predict. We use Student-t distribution with ~5 degrees of freedom.

**Momentum/Mean-Reversion:** Short-term momentum (trends) combined with long-term
mean-reversion, creating realistic price patterns.

> *In production, this is replaced with real data via CCXT from Binance, Kraken, etc.*
""")

        # Step 2
        st.markdown("#### Step 2: Feature Engineering")
        st.caption("`src/trading_agent/preprocessing/pipeline.py`")

        st.markdown("""
Raw OHLCV (Open, High, Low, Close, Volume) data is transformed into features
the neural network can understand:

**1. Stationarity Transform (Log-Returns):**
""")
        st.code("r_t = ln(P_t / P_{t-1})", language="")
        st.markdown("""
Raw prices are non-stationary (trending). Log-returns remove the trend and create
a stationary series that neural networks can learn from. Without this, the network
would memorize price levels instead of learning patterns.

**2. Technical Indicators:**
- **RSI (14):** Relative Strength Index - momentum oscillator [0-100]
- **MACD:** Moving Average Convergence Divergence - trend/momentum
- **ATR (14):** Average True Range - volatility measure
- **Bollinger Bands:** Price relative to rolling mean +/- 2 standard deviations

**3. Rolling Z-Score Normalization:**
""")
        st.code("z_t = (x_t - μ_{t-w:t}) / σ_{t-w:t}", language="")
        st.markdown("""
Each feature is normalized using a rolling window (default 30 periods).
This ensures all features are on similar scales (~[-3, 3]) and prevents features with large
values from dominating.
""")

        # Step 3
        st.markdown("#### Step 3: Environment Creation")
        st.caption("`src/trading_agent/simulation/trading_env.py`")

        st.markdown("""
A Gymnasium-compatible environment that simulates realistic trading:

| Component | Details |
|-----------|---------|
| **State Space** | `(window_size x num_features)` - e.g., (30, 15), flattened to 1D |
| **Action Space** | Discrete: `0=HOLD`, `1=BUY`, `2=SELL` |
| **Transaction costs** | 0.1% per trade (configurable) |
| **Slippage** | 0.05% market impact |
| **Execution delay** | Actions execute at next candle's open |

**Episode Structure:** Each episode is a segment of consecutive candles.
Agent starts with `initial_balance` in cash, 0 position. Episode ends when data is exhausted.
""")

        # Step 4
        st.markdown("#### Step 4: Reward Function - Differential Sharpe Ratio")
        st.caption("`src/trading_agent/simulation/reward_functions.py`")

        st.warning("""
**Why not just use returns as reward?**

Simple return rewards lead to excessive risk-taking. The agent learns to
take huge positions because bigger bets = bigger rewards (sometimes).
""")

        st.markdown("**The Differential Sharpe Ratio** (Moody & Saffell, 2001):")
        st.markdown("Instead of rewarding returns, we reward the *marginal contribution* to the Sharpe ratio:")

        st.code("""dS/dR_t = (B_t · ΔA_t - 0.5 · A_t · ΔB_t) / (B_t - A_t²)^(3/2)

Where:
  A_t = EMA of returns (tracks mean)
  B_t = EMA of squared returns (tracks variance)
  ΔA_t = R_t - A_{t-1}  (surprise in return)
  ΔB_t = R_t² - B_{t-1}  (surprise in squared return)
  η   = decay factor (typically 0.01)""", language="")

        st.markdown("""
- **Positive reward** when a trade improves risk-adjusted return
- **Negative reward** when a trade increases risk without proportional return
- Agent learns to **maximize Sharpe ratio**, not raw returns

A strategy with 20% return and 10% volatility (Sharpe ~2.0) is **better** than
one with 40% return and 40% volatility (Sharpe ~1.0). The differential Sharpe
reward teaches the agent this principle.
""")

        # Step 5
        st.markdown("#### Step 5: PPO Training Loop")
        st.caption("`stable_baselines3.PPO.learn()`")

        st.markdown("The PPO algorithm cycles through these steps:")

        st.markdown("**1. Collect Rollouts** (n_steps x n_envs samples)")
        st.markdown("Run the current policy in parallel environments, collecting `(state, action, reward, next_state, done)` tuples.")

        st.markdown("**2. Compute Advantages (GAE-lambda):**")
        st.code("""δ_t = r_t + γ·V(s_{t+1}) - V(s_t)       # TD error
A_t = Σ (γλ)^l · δ_{t+l}                # GAE advantage""", language="")

        st.markdown("**3. Update Policy** (n_epochs times):")
        st.code("""L_CLIP = E[min(r(θ)·A, clip(r(θ), 1-ε, 1+ε)·A)]
where r(θ) = π_θ(a|s) / π_θ_old(a|s)   # probability ratio""", language="")

        st.markdown("**4. Update Value Function:**")
        st.code("L_VF = (V(s) - V_target)²               # MSE loss", language="")

        st.markdown("""
**Default Hyperparameters:**

| Parameter | Value | Description |
|-----------|-------|-------------|
| learning_rate | 3e-4 | Step size |
| n_steps | 2048 | Steps per rollout |
| batch_size | 64 | Mini-batch size |
| n_epochs | 10 | Epochs per update |
| gamma | 0.99 | Discount factor |
| gae_lambda | 0.95 | GAE smoothing |
| clip_range | 0.2 | PPO clipping (epsilon) |
| ent_coef | 0.01 | Entropy bonus |
""")

        # Step 6
        st.markdown("#### Step 6: Model Serialization")
        st.caption("`models/*.zip`")

        st.markdown("""
The trained model is saved as a `.zip` archive containing:

1. **Policy Network Weights** (`policy.pth`) - The Actor network that decides actions
2. **Value Network Weights** (`value.pth`) - The Critic network
3. **Observation Normalizer** (`obs_rms.pkl`) - Running mean/std from VecNormalize
4. **Hyperparameters** (`data.json`) - All configuration used during training

The preprocessing pipeline is saved separately as `*_pipeline.pkl` to ensure identical
feature transformation at inference.
""")

        st.markdown("#### Understanding Training Metrics")

        st.warning("""
**What to expect during training:**

- **First 10-20%:** Mean reward is negative (-1 to -2). This is NORMAL - the agent is exploring randomly.
- **20-50%:** Reward starts improving, still volatile. Agent is discovering profitable patterns.
- **50-80%:** Reward approaches 0 or slightly positive. Agent has learned to avoid bad trades.
- **80-100%:** Reward stabilizes. If positive, agent found profitable patterns.

If reward is positive from the very start, something is wrong (data leakage, bug, etc.)
""")

    # ==================== BACKTESTING TAB ====================
    with tab_backtest:
        st.markdown("---")
        st.markdown("### Backtesting - Validation Pipeline")

        st.markdown("""
Backtesting runs the trained agent on **data it has never seen** to evaluate real-world performance.
This is the critical test of whether the agent learned generalizable patterns or just memorized training data.
""")

        st.markdown("#### Backtesting Process")

        st.markdown("""
1. **Generate New Data** - Fresh price data with a different random seed than training.
   The agent faces truly unseen market conditions.

2. **Apply Same Preprocessing** - The saved pipeline (`*_pipeline.pkl`) applies identical
   transformations: log-returns, indicators, normalization.

3. **Run Agent in Deterministic Mode** - Unlike training (which samples from the action distribution),
   backtesting uses `deterministic=True` - always picking the most probable action.

4. **Track Portfolio Evolution** - At each step: portfolio value, action taken, trade details.

5. **Compute Performance Metrics** - Sharpe, Sortino, max drawdown, win rate, etc.
""")

        st.markdown("#### Performance Metrics Explained")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Sharpe Ratio**")
            st.code("""Sharpe = (R_p - R_f) / σ_p

R_p = portfolio return
R_f = risk-free rate (usually 0)
σ_p = portfolio volatility""", language="")
            st.markdown("""
| Range | Meaning |
|-------|---------|
| < 0 | Losing money on average |
| 0 - 1 | Marginal risk-adjusted return |
| 1 - 2 | Good performance |
| > 2 | Excellent (rare, verify no bugs) |
""")

            st.markdown("**Maximum Drawdown**")
            st.code("""MDD = max((Peak - Trough) / Peak)""", language="")
            st.markdown("""
| Range | Meaning |
|-------|---------|
| < 10% | Excellent risk control |
| 10-20% | Acceptable |
| 20-30% | High risk |
| > 30% | Very risky strategy |
""")

        with col2:
            st.markdown("**Sortino Ratio**")
            st.code("""Sortino = (R_p - R_f) / σ_downside

σ_downside only counts negative
returns in volatility calculation""", language="")
            st.markdown("""
Like Sharpe but doesn't penalize upside volatility.
Better for asymmetric return distributions.
Generally higher than Sharpe for good strategies.
""")

            st.markdown("**Win Rate & Profit Factor**")
            st.code("""Win Rate = Winning Trades / Total Trades
Profit Factor = Gross Profit / Gross Loss""", language="")
            st.markdown("""
Win rate alone is meaningless without knowing average win vs average loss size.
Profit Factor > 1.5 is generally good.
""")

        st.markdown("#### Benchmark Comparison")

        st.markdown("""
**Why compare to Buy-and-Hold?**

Buy-and-hold is the simplest possible strategy: buy at the start, hold until the end.
Any intelligent trading strategy should beat this baseline, especially after costs.
""")

        st.success("**Alpha = Agent Return - Buy-and-Hold Return**")

        st.markdown("""
- **Alpha > 0:** Agent adds value beyond passive investing
- **Alpha = 0:** Agent is essentially just buy-and-hold with extra costs
- **Alpha < 0:** Agent destroys value (worse than doing nothing)

> *In efficient markets, generating consistent positive alpha is extremely difficult.
Most professional fund managers fail to beat their benchmark consistently.*
""")

        st.markdown("#### Common Backtest Issues")

        col1, col2 = st.columns(2)

        with col1:
            st.error("""
**Overfitting**

**Symptom:** Training reward >> Backtest reward

**Cause:** Agent memorized training patterns that don't generalize

**Fix:** More training data, regularization, early stopping, simpler model
""")

        with col2:
            st.warning("""
**Look-Ahead Bias**

**Symptom:** Unrealistically good results

**Cause:** Using future information in decisions

**Fix:** Verify all features use only past data, check for data leakage
""")

        st.info("""
**Survivorship Bias**

**Issue:** Testing only on assets that exist today ignores delisted/bankrupt ones.
**Impact:** Overly optimistic results because you're only looking at "survivors."
**Mitigation:** Use datasets that include delisted assets, or be aware of this limitation.
""")

        st.markdown("#### Interpreting Results")

        st.markdown("""
**What constitutes "success"?**

**Realistic expectations:**
- Backtest Sharpe > 0.5 with positive alpha: The agent learned something useful
- Backtest similar to training (+/-20%): Good generalization
- Low drawdown (< 20%): Good risk management

**Red flags:**
- Sharpe > 3.0 in backtest: Probably a bug or data issue
- Backtest >> Training: Look-ahead bias likely
- All trades profitable: Something is wrong

> **Remember:** Past performance, even on out-of-sample data, does not guarantee future results.
Markets change, and strategies that worked historically may stop working (regime change, crowding, etc.).
""")


def show_verification():
    """Page to verify the training is real."""
    st.markdown("# Verify It's Real")

    st.success("**Skeptical? Good.** Here's how to verify that the training is real and not just fake numbers.")

    st.markdown("---")

    # Proof 1
    st.markdown("### Proof 1: Check the Saved Model")

    st.markdown("""
After training, a `.zip` file is saved in the `models/` folder.
This is a real PyTorch model. You can verify:
""")

    st.code("""# In Python:
from stable_baselines3 import PPO
model = PPO.load("models/your_model.zip")
print(model.policy)  # Shows neural network architecture
print(model.policy.state_dict().keys())  # Shows weight names

# Check the weights are different from initialization:
for name, param in model.policy.named_parameters():
    print(f"{name}: mean={param.mean():.4f}, std={param.std():.4f}")""", language="python")

    st.markdown("---")

    # Proof 2
    st.markdown("### Proof 2: Watch Training Progress")

    st.markdown("""
During training, the reward typically follows this pattern:

- **First 10-20%:** Random exploration, mean reward is negative (around -1 to -2)
- **20-50%:** Learning begins, reward improves but still volatile
- **50-80%:** Agent finds profitable patterns, reward approaches 0
- **80-100%:** Refinement, reward stabilizes (hopefully positive)
""")

    st.warning("If training showed instant positive rewards from the start, *that* would be suspicious. Real RL starts badly and improves over time.")

    st.markdown("---")

    # Proof 3
    st.markdown("### Proof 3: Backtest on Unseen Data")

    st.markdown("""
The critical test: run the trained model on data it has **never seen**.

When you backtest, we generate *new* random data (different seed).
The agent must generalize from training patterns to this new data.

**What to expect:**
- Backtest performance is usually *worse* than training (this is normal)
- If backtest Sharpe > 0.5, the agent learned something useful
- If backtest matches training too closely, might be overfitting
""")

    st.markdown("---")

    # Proof 4
    st.markdown("### Proof 4: Inspect the Code")

    st.markdown("""
The entire codebase is open. Key files to inspect:

| Component | File | Description |
|-----------|------|-------------|
| **Training logic** | `app/engine.py:train()` | Calls Stable-Baselines3 PPO.learn() |
| **Environment** | `src/trading_agent/simulation/trading_env.py` | Gymnasium env |
| **Reward function** | `src/trading_agent/simulation/reward_functions.py` | Differential Sharpe |
| **Neural network** | `src/trading_agent/model/networks.py` | Actor-Critic MLP |

You can add print statements, logging, or breakpoints anywhere to verify execution.
""")

    st.markdown("---")

    # Proof 5
    st.markdown("### Proof 5: TensorBoard Logs")

    st.markdown("Training logs are saved to `logs/tensorboard/`. Launch TensorBoard to see detailed metrics:")

    st.code("""tensorboard --logdir logs/tensorboard
# Then open http://localhost:6006""", language="bash")

    st.markdown("""
TensorBoard shows:
- **Episode rewards** over time
- **Policy loss** (how much the policy is changing)
- **Value loss** (how accurate value predictions are)
- **Entropy** (exploration vs exploitation balance)
""")

    st.markdown("---")

    # Common Misconceptions
    st.markdown("### Common Misconceptions")

    col1, col2 = st.columns(2)

    with col1:
        st.warning("""
**Misconception: "AI trading always wins"**

**Reality:** No. Most RL trading agents fail to beat buy-and-hold.
This project is about demonstrating the methodology, not promising profits.
Real quant funds spend millions on data, infrastructure, and research.
""")

    with col2:
        st.warning("""
**Misconception: "More training = better"**

**Reality:** No. Overtrained agents memorize training data
and fail on new data. The key is generalization, not memorization.
Watch for training reward >> backtest reward (sign of overfitting).
""")


if __name__ == "__main__":
    main()
