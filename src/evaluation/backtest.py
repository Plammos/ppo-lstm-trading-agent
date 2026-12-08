"""
Backtesting of the trained RL agent
Tests on completely out-of-sample data
"""

import sys
from pathlib import Path
from typing import Any, Dict

# Add the root directory to the path to allow imports
ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from config import ml_params, paths, strategy, trading
from src.core.trading_env import TradingEnv
from src.data import build_features
from src.data.timeframe import annualization_factor_from_step_seconds, infer_step_seconds


def load_data() -> pd.DataFrame:
    """
    Loads OHLCV data for backtesting.

    Returns:
        pd.DataFrame: DataFrame with columns timestamp, open, high, low, close, volume

    Raises:
        FileNotFoundError: If no data file is found
    """
    possible_paths = [
        paths.DATA_PATH,
        "../Machine Learning/Base de Dados/btc_ohlcv_730days.csv",
        "../Base de Dados/btc_ohlcv_730days.csv",
    ]

    for path in possible_paths:
        if os.path.exists(path):
            return pd.read_csv(path)

    raise FileNotFoundError("Data file not found!")


def backtest_agent(
    model_path: str, test_ratio: float = 0.2, deterministic: bool = False
) -> Dict[str, Any]:
    """
    Tests the agent on never-seen data

    Args:
        model_path: Path to the trained model
        test_ratio: Final percentage of the data used for testing
        deterministic: If True, uses argmax (always picks the most probable action).
                       If False (default), uses stochastic sampling (more realistic).

    Note:
        Using deterministic=False is recommended because the model may have a slightly
        higher probability of HOLD than other actions, causing deterministic=True
        to always choose HOLD (0 trades).
    """
    print("=" * 80)
    print("RL AGENT BACKTESTING")
    print("=" * 80)

    # Load data
    print("\nLoading data...")
    df = load_data()

    # Detect the dataset's real timeframe (anti-mismatch with config.TIMEFRAME)
    try:
        step_seconds = infer_step_seconds(df, timestamp_col="timestamp")
        annual_factor = annualization_factor_from_step_seconds(step_seconds, days_per_year=365.0)
        print(
            f"  [TIMEFRAME] Detected from dataset: {int(step_seconds)}s (~{step_seconds/60:.0f}min)"
        )
        print(f"  [TIMEFRAME] config.TIMEFRAME: {getattr(paths, 'TIMEFRAME', None)}")
    except Exception as e:
        step_seconds = None
        annual_factor = None
        print(f"  [TIMEFRAME] Warning: could not infer the dataset timeframe: {e}")

    # Parity with training: compute features on the entire dataset BEFORE the split
    print("\nComputing features (parity with training)...")
    df = build_features(df, feature_list=strategy.FEATURES, drop_na=True)
    print(f"  Total candles with features: {len(df)}")

    # Use the last X% for testing (data never seen in training)
    split_idx = int(len(df) * (1 - test_ratio))
    test_df = df.iloc[split_idx:].copy()

    print(f"Test period: {len(test_df)} candles (~{len(test_df)*15/60/24:.0f} days)")
    print(f"From: {test_df['timestamp'].iloc[0]}")
    print(f"To: {test_df['timestamp'].iloc[-1]}")

    # Load the trained model
    print(f"\nLoading model: {model_path}")

    norm_stats_path = "models/vec_normalize_stats.pkl"
    training_info_path = "models/training_info.json"

    # Check whether normalization was used in training
    import json

    normalization_enabled = True  # Default for compatibility
    if os.path.exists(training_info_path):
        try:
            with open(training_info_path, "r") as f:
                training_info = json.load(f)
                normalization_enabled = training_info.get("normalization_enabled", True)
                print(f"  training_info.json: normalization_enabled={normalization_enabled}")
        except:  # noqa: E722
            pass

    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    # Create the vectorized environment first
    test_env = DummyVecEnv(
        [
            lambda: TradingEnv(
                test_df, use_lstm=ml_params.USE_LSTM, skip_features=True, random_start=False
            )
        ]
    )

    if normalization_enabled and os.path.exists(norm_stats_path):
        try:
            # Load normalization with the training statistics
            test_env = VecNormalize.load(norm_stats_path, test_env)
            test_env.training = False  # CRITICAL: Disable updating the statistics
            test_env.norm_reward = False
            print(f"  Normalization loaded from: {norm_stats_path}")
        except Exception as e:
            print(f"  Warning: Error loading normalization ({e})")
            print(f"  Continuing without normalization")
    else:
        print(f"  [V11.3] Backtest WITHOUT normalization (config.NORMALIZE_OBS=False in training)")

    print(f"  LSTM mode: {config.USE_LSTM}")  # noqa: F821

    # Load model
    model = PPO.load(model_path, env=test_env)

    # Run backtest
    print("\nRunning backtest...")
    obs = test_env.reset()
    done = False
    step_count = 0

    # Track the equity curve (prefer equity_mtm for honest volatility)
    equity_curve = [trading.INITIAL_CAPITAL]
    actions_taken = []
    final_trades = None
    final_capital = trading.INITIAL_CAPITAL
    final_total_profit = 0.0

    while not done:
        # Agent decides the action
        # Note: deterministic=False uses stochastic sampling, more realistic
        action, _ = model.predict(obs, deterministic=deterministic)

        # Execute the action in the VecEnv
        # VecEnv.step() returns: obs, rewards, dones, infos (4 values, not 5!)
        obs, rewards, dones, infos = test_env.step(action)

        # VecEnv returns arrays, take the first element [0]
        done = dones[0]
        info_dict = infos[0]

        # Record equity (MTM) (with a fallback if missing)
        equity_val = info_dict.get("equity_mtm", info_dict.get("capital", None))
        if equity_val is None:
            print(
                f"\n[WARNING] Step {step_count}: info_dict without 'equity_mtm' and without 'capital'"
            )
            print(f"Available keys: {list(info_dict.keys())}")
            # Use the last known value
            equity_curve.append(equity_curve[-1])
        else:
            equity_curve.append(float(equity_val))

        # Record action
        if "action" in info_dict:
            actions_taken.append(info_dict["action"])
        else:
            actions_taken.append("UNKNOWN")

        # CRITICAL: Capture trades BEFORE the auto-reset
        # When the episode ends, DummyVecEnv calls reset() automatically,
        # erasing self.trades. We need to capture it from the info dict!
        if done and "trades" in info_dict:
            final_trades = info_dict["trades"]
            final_capital = info_dict["capital"]
            final_total_profit = info_dict["total_profit"]  # noqa: F841

        step_count += 1

    # Convert trades to a DataFrame and compute metrics
    if final_trades and len(final_trades) > 0:
        trades_df = pd.DataFrame(final_trades)

        total_return = (final_capital - trading.INITIAL_CAPITAL) / trading.INITIAL_CAPITAL * 100
        num_trades = len(final_trades)
        win_rate = (trades_df["profit_pct"] > 0).mean() * 100

        avg_profit = trades_df["profit_pct"].mean()
        max_profit = trades_df["profit_pct"].max()
        max_loss = trades_df["profit_pct"].min()

        # Sharpe Ratio
        if trades_df["profit_pct"].std() > 0:
            sharpe_ratio = trades_df["profit_pct"].mean() / trades_df["profit_pct"].std()
        else:
            sharpe_ratio = 0.0

        metrics = {
            "total_return": total_return,
            "num_trades": num_trades,
            "win_rate": win_rate,
            "avg_profit": avg_profit,
            "max_profit": max_profit,
            "max_loss": max_loss,
            "sharpe_ratio": sharpe_ratio,
        }
    else:
        trades_df = pd.DataFrame()
        metrics = {"total_return": 0.0, "num_trades": 0, "win_rate": 0.0, "sharpe_ratio": 0.0}

    # Show results
    print("\n" + "=" * 80)
    print("BACKTEST RESULTS")
    print("=" * 80)

    print(f"\nOVERALL PERFORMANCE:")
    print(f"  Initial Capital:   ${trading.INITIAL_CAPITAL:,.2f}")
    print(f"  Final Capital:     ${final_capital:,.2f}")
    print(f"  Total Return:      {metrics['total_return']:.2f}%")
    print(f"  Total Steps:       {step_count:,}")

    print(f"\nTRADES:")
    print(f"  Number of Trades: {metrics['num_trades']}")

    if metrics["num_trades"] > 0:
        print(f"  Win Rate:          {metrics['win_rate']:.2f}%")
        print(f"  Average Profit:    {metrics['avg_profit']:.2f}%")
        print(f"  Largest Gain:      {metrics['max_profit']:.2f}%")
        print(f"  Largest Loss:      {metrics['max_loss']:.2f}%")

        print(f"\nRISK/RETURN:")
        print(f"  Sharpe Ratio:      {metrics['sharpe_ratio']:.4f}")
    else:
        print("  [!] Agent did not execute any trades")

    # Compute additional metrics
    if len(trades_df) > 0:
        winning_trades = trades_df[trades_df["profit_pct"] > 0]
        losing_trades = trades_df[trades_df["profit_pct"] <= 0]

        if len(winning_trades) > 0 and len(losing_trades) > 0:
            avg_win = winning_trades["profit_pct"].mean()
            avg_loss = losing_trades["profit_pct"].mean()

            # FIX: Profit Factor = Total Gross Profit / Total Gross Loss
            total_wins = winning_trades["profit_pct"].sum()
            total_losses = abs(losing_trades["profit_pct"].sum())
            profit_factor = total_wins / total_losses if total_losses != 0 else 0

            print(f"  Profit Factor:     {profit_factor:.2f}")
            print(f"  Avg Win:           {avg_win:.2f}%")
            print(f"  Avg Loss:          {avg_loss:.2f}%")

    # Compute drawdown (on equity_mtm)
    equity_series = pd.Series(equity_curve, dtype=float)
    running_max = equity_series.expanding().max()
    drawdown = (equity_series - running_max) / running_max * 100
    max_drawdown = float(drawdown.min())

    print(f"  Max Drawdown:      {max_drawdown:.2f}%")

    # Sharpe (on equity returns), annualization based on the dataset's REAL timeframe
    returns = equity_series.pct_change(fill_method=None).dropna()
    if returns.std() > 0:
        if annual_factor is None:
            # Fallback: assume 1h if it could not be inferred
            annual_factor_local = float(np.sqrt(365 * 24))
        else:
            annual_factor_local = float(annual_factor)
        sharpe_mtm = float((returns.mean() / returns.std()) * annual_factor_local)
    else:
        sharpe_mtm = 0.0

    print(f"  Sharpe (Equity MTM): {sharpe_mtm:.4f}")

    # Action statistics
    from collections import Counter

    action_counts = Counter(actions_taken)
    total_actions = len(actions_taken)

    # Count BUY_LONG, CLOSE_LONG, CLOSE_SHORT, SELL_SHORT
    buy_long_count = action_counts.get("BUY_LONG", 0)
    sell_short_count = action_counts.get("SELL_SHORT", 0)
    close_long_count = action_counts.get("CLOSE_LONG", 0)
    close_short_count = action_counts.get("CLOSE_SHORT", 0)
    catastrophic_stop_count = action_counts.get("CATASTROPHIC_STOP", 0)  # FIX: Counts forced closes
    hold_count = action_counts.get("HOLD", 0)

    total_entries = buy_long_count + sell_short_count
    total_exits = (
        close_long_count + close_short_count + catastrophic_stop_count
    )  # FIX: Includes CATASTROPHIC_STOP

    print(f"\nACTION STATISTICS:")
    print(f"  HOLD:        {hold_count} ({hold_count/total_actions*100:.1f}%)")
    print(f"  BUY_LONG:    {buy_long_count} ({buy_long_count/total_actions*100:.1f}%)")
    print(f"  SELL_SHORT:  {sell_short_count} ({sell_short_count/total_actions*100:.1f}%)")
    print(f"  CLOSE_LONG:  {close_long_count} ({close_long_count/total_actions*100:.1f}%)")
    print(f"  CLOSE_SHORT: {close_short_count} ({close_short_count/total_actions*100:.1f}%)")
    if catastrophic_stop_count > 0:
        print(
            f"  CATASTROPHIC_STOP: {catastrophic_stop_count} ({catastrophic_stop_count/total_actions*100:.1f}%)"
        )
    print(f"  ---")
    print(f"  Total Entries: {total_entries}")
    print(f"  Total Exits:   {total_exits}")

    # Plot results
    plot_results(equity_curve, trades_df, test_df)

    return metrics, trades_df


def plot_results(equity_curve, trades_df, price_df):
    """Plots analysis charts"""
    print("\nGenerating charts...")

    fig, axes = plt.subplots(3, 1, figsize=(15, 12))

    # 1. Equity Curve
    ax = axes[0]
    ax.plot(equity_curve, linewidth=2)
    ax.axhline(y=trading.INITIAL_CAPITAL, color="r", linestyle="--", label="Initial Capital")
    ax.set_title("Equity Curve", fontsize=14, fontweight="bold")
    ax.set_xlabel("Step")
    ax.set_ylabel("Capital ($)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. BTC price with entry/exit signals
    if len(trades_df) > 0:
        ax = axes[1]
        ax.plot(price_df["close"].values, label="BTC Price", alpha=0.7)

        # Mark trades
        for _, trade in trades_df.iterrows():
            entry_step = trade["entry_step"]
            exit_step = trade["exit_step"]

            # Entry (green)
            ax.scatter(
                entry_step,
                trade["entry_price"],
                color="green",
                marker="^",
                s=100,
                zorder=5,
                label="Buy" if _ == 0 else "",
            )

            # Exit (red)
            ax.scatter(
                exit_step,
                trade["exit_price"],
                color="red",
                marker="v",
                s=100,
                zorder=5,
                label="Sell" if _ == 0 else "",
            )

        ax.set_title("BTC Price with Trading Signals", fontsize=14, fontweight="bold")
        ax.set_xlabel("Step")
        ax.set_ylabel("Price ($)")
        ax.legend()
        ax.grid(True, alpha=0.3)

    # 3. Profit Distribution
    if len(trades_df) > 0:
        ax = axes[2]
        profits = trades_df["profit_pct"]
        ax.hist(profits, bins=30, edgecolor="black", alpha=0.7)
        ax.axvline(x=0, color="r", linestyle="--", linewidth=2, label="Break-even")
        ax.axvline(
            x=profits.mean(),
            color="g",
            linestyle="--",
            linewidth=2,
            label=f"Mean: {profits.mean():.2f}%",
        )
        ax.set_title("Profit Distribution per Trade", fontsize=14, fontweight="bold")
        ax.set_xlabel("Profit (%)")
        ax.set_ylabel("Frequency")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save figure
    output_path = "models/backtest_results.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Charts saved to: {output_path}")

    # plt.show()  # Uncomment to display interactively


def main():
    """Main function"""
    model_path = "models/trading_agent_ppo.zip"

    if not os.path.exists(model_path):
        print(f"ERROR: Model not found at {model_path}")
        print("Run 'python train_agent.py' first to train the agent.")
        return

    metrics, trades_df = backtest_agent(model_path, test_ratio=0.2)

    # Save trades to CSV
    if len(trades_df) > 0:
        trades_path = "models/backtest_trades.csv"
        trades_df.to_csv(trades_path, index=False)
        print(f"\nTrades saved to: {trades_path}")

    print("\n" + "=" * 80)
    print("FINAL EVALUATION")
    print("=" * 80)

    # Approval criteria
    if (
        metrics["total_return"] > 5.0
        and metrics["sharpe_ratio"] > 1.0
        and metrics["num_trades"] >= 10
    ):
        print("\n[OK] RESULT: EXCELLENT!")
        print("   The agent is ready for paper trading.")
    elif metrics["total_return"] > 2.0 and metrics["num_trades"] >= 5:
        print("\n[!] RESULT: GOOD")
        print("   The agent shows potential, but needs monitoring.")
    else:
        print("\n[X] RESULT: UNSATISFACTORY")
        print("   Consider retraining with more data or adjusting hyperparameters.")


if __name__ == "__main__":
    main()
