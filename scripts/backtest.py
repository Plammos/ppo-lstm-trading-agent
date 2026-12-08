"""
Unified Backtest - Replaces backtest_6months.py and backtest_h1_2025.py
Usage:
  python scripts/backtest.py --period H1_2025
  python scripts/backtest.py --period 6months
  python scripts/backtest.py --start 2025-01-01 --end 2025-06-30
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
import json
from collections import Counter

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from config import paths, trading, strategy, ml_params
from src.core.trading_env import TradingEnv
from src.data import build_features
from src.utils import create_test_vec_env
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize


# Predefined periods
PERIODS = {
    'H1_2025': {'start': '2025-01-01', 'end': '2025-06-30', 'name': 'H1/2025'},
    'H2_2025': {'start': '2025-07-01', 'end': '2025-12-31', 'name': 'H2/2025'},
    '6months': {'candles': 6 * 30 * 24, 'name': 'Last 6 months'},
    '3months': {'candles': 3 * 30 * 24, 'name': 'Last 3 months'},
    '2024': {'start': '2024-01-01', 'end': '2024-12-31', 'name': '2024'},
}


def filter_data(df: pd.DataFrame, period: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """Filters data by the specified period"""
    df = df.copy()
    
    if period and period in PERIODS:
        p = PERIODS[period]
        if 'candles' in p:
            return df.tail(p['candles']).reset_index(drop=True)
        else:
            df['ts'] = pd.to_datetime(df['timestamp'])
            mask = (df['ts'] >= p['start']) & (df['ts'] <= p['end'])
            return df[mask].drop(columns=['ts']).reset_index(drop=True)
    elif start and end:
        df['ts'] = pd.to_datetime(df['timestamp'])
        mask = (df['ts'] >= start) & (df['ts'] <= end)
        return df[mask].drop(columns=['ts']).reset_index(drop=True)
    else:
        # Default: last 20%
        split_idx = int(len(df) * 0.8)
        return df.iloc[split_idx:].reset_index(drop=True)


def run_backtest(test_df: pd.DataFrame, model_path: str, deterministic: bool = False):
    """Runs the backtest and returns metrics"""
    
    # Create the environment using the factory
    test_env = create_test_vec_env(test_df)
    
    # Normalization (V11)
    if ml_params.NORMALIZE_OBS:
        # Try to load stats from the same folder as the model
        model_dir = Path(model_path).parent
        norm_path = model_dir / "vec_normalize_stats.pkl"
        
        if norm_path.exists():
            print(f"  Applying normalization (VecNormalize): {norm_path}")
            test_env = VecNormalize.load(str(norm_path), test_env)
            test_env.training = False
            test_env.norm_reward = False
        else:
            print(f"  [WARNING] NORMALIZE_OBS=True but {norm_path} not found!")
    
    # Load model
    model = PPO.load(model_path, env=test_env)
    
    # Run
    obs = test_env.reset()
    done = False
    equity_curve = [trading.INITIAL_CAPITAL]
    actions = []
    step = 0
    
    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, rewards, dones, infos = test_env.step(action)
        done = dones[0]
        info = infos[0]
        
        equity = info.get('equity_mtm', info.get('capital', equity_curve[-1]))
        equity_curve.append(float(equity))
        actions.append(info.get('action', 'UNKNOWN'))
        step += 1
    
    trades = info.get('trades', [])
    final_capital = info.get('capital', equity_curve[-1])
    
    test_env.close()
    
    return {
        'equity_curve': equity_curve,
        'actions': actions,
        'trades': trades,
        'final_capital': final_capital,
        'steps': step
    }


def calculate_metrics(results: dict) -> dict:
    """Computes performance metrics"""
    trades = results['trades']
    equity_curve = results['equity_curve']
    actions = results['actions']
    
    metrics = {
        'initial_capital': trading.INITIAL_CAPITAL,
        'final_capital': results['final_capital'],
        'total_return': (results['final_capital'] / trading.INITIAL_CAPITAL - 1) * 100,
        'num_trades': len(trades),
        'steps': results['steps']
    }
    
    if len(trades) > 0:
        trades_df = pd.DataFrame(trades)
        wins = trades_df[trades_df['profit_pct'] > 0]
        losses = trades_df[trades_df['profit_pct'] <= 0]
        
        metrics['win_rate'] = len(wins) / len(trades) * 100
        
        total_wins = wins['profit_pct'].sum() if len(wins) > 0 else 0
        total_losses = abs(losses['profit_pct'].sum()) if len(losses) > 0 else 0
        metrics['profit_factor'] = total_wins / total_losses if total_losses > 0 else 0
        
        if len(wins) > 0:
            metrics['avg_win'] = wins['profit_pct'].mean()
        if len(losses) > 0:
            metrics['avg_loss'] = losses['profit_pct'].mean()
    
    # Drawdown
    equity_s = pd.Series(equity_curve)
    running_max = equity_s.expanding().max()
    drawdown = (equity_s - running_max) / running_max * 100
    metrics['max_drawdown'] = drawdown.min()
    
    # Action distribution
    action_counts = Counter(actions)
    total = len(actions)
    metrics['action_distribution'] = {
        a: action_counts.get(a, 0) / total * 100 
        for a in ['HOLD', 'BUY_LONG', 'SELL_SHORT', 'CLOSE_LONG', 'CLOSE_SHORT']
    }
    
    return metrics


def print_results(metrics: dict, period_name: str):
    """Prints formatted results"""
    print("\n" + "="*60)
    print(f"RESULTS - {period_name}")
    print("="*60)
    
    print(f"\n[CAPITAL]")
    print(f"  Initial: ${metrics['initial_capital']:,.2f}")
    print(f"  Final:   ${metrics['final_capital']:,.2f}")
    print(f"  Return:  {metrics['total_return']:.2f}%")
    
    print(f"\n[TRADES]")
    print(f"  Total: {metrics['num_trades']}")
    
    if metrics['num_trades'] > 0:
        print(f"  Win Rate: {metrics['win_rate']:.1f}%")
        print(f"  Profit Factor: {metrics.get('profit_factor', 0):.2f}")
        if 'avg_win' in metrics:
            print(f"  Avg Win: {metrics['avg_win']:.2f}%")
        if 'avg_loss' in metrics:
            print(f"  Avg Loss: {metrics['avg_loss']:.2f}%")
    else:
        print("  [!] No trades executed")
    
    print(f"\n[RISK]")
    print(f"  Max Drawdown: {metrics['max_drawdown']:.2f}%")
    
    print(f"\n[ACTIONS]")
    for action, pct in metrics['action_distribution'].items():
        print(f"  {action}: {pct:.1f}%")


def save_results(results: dict, metrics: dict, output_dir: str, period_name: str):
    """Saves results to files"""
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Trades CSV
    if len(results['trades']) > 0:
        trades_path = f"{output_dir}/backtest_{period_name}_trades.csv"
        pd.DataFrame(results['trades']).to_csv(trades_path, index=False)
        print(f"\nTrades saved: {trades_path}")
    
    # Metrics JSON
    metrics_clean = {k: v for k, v in metrics.items() if k != 'action_distribution'}
    metrics_clean['action_distribution'] = metrics['action_distribution']
    metrics_path = f"{output_dir}/backtest_{period_name}_metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(metrics_clean, f, indent=2)
    
    # Plot
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(results['equity_curve'])
    ax.axhline(y=trading.INITIAL_CAPITAL, color='r', linestyle='--', alpha=0.5)
    pf = metrics.get('profit_factor', 0)
    wr = metrics.get('win_rate', 0)
    ax.set_title(f"Equity Curve - {period_name} (PF: {pf:.2f}, WR: {wr:.1f}%)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Capital ($)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = f"{output_dir}/backtest_{period_name}.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Plot saved: {plot_path}")


def main():
    parser = argparse.ArgumentParser(description="Backtest Unificado")
    parser.add_argument("--period", type=str, choices=list(PERIODS.keys()),
                       help="Predefined period (H1_2025, 6months, etc)")
    parser.add_argument("--start", type=str, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, help="End date (YYYY-MM-DD)")
    parser.add_argument("--model", type=str, default="models/trading_agent_ppo.zip",
                       help="Model path")
    parser.add_argument("--deterministic", action="store_true",
                       help="Use deterministic policy")
    parser.add_argument("--output", type=str, default="models",
                       help="Output directory")
    args = parser.parse_args()
    
    print("="*60)
    print("UNIFIED BACKTEST")
    print("="*60)
    
    # Determine period
    if args.period:
        period_name = PERIODS[args.period]['name']
    elif args.start and args.end:
        period_name = f"{args.start}_to_{args.end}"
    else:
        period_name = "default_20pct"
    
    # Load data
    print(f"\n[1/4] Loading data...")
    df = pd.read_csv(paths.DATA_PATH)
    print(f"  Total: {len(df)} candles")
    
    # Filter period
    test_df = filter_data(df, args.period, args.start, args.end)
    print(f"  Period: {period_name}")
    print(f"  Candles: {len(test_df)}")
    
    # Features
    print(f"\n[2/4] Computing features...")
    test_df = build_features(test_df, feature_list=strategy.FEATURES, drop_na=True)
    print(f"  After features: {len(test_df)}")
    
    # Backtest
    print(f"\n[3/4] Running backtest...")
    results = run_backtest(test_df, args.model, args.deterministic)
    
    # Metrics
    print(f"\n[4/4] Computing metrics...")
    metrics = calculate_metrics(results)
    
    # Output
    print_results(metrics, period_name)
    save_results(results, metrics, args.output, period_name.replace('/', '_'))
    
    # Evaluation
    print("\n" + "="*60)
    if metrics['num_trades'] == 0:
        print("[X] PASSIVE AGENT - 0 trades")
    elif metrics.get('profit_factor', 0) > 1.5 and metrics.get('win_rate', 0) > 55:
        print("[✓] EXCELLENT!")
    elif metrics.get('profit_factor', 0) > 1.0 and metrics['num_trades'] > 10:
        print("[~] GOOD - Potential")
    else:
        print("[X] UNSATISFACTORY")


if __name__ == "__main__":
    main()
