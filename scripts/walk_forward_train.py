"""
Walk-Forward Training Script
Trains on 1-year windows and tests on the following 6 months

Usage:
  python scripts/walk_forward_train.py --window 1 --hours 2
  python scripts/walk_forward_train.py --all --hours 2
"""

import sys
import os
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import json
import argparse

# Add the root directory to the path
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from config import paths
from src.core import config


def get_windows(df: pd.DataFrame):
    """
    Defines train/test windows based on the available data.
    
    Window: Train 1 year -> Test the following 6 months
    
    Returns:
        List of dicts with train_start, train_end, test_start, test_end
    """
    df['ts'] = pd.to_datetime(df['timestamp'])
    
    # Group by year to understand the distribution
    by_year = df.groupby(df['ts'].dt.year).agg({
        'ts': ['min', 'max', 'count']
    })
    by_year.columns = ['start', 'end', 'count']
    
    print("\n[DATASET] Distribution by year:")
    for year, row in by_year.iterrows():
        print(f"  {year}: {row['count']} candles ({row['start'].strftime('%Y-%m-%d')} a {row['end'].strftime('%Y-%m-%d')})")
    
    windows = []
    years = sorted(by_year.index.tolist())
    
    # Window 1: Train 2021-2022 -> Test H1/2023
    if 2021 in years and 2022 in years and 2023 in years:
        windows.append({
            'name': 'Window 1: 2021-2022 -> H1/2023',
            'train_start': '2021-01-01',
            'train_end': '2022-12-31',
            'test_start': '2023-01-01',
            'test_end': '2023-06-30'
        })
    
    # Window 2: Train 2021-2023 -> Test H1/2024
    if 2021 in years and 2023 in years and 2024 in years:
        windows.append({
            'name': 'Window 2: 2021-2023 -> H1/2024',
            'train_start': '2021-01-01',
            'train_end': '2023-12-31',
            'test_start': '2024-01-01',
            'test_end': '2024-06-30'
        })
    
    # Window 3: Train 2021-2024 -> Test H1/2025
    if 2021 in years and 2024 in years and 2025 in years:
        windows.append({
            'name': 'Window 3: 2021-2024 -> H1/2025',
            'train_start': '2021-01-01',
            'train_end': '2024-12-31',
            'test_start': '2025-01-01',
            'test_end': '2025-06-30'
        })
    
    # Window 4 (Rolling): Train 2023-2024 -> Test H2/2025
    if 2023 in years and 2024 in years and 2025 in years:
        windows.append({
            'name': 'Window 4: 2023-2024 -> H2/2025',
            'train_start': '2023-01-01',
            'train_end': '2024-12-31',
            'test_start': '2025-07-01',
            'test_end': '2025-12-31'
        })
    
    return windows


def filter_df_by_date(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Filters a DataFrame by date range"""
    df = df.copy()
    df['ts'] = pd.to_datetime(df['timestamp'])
    mask = (df['ts'] >= start) & (df['ts'] <= end)
    return df[mask].drop(columns=['ts']).reset_index(drop=True)


def train_window(window: dict, hours: float, output_dir: str):
    """
    Trains a model on a specific window.
    
    Args:
        window: Dict with train_start, train_end, test_start, test_end
        hours: Training duration in hours
        output_dir: Directory to save the model
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
    from stable_baselines3.common.callbacks import CallbackList
    from src.core.trading_env import TradingEnv
    from src.data import build_features
    from src.models.lstm_policy import get_lstm_policy_kwargs
    
    # Import callbacks from train.py
    sys.path.insert(0, str(ROOT_DIR / 'src' / 'training'))
    from train import TimeLimitCallback, EntropyScheduleCallback
    
    print(f"\n{'='*80}")
    print(f"WALK-FORWARD: {window['name']}")
    print(f"{'='*80}")
    print(f"Train: {window['train_start']} to {window['train_end']}")
    print(f"Test:  {window['test_start']} to {window['test_end']}")
    print(f"Duration: {hours}h")
    
    # Load and filter data
    print("\n[1/4] Loading data...")
    df = pd.read_csv(paths.DATA_PATH)
    
    train_df = filter_df_by_date(df, window['train_start'], window['train_end'])
    test_df = filter_df_by_date(df, window['test_start'], window['test_end'])
    
    print(f"  Train: {len(train_df)} candles")
    print(f"  Test:  {len(test_df)} candles")
    
    if len(train_df) < 1000:
        print(f"  [ERROR] Insufficient training data ({len(train_df)} < 1000)")
        return None
    
    # Compute features
    print("\n[2/4] Computing features...")
    train_df = build_features(train_df, feature_list=config.FEATURES, drop_na=True)
    test_df = build_features(test_df, feature_list=config.FEATURES, drop_na=True)
    
    print(f"  Train after features: {len(train_df)} candles")
    print(f"  Test after features:  {len(test_df)} candles")
    
    # Create environments using the centralized factory
    print("\n[3/4] Creating environments...")
    from src.utils import create_train_vec_env, create_test_vec_env
    train_env = create_train_vec_env(train_df, n_envs=4, seed=42)
    val_env = create_test_vec_env(test_df)
    
    # Configura LSTM
    lstm_policy_kwargs = get_lstm_policy_kwargs(
        lstm_hidden_size=config.LSTM_HIDDEN_SIZE,
        num_lstm_layers=config.LSTM_NUM_LAYERS,
        features_dim=config.LSTM_FEATURES_DIM,
        sequence_length=config.LOOKBACK_WINDOW,
        n_market_features=len(config.FEATURES),
    )
    
    # Merge with optimizer_kwargs
    if 'policy_kwargs' in config.PPO_CONFIG and 'optimizer_kwargs' in config.PPO_CONFIG['policy_kwargs']:
        lstm_policy_kwargs['optimizer_kwargs'] = config.PPO_CONFIG['policy_kwargs']['optimizer_kwargs']
    
    # Create model
    print("\n[4/4] Creating PPO model...")
    ppo_config = config.PPO_CONFIG.copy()
    ppo_config.pop('policy_kwargs', None)
    ppo_config['ent_coef'] = config.ENT_START
    
    model = PPO(
        **ppo_config,
        env=train_env,
        policy_kwargs=lstm_policy_kwargs,
        tensorboard_log=f"{output_dir}/tensorboard"
    )
    
    # Callbacks
    time_callback = TimeLimitCallback(max_hours=hours)
    entropy_callback = EntropyScheduleCallback(
        max_hours=hours,
        start_ent_coef=config.ENT_START,
        end_ent_coef=config.ENT_END,
        verbose=0
    )
    
    callbacks = CallbackList([time_callback, entropy_callback])
    
    # Treina
    print(f"\n{'='*60}")
    print("STARTING TRAINING")
    print(f"{'='*60}")
    
    start_time = datetime.now()
    
    try:
        model.learn(
            total_timesteps=100_000_000,
            callback=callbacks,
            progress_bar=False,
            reset_num_timesteps=True,
            tb_log_name=window['name'].replace(' ', '_').replace(':', ''),
            log_interval=1
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    
    training_time = datetime.now() - start_time
    
    # Save model
    window_name = window['name'].replace(' ', '_').replace(':', '').replace('->', '_to_')
    model_path = f"{output_dir}/model_{window_name}.zip"
    model.save(model_path)
    print(f"\nModel saved to: {model_path}")
    
    # Run backtest
    print(f"\n{'='*60}")
    print("BACKTEST")
    print(f"{'='*60}")
    
    obs = val_env.reset()
    done = False
    trades = []
    
    while not done:
        action, _ = model.predict(obs, deterministic=False)
        obs, rewards, dones, infos = val_env.step(action)
        done = dones[0]
        if done and 'trades' in infos[0]:
            trades = infos[0]['trades']
    
    # Compute metrics
    if len(trades) > 0:
        trades_df = pd.DataFrame(trades)
        win_rate = (trades_df['profit_pct'] > 0).mean() * 100
        
        wins = trades_df[trades_df['profit_pct'] > 0]['profit_pct'].sum()
        losses = abs(trades_df[trades_df['profit_pct'] <= 0]['profit_pct'].sum())
        pf = wins / losses if losses > 0 else 0
        
        total_return = trades_df['profit_pct'].sum()
    else:
        win_rate = 0
        pf = 0
        total_return = 0
    
    results = {
        'window': window['name'],
        'train_candles': len(train_df),
        'test_candles': len(test_df),
        'training_hours': training_time.total_seconds() / 3600,
        'timesteps': model.num_timesteps,
        'num_trades': len(trades),
        'win_rate': win_rate,
        'profit_factor': pf,
        'total_return': total_return
    }
    
    print(f"\nResultados:")
    print(f"  Trades:        {len(trades)}")
    print(f"  Win Rate:      {win_rate:.1f}%")
    print(f"  Profit Factor: {pf:.2f}")
    print(f"  Total Return:  {total_return:.2f}%")
    
    # Save results
    results_path = f"{output_dir}/results_{window_name}.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Cleanup
    train_env.close()
    val_env.close()
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Walk-Forward Training")
    parser.add_argument("--window", type=int, help="Window number (1-4)")
    parser.add_argument("--all", action="store_true", help="Run all windows")
    parser.add_argument("--hours", type=float, default=2.0, help="Training hours per window")
    parser.add_argument("--output", type=str, default="models/walk_forward", help="Output directory")
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    os.makedirs(f"{args.output}/tensorboard", exist_ok=True)
    
    # Load data to define windows
    print("="*80)
    print("WALK-FORWARD VALIDATION")
    print("="*80)
    
    df = pd.read_csv(paths.DATA_PATH)
    windows = get_windows(df)
    
    print(f"\nAvailable windows:")
    for i, w in enumerate(windows, 1):
        print(f"  {i}. {w['name']}")
    
    if args.window:
        if args.window < 1 or args.window > len(windows):
            print(f"\nERROR: Window {args.window} does not exist. Use --window 1 to {len(windows)}")
            return
        
        windows_to_run = [windows[args.window - 1]]
    elif args.all:
        windows_to_run = windows
    else:
        print("\nERROR: Specify --window N or --all")
        return
    
    # Run training
    all_results = []
    for window in windows_to_run:
        result = train_window(window, args.hours, args.output)
        if result:
            all_results.append(result)
    
    # Final summary
    if len(all_results) > 1:
        print(f"\n{'='*80}")
        print("WALK-FORWARD SUMMARY")
        print(f"{'='*80}")
        
        for r in all_results:
            print(f"\n{r['window']}:")
            print(f"  Trades: {r['num_trades']}, WR: {r['win_rate']:.1f}%, PF: {r['profit_factor']:.2f}")
        
        avg_pf = np.mean([r['profit_factor'] for r in all_results if r['num_trades'] > 0])
        avg_wr = np.mean([r['win_rate'] for r in all_results if r['num_trades'] > 0])
        
        print(f"\nOverall average:")
        print(f"  Profit Factor: {avg_pf:.2f}")
        print(f"  Win Rate: {avg_wr:.1f}%")
    
    print("\nWalk-Forward complete!")


if __name__ == "__main__":
    main()
