"""
Complete analysis of training results
Compares training vs validation metrics to detect overfitting
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from tensorboard.backend.event_processing import event_accumulator

def analyze_tensorboard_complete(log_dir="logs/tensorboard"):
    """Complete analysis of the TensorBoard logs"""
    
    print("="*80)
    print("COMPLETE ANALYSIS OF TRAINING RESULTS")
    print("="*80)
    
    # Find the most recent run
    runs = [d for d in os.listdir(log_dir) if os.path.isdir(os.path.join(log_dir, d))]
    if not runs:
        print("[ERROR] No run found!")
        return None
    
    latest_run = sorted(runs)[-1]
    run_path = os.path.join(log_dir, latest_run)
    
    print(f"\n[INFO] Analisando run: {latest_run}")
    print(f"   Path: {run_path}\n")
    
    # Load TensorBoard events
    ea = event_accumulator.EventAccumulator(run_path)
    ea.Reload()
    
    print(f"[OK] Tags disponiveis: {len(ea.Tags()['scalars'])} metricas\n")
    
    results = {}
    
    # ========================================================================
    # 1. REWARD METRICS (Training vs Validation)
    # ========================================================================
    print("="*80)
    print("1. REWARD (Training vs Validation)")
    print("="*80)
    
    # Training reward (rollout)
    if 'rollout/ep_rew_mean' in ea.Tags()['scalars']:
        train_events = ea.Scalars('rollout/ep_rew_mean')
        train_values = [e.value for e in train_events]
        train_steps = [e.step for e in train_events]
        
        results['train_reward'] = {
            'initial': train_values[0] if train_values else None,
            'final': train_values[-1] if train_values else None,
            'best': max(train_values) if train_values else None,
            'worst': min(train_values) if train_values else None,
            'mean': np.mean(train_values) if train_values else None,
            'count': len(train_values)
        }
        
        print(f"\n[TRAINING] rollout/ep_rew_mean:")
        print(f"   Initial value: {train_values[0]:.4f}" if train_values else "   N/A")
        print(f"   Final value:   {train_values[-1]:.4f}" if train_values else "   N/A")
        print(f"   Best value:  {max(train_values):.4f}" if train_values else "   N/A")
        print(f"   Mean:          {np.mean(train_values):.4f}" if train_values else "   N/A")
        print(f"   Records:       {len(train_values)}")
    
    # Validation reward (eval)
    if 'eval/mean_reward' in ea.Tags()['scalars']:
        eval_events = ea.Scalars('eval/mean_reward')
        eval_values = [e.value for e in eval_events]
        eval_steps = [e.step for e in eval_events]
        
        results['eval_reward'] = {
            'initial': eval_values[0] if eval_values else None,
            'final': eval_values[-1] if eval_values else None,
            'best': max(eval_values) if eval_values else None,
            'worst': min(eval_values) if eval_values else None,
            'mean': np.mean(eval_values) if eval_values else None,
            'count': len(eval_values)
        }
        
        print(f"\n[VALIDACAO] eval/mean_reward:")
        print(f"   Initial value: {eval_values[0]:.4f}" if eval_values else "   N/A")
        print(f"   Final value:   {eval_values[-1]:.4f}" if eval_values else "   N/A")
        print(f"   Best value:  {max(eval_values):.4f}" if eval_values else "   N/A")
        print(f"   Mean:          {np.mean(eval_values):.4f}" if eval_values else "   N/A")
        print(f"   Records:       {len(eval_values)}")
        
        # OVERFITTING ANALYSIS
        if train_values and eval_values:
            train_final = train_values[-1]
            eval_final = eval_values[-1]
            gap = train_final - eval_final
            
            print(f"\n[OVERFITTING] Analise:")
            print(f"   Train-Validation Gap: {gap:.4f}")
            if gap > 2.0:
                print(f"   [ERROR] SEVERE OVERFITTING detected! (gap > 2.0)")
            elif gap > 1.0:
                print(f"   [WARNING] Possible overfitting (gap > 1.0)")
            else:
                print(f"   [OK] Acceptable gap (gap <= 1.0)")
    
    # ========================================================================
    # 2. TRADING METRICS (Profit Factor, Win Rate, Sharpe)
    # ========================================================================
    print("\n" + "="*80)
    print("2. TRADING METRICS")
    print("="*80)
    
    trading_metrics = [
        'performance/profit_factor',
        'trades/win_rate',
        'performance/sharpe_ratio',
        'pnl/episode_pnl_usd',
        'pnl/episode_roi_pct'
    ]
    
    for metric_tag in trading_metrics:
        if metric_tag in ea.Tags()['scalars']:
            events = ea.Scalars(metric_tag)
            values = [e.value for e in events]
            
            metric_name = metric_tag.split('/')[-1]
            print(f"\n[METRIC] {metric_name.upper()}:")
            print(f"   Initial value: {values[0]:.4f}" if values else "   N/A")
            print(f"   Final value:   {values[-1]:.4f}" if values else "   N/A")
            print(f"   Mean:          {np.mean(values):.4f}" if values else "   N/A")
            print(f"   Best:          {max(values) if 'loss' not in metric_name else min(values):.4f}" if values else "   N/A")
            
            results[metric_name] = {
                'initial': values[0] if values else None,
                'final': values[-1] if values else None,
                'mean': np.mean(values) if values else None,
                'best': max(values) if 'loss' not in metric_name else min(values) if values else None
            }
        else:
            print(f"\n[ERROR] {metric_tag}: NOT FOUND")
    
    # ========================================================================
    # 3. LOSS AND CONVERGENCE
    # ========================================================================
    print("\n" + "="*80)
    print("3. LOSS AND CONVERGENCE")
    print("="*80)
    
    if 'train/loss' in ea.Tags()['scalars']:
        loss_events = ea.Scalars('train/loss')
        loss_values = [e.value for e in loss_events]
        
        print(f"\n[LOSS] Training:")
        print(f"   Initial loss: {loss_values[0]:.6f}")
        print(f"   Final loss:   {loss_values[-1]:.6f}")
        
        loss_change = ((loss_values[-1] - loss_values[0]) / loss_values[0]) * 100
        print(f"   Change:       {loss_change:+.2f}%")
        
        if loss_change < -10:
            print(f"   [OK] Loss improved significantly")
        elif loss_change < 0:
            print(f"   [OK] Loss improved slightly")
        elif loss_change < 10:
            print(f"   [WARNING] Loss worsened slightly")
        else:
            print(f"   [ERROR] Loss worsened significantly (possible problem)")
        
        # Stability
        if len(loss_values) > 10:
            tail_values = loss_values[-len(loss_values)//10:]
            volatility = np.std(tail_values) / np.mean(tail_values) if np.mean(tail_values) > 0 else 0
            
            print(f"\n   Stability (last 10%):")
            print(f"   Coef. of Variation: {volatility:.4f}")
            if volatility < 0.05:
                print(f"   [OK] CONVERGED (low volatility)")
            elif volatility < 0.15:
                print(f"   [WARNING] STABILIZING")
            else:
                print(f"   [ERROR] UNSTABLE (still learning)")
    
    # ========================================================================
    # 4. SUMMARY AND CONCLUSIONS
    # ========================================================================
    print("\n" + "="*80)
    print("4. SUMMARY AND CONCLUSIONS")
    print("="*80)
    
    # Load training information
    training_info_path = "models/training_info.json"
    if os.path.exists(training_info_path):
        import json
        with open(training_info_path, 'r') as f:
            training_info = json.load(f)
        
        print(f"\n[DURATION] Training:")
        print(f"   Time: {training_info.get('training_duration_hours', 0):.2f} hours")
        print(f"   Timesteps: {training_info.get('total_timesteps', 0):,}")
        print(f"   Timesteps/hour: {training_info.get('timesteps_per_hour', 0):,}")
    
    # Check whether the reward became positive
    if train_values:
        positive_count = sum(1 for v in train_values if v > 0)
        print(f"\n[REWARD]:")
        if positive_count > 0:
            print(f"   [OK] Reward was positive in {positive_count}/{len(train_values)} records")
        else:
            print(f"   [ERROR] Reward never became positive (max: {max(train_values):.4f})")
    
    # Check profit factor
    if 'profit_factor' in results and results['profit_factor']['final']:
        pf = results['profit_factor']['final']
        print(f"\n[PROFIT FACTOR]:")
        print(f"   Final value: {pf:.2f}")
        if pf > 1.5:
            print(f"   [OK] Excellent (> 1.5)")
        elif pf > 1.2:
            print(f"   [OK] Good (> 1.2)")
        elif pf > 1.0:
            print(f"   [WARNING] Acceptable (> 1.0)")
        else:
            print(f"   [ERROR] Poor (< 1.0) - not profitable")
    
    # Check win rate
    if 'win_rate' in results and results['win_rate']['final']:
        wr = results['win_rate']['final']
        print(f"\n[WIN RATE]:")
        print(f"   Final value: {wr:.2f}%")
        if wr > 60:
            print(f"   [OK] Excellent (> 60%)")
        elif wr > 55:
            print(f"   [OK] Good (> 55%)")
        elif wr > 50:
            print(f"   [WARNING] Acceptable (> 50%)")
        else:
            print(f"   [ERROR] Poor (< 50%)")
    
    print("\n" + "="*80)
    
    return results


if __name__ == "__main__":
    try:
        results = analyze_tensorboard_complete()
    except Exception as e:
        print(f"\n[ERROR] Failed to analyze logs: {e}")
        import traceback
        traceback.print_exc()

