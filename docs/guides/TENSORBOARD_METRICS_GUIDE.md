# 📊 TensorBoard Metrics Guide - Iteration 6 News-Guarded Baseline (v12) (v2.0)

## Overview

Iteration 6 implements **COMPLETE granular observability** through custom TensorBoard metrics to validate the agent's selective behavior.

**VERSION 2.0** adds:
- 📈 Quant metrics (Sharpe, Sortino, Calmar, Expectancy)
- 💰 Real PnL in USD and ROI%
- ⚔️ Separate LONG vs SHORT analysis
- 🔄 Streak tracking (consecutive wins/losses)
- 🎯 Action Entropy (behavior diversity)

## 🎯 How to Access

```bash
cd "Reinforcement Learning"
tensorboard --logdir=logs/tensorboard
# Open: http://localhost:6006
```

---

## 📈 METRICS STRUCTURE v2.0

### 💰 **PNL/** (Profit & Loss - NEW!)

| Metric | Description | Target |
|---------|-----------|--------|
| `pnl/episode_pnl_usd` | Episode PnL in USD | > $0 |
| `pnl/episode_roi_pct` | Episode ROI% | > 0% |
| `pnl/cumulative_pnl_usd` | Cumulative training PnL | Increasing |
| `pnl/avg_trade_pnl_usd` | Average PnL per trade | > $0 |
| `pnl/global_trades_count` | Total trades in training | Info |

---

### 📈 **PERFORMANCE/** (Quant Metrics - NEW!)

| Metric | Description | Target |
|---------|-----------|--------|
| `performance/sharpe_ratio` | Risk-adjusted return (annualized) | > 1.0 |
| `performance/sortino_ratio` | Sharpe using downside volatility | > 1.5 |
| `performance/calmar_ratio` | Return / MaxDrawdown | > 2.0 |
| `performance/profit_factor` | Total Wins / Total Losses | > 1.5 |
| `performance/expectancy` | Expected value per trade | > 0.5% |
| `performance/risk_reward_ratio` | Avg Win / |Avg Loss| | > 1.5 |

**Sharpe Ratio Interpretation:**
- < 0.5 = Poor
- 0.5-1.0 = Acceptable
- 1.0-2.0 = Good
- > 2.0 = Excellent

---

### 📉 **RISK/** (Risk Management)

| Metric | Description | Target |
|---------|-----------|--------|
| `risk/max_drawdown_pct` | Largest drop from peak | > -5% |
| `risk/avg_drawdown_pct` | Average drawdown (NEW!) | > -2% |
| `risk/max_consecutive_wins` | Longest winning streak (NEW!) | Info |
| `risk/max_consecutive_losses` | Longest losing streak (NEW!) | < 3 |
| `risk/recovery_factor` | Total Return / MaxDD (NEW!) | > 2.0 |

---

### 🎯 **TRADES/** (Trade Analysis)

| Metric | Description | Target |
|---------|-----------|--------|
| `trades/total_trades` | Count in the episode | 5-15 |
| `trades/win_rate` | % of winners | 60-80% |
| `trades/avg_win_pct` | Average gain | > 1% |
| `trades/avg_loss_pct` | Average loss | > -2% |
| `trades/avg_trade_duration` | Average duration in candles | > 20 |
| `trades/trades_per_1000_steps` | Frequency (NEW!) | 0.5-2.0 |

---

### ⚔️ **LONG_VS_SHORT/** (Analysis by Direction - NEW!)

| Metric | Description | Target |
|---------|-----------|--------|
| `long_vs_short/long_trade_count` | Trades LONG | ~50% |
| `long_vs_short/short_trade_count` | Trades SHORT | ~50% |
| `long_vs_short/long_win_rate` | Win rate LONG | > 50% |
| `long_vs_short/short_win_rate` | Win rate SHORT | > 50% |
| `long_vs_short/long_avg_pnl` | Average LONG PnL | > 0% |
| `long_vs_short/short_avg_pnl` | Average SHORT PnL | > 0% |

**Usage**: Detect the agent's directional bias (only goes LONG? SHORT fails?)

---

### 🤖 **BEHAVIOR/** (Agent Behavior)

| Metric | Description | Target |
|---------|-----------|--------|
| `behavior/exposure_rate` | % of time in a position | < 40% |
| `behavior/hold_pct` | % HOLD actions | > 50% |
| `behavior/action_entropy` | Action diversity (NEW!) | 0.5-1.2 |
| `behavior/choppy_entry_pct` | Entries in sideways market | < 10% |
| `behavior/buy_long_pct` | % BUY_LONG actions | Info |
| `behavior/close_pct` | % CLOSE actions | Info |
| `behavior/sell_short_pct` | % SELL_SHORT actions | Info |

**Action Entropy:**
- 0 = Repetitive agent (only takes 1 action)
- ~1.4 = Maximum diversity (4 equally likely actions)
- **Target: 0.5-1.2** (diverse but not random)

---

### 🛡️ **EXITS/** (Exit Analysis)

| Metric | Description | Target |
|---------|-----------|--------|
| `exits/voluntary_close_pct` | Voluntary closes | > 70% |
| `exits/catastrophic_stop_pct` | Catastrophic stops (-3%) | < 5% |
| `exits/stop_loss_pct` | Technical stop loss | ~0% |
| `exits/max_time_exit_pct` | Timeout | ~0% |

---

## 🔄 **ROLLOUT/** (Aggregated Averages)

Rollout metrics show **averages** over several episodes at the end of each cycle:

```
rollout/roi_pct_mean
rollout/sharpe_ratio_mean
rollout/sharpe_ratio_min
rollout/sharpe_ratio_max
rollout/profit_factor_mean
rollout/expectancy_mean
rollout/max_drawdown_mean
rollout/max_consec_losses_mean
rollout/exposure_rate_mean
rollout/avg_trade_duration_mean
rollout/voluntary_close_pct_mean
rollout/catastrophic_stop_pct_mean
```

---

## 🎯 Validation Checklist - News-Guarded Baseline v2.0

### CRITICAL Metrics (Priority 1)

| Metric | Target | Weight |
|---------|--------|------|
| `performance/sharpe_ratio` | > 1.0 | ⭐⭐⭐ |
| `pnl/cumulative_pnl_usd` | Increasing | ⭐⭐⭐ |
| `risk/max_drawdown_pct` | > -5% | ⭐⭐⭐ |
| `exits/catastrophic_stop_pct` | < 5% | ⭐⭐⭐ |

### IMPORTANT Metrics (Priority 2)

| Metric | Target | Weight |
|---------|--------|------|
| `performance/profit_factor` | > 1.5 | ⭐⭐ |
| `trades/win_rate` | 60-80% | ⭐⭐ |
| `behavior/exposure_rate` | < 40% | ⭐⭐ |
| `trades/avg_loss_pct` | > -2% | ⭐⭐ |

### SECONDARY Metrics (Monitor)

| Metric | Target | Weight |
|---------|--------|------|
| `behavior/action_entropy` | 0.5-1.2 | ⭐ |
| `long_vs_short/short_win_rate` | > 50% | ⭐ |
| `risk/max_consecutive_losses` | < 3 | ⭐ |

---

## 🔍 Troubleshooting v2.0

### Problem: `sharpe_ratio < 0`
**Cause**: Negative average return or high volatility
**Solution**: 
- Check `pnl/episode_pnl_usd` (should be positive)
- Increase `LOSS_MULTIPLIER` to penalize losses more

### Problem: `short_win_rate < 30%` but `long_win_rate > 60%`
**Cause**: Agent did not learn the SHORT mechanics
**Diagnosis**: Run `test_consistency.py` to verify the formulas
**Solution**: Bug fixed in Iteration 6.1

### Problem: `action_entropy < 0.3`
**Cause**: Repetitive agent (e.g., only takes HOLD)
**Solution**: Increase `ent_coef` in PPO from 0.05 to 0.1

### Problem: `max_consecutive_losses > 5`
**Cause**: Losing streak is not triggering stops
**Solution**: Check whether `CATASTROPHIC_STOP` is enabled

### Problem: `trades_per_1000_steps > 5`
**Cause**: Overtrading (paying too much in fees)
**Solution**: Increase `CHOPPY_MARKET_PENALTY` from -0.5 to -1.0

---

## 📌 Console Output (Verbose=1)

Every 50 episodes, you will see:

```
================================================================================
📊 [TradingMetrics v2.0] Summary of 50 episodes
================================================================================
  💰 Total PnL:                 $1,234.56
  📈 Trades per Episode:       8.2 (total: 410)
  🎯 Avg Win Rate:            67.3%
  ⏱️  Avg Duration:              32.1 candles
  📊 Avg Exposure Rate:       28.4%
  🔢 Episodes Completed:     150
  💵 Cumulative Training PnL:  $5,678.90
================================================================================
```

---

## 🚀 Quick Guide: Interpreting Results

### ✅ Good Signs
- `sharpe_ratio` increasing over training
- `cumulative_pnl_usd` increasing
- `catastrophic_stop_pct` decreasing
- `exposure_rate` stabilizing < 40%

### ⚠️ Warning Signs
- `sharpe_ratio` negative for many episodes
- `max_consecutive_losses > 4`
- `short_win_rate` << `long_win_rate` (directional bias)
- `action_entropy` very low (< 0.2)
