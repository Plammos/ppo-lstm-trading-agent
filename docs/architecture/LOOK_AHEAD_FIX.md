# Look-Ahead Bias Fix - Iteration 7

## Problem Detected

**Symptoms:**
- Training: Win Rate 89.5%, Profit Factor 22.1, +$1.2M
- Backtest: Win Rate 40%, Profit Factor 0.15, -0.06%

**Root Cause:**
The agent was "seeing the future": it had access to the current candle's `close` price BEFORE making the trade decision. Since the `close` is only known at the END of the candle, this is impossible in real trading.

## Fixes Applied

### 1. `_get_observation()` - Observation uses CLOSED candles

**Before:**
```python
# LSTM: Included the current candle (with future close)
end_idx = self.current_step + 1  # BUG: Includes current step

# MLP: Used the current candle
value = self.df.loc[self.current_step, feature]  # BUG
```

**After:**
```python
# LSTM: Closed candles only (up to step-1)
end_idx = self.current_step  # Exclusive - does not include current_step

# MLP: Uses the previous closed candle
obs_step = max(0, self.current_step - 1)
value = self.df.loc[obs_step, feature]
```

### 2. `step()` - Execution uses the 'open' price (not 'close')

**Before:**
```python
current_price = self.df.loc[self.current_step, 'close']  # BUG
```

**After:**
```python
execution_price = self.df.loc[self.current_step, 'open']  # CORRETO
```

### 3. `reset()` - Initial step adjusted

**Before:**
```python
self.current_step = self.lookback_window - 1  # Step 49
```

**After:**
```python
self.current_step = self.lookback_window  # Step 50
```

### 4. Unrealized P&L in the observation

**Before:**
```python
current_price = self.df.loc[self.current_step, 'close']  # Leaked the future
```

**After:**
```python
obs_price = self.df.loc[self.current_step, 'open']  # Price available
```

## New Temporal Logic

```
Candle:    [0]  [1]  [2]  ...  [49]  [50]  [51]
                              ↑      ↑
                              │      │
                              │      └─ current_step
                              │         - Execution at the 'open'
                              │         - Decision based on [0:50)
                              │
                              └─ Last visible CLOSED candle
```

**Flow:**
1. Agent observes candles [0:50) = 50 CLOSED candles
2. Agent makes a decision (BUY/SELL/HOLD)
3. Trade executes at the `open` of candle 50
4. Step advances to 51
5. Repeat

## Expected Result After Retraining

- Win Rate: **Drops from 89% to 40-55%** (realistic!)
- Profit Factor: **Drops from 22 to 0.8-1.5**
- ep_rew_mean: **Takes longer to rise** (real learning)

**THIS IS GOOD!** It means the agent stopped "cheating" and started learning real market patterns.

## Validation

```bash
# 82 tests passed after the fix
python -m pytest tests/ -v

# Check metrics after retraining:
# - Realistic Win Rate (40-55%)
# - Low Profit Factor but > 1.0 if the strategy works
```

## Date

- **Fix applied:** 2024-12-XX
- **Files modified:** `src/core/trading_env.py`
- **Tests:** 82 passed ✅
