import pandas as pd
import numpy as np

df = pd.read_csv('models/backtest_trades.csv')

# Compute holding time
df['holding_time'] = df['exit_step'] - df['entry_step']

print('='*80)
print('PROBLEM AND PATTERN ANALYSIS')
print('='*80)

# 1. Very long trades
long_trades = df[df['holding_time'] > 500]
print(f'\n[PROBLEM 1: VERY LONG TRADES]')
print(f'  Trades with holding > 500 steps: {len(long_trades)}')
if len(long_trades) > 0:
    print(f'  Avg profit of these trades: {long_trades["profit_pct"].mean():.2f}%')
    print(f'  Worst 3:')
    worst_long = long_trades.nsmallest(3, 'profit_pct')
    for _, trade in worst_long.iterrows():
        print(f'    {trade["type"]} holding {int(trade["holding_time"])} steps: {trade["profit_pct"]:.2f}%')

# 2. Largest loss
worst_trade = df.nsmallest(1, 'profit_pct').iloc[0]
print(f'\n[PROBLEM 2: LARGEST LOSS]')
print(f'  Type: {worst_trade["type"]}')
print(f'  Entry: ${worst_trade["entry_price"]:,.2f}')
print(f'  Exit: ${worst_trade["exit_price"]:,.2f}')
print(f'  Holding: {int(worst_trade["holding_time"])} steps (~{worst_trade["holding_time"]*15/60/24:.1f} days)')
print(f'  Loss: {worst_trade["profit_pct"]:.2f}%')
print(f'  Forced close: {worst_trade["forced_close"]}')

# 3. Win rate by type
print(f'\n[BEHAVIOR BY TYPE]')
for trade_type in ['LONG', 'SHORT']:
    type_df = df[df['type'] == trade_type]
    if len(type_df) > 0:
        win_rate = (type_df['profit_pct'] > 0).sum() / len(type_df) * 100
        avg_profit = type_df['profit_pct'].mean()
        avg_holding = type_df['holding_time'].mean()

        print(f'  {trade_type}:')
        print(f'    Count: {len(type_df)}')
        print(f'    Win rate: {win_rate:.1f}%')
        print(f'    Avg profit: {avg_profit:.3f}%')
        print(f'    Avg holding: {avg_holding:.1f} steps (~{avg_holding*15/60:.1f}h)')

# 4. Small gains
small_wins = df[(df['profit_pct'] > 0) & (df['profit_pct'] < 0.5)]
print(f'\n[PROBLEM 3: TOO MANY SMALL GAINS]')
print(f'  Trades with 0% < profit < 0.5%: {len(small_wins)} ({len(small_wins)/len(df)*100:.1f}%)')
print(f'  Total contribution: ${small_wins["profit_usd"].sum():.2f}')
print(f'  Avg profit: {small_wins["profit_pct"].mean():.3f}%')

# 5. Risk/Reward
wins = df[df['profit_pct'] > 0]
losses = df[df['profit_pct'] <= 0]

if len(wins) > 0 and len(losses) > 0:
    avg_win = wins['profit_pct'].mean()
    avg_loss = abs(losses['profit_pct'].mean())
    rr_ratio = avg_win / avg_loss

    print(f'\n[PROBLEM 4: UNBALANCED RISK/REWARD]')
    print(f'  Avg win: {avg_win:.3f}%')
    print(f'  Avg loss: {avg_loss:.3f}%')
    print(f'  R/R ratio: {rr_ratio:.2f}')

    status = 'RUIM (< 1.5)' if rr_ratio < 1.5 else 'OK (>= 1.5)'
    print(f'  Status: {status}')

    # To be profitable with this R/R, it needs:
    breakeven_wr = (1 / (1 + rr_ratio)) * 100
    current_wr = len(wins) / len(df) * 100

    print(f'  Win rate required for breakeven: {breakeven_wr:.1f}%')
    print(f'  Current win rate: {current_wr:.1f}%')
    print(f'  Safety margin: {current_wr - breakeven_wr:.1f}%')

print('\n' + '='*80)
