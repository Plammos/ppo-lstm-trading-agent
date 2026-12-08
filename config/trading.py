"""
Trading Configuration (Fees, Capital, Position Sizing)
Strategy-agnostic parameters
"""

# ==============================================================================
# CAPITAL AND POSITION
# ==============================================================================

# Initial capital for backtesting/training
INITIAL_CAPITAL = 100000  # USD (increased to avoid depletion)

# Fixed position size
POSITION_SIZE = 0.01  # BTC por trade

# Leverage (1 = no leverage)
LEVERAGE = 1

# ==============================================================================
# TRANSACTION COSTS
# ==============================================================================

# Trading fee (Binance Futures)
TRADING_FEE = 0.0004  # 0.04% per side (entry + exit = ~0.08% total)

# Estimated slippage (difference between expected and executed price)
SLIPPAGE = 0.0001  # 0.01% (conservative)

# ==============================================================================
# BACKTESTING
# ==============================================================================

# Start/end dates (None = use the entire dataset)
BACKTEST_START_DATE = None  # None = use the final 20% of the dataset
BACKTEST_END_DATE = None
