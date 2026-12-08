"""
Strategy Configuration: News-Guarded Baseline (v12)
Reward shaping and risk management rules
"""

# ==============================================================================
# IDENTIFICATION
# ==============================================================================

STRATEGY_NAME = "baseline_v12_news"
STRATEGY_VERSION = "12.0.0"
STRATEGY_DESCRIPTION = """
Iteration 12.0: ELITE NEWS GUARD
Base V11.3 + Protection against high-impact news.
- Blocks new entries during events.
- Preemptive closing of open positions.
- Dynamic Trailing Stop: Protects profits and reduces Drawdown.
- Hold Agility: More sensitive bag-holding penalty (-0.5%).
- GPS Macro: EMA 800 (1H) + S&P 500 Correlation kept intact.
"""

# ==============================================================================
# TECHNICAL FEATURES
# ==============================================================================

# Features that will be computed and provided to the agent
FEATURES = [
    "returns_1",
    "returns_2",
    "returns_3",  # Immediate Price Action
    "slope_ema7",  # Momentum direction
    "dist_ema7_20",
    "dist_ema20_200",  # Trend alignment
    "dist_ema200h4",  # GPS Macro (4H context)
    "dist_p_poc",
    "dist_p_vah",
    "dist_p_val",  # Volume Profile (POC + Value Area)
    "vol_rel",
    "atr_rel",  # Energy and Volatility
    "hour_sin",
    "hour_cos",  # Daily Seasonality
    "day_sin",
    "day_cos",  # Weekly Seasonality
    "spx_returns_1",
    "spx_returns_4",  # Macro: SP500 Momentum
    "spx_dist_ema200",  # Macro: SP500 Trend
    "btc_spx_corr",  # Macro: BTC-SP500 Correlation
    "news_danger",  # V12: News Alert
    "minutes_to_news",  # V12: News countdown
]

# ==============================================================================
# REWARD SHAPING (Asymmetric Multipliers)
# ==============================================================================

# Base multiplier (compatibility with old code)
REWARD_SCALING = 1.0

# Multipliers for profit/loss (SYMMETRIC)
PROFIT_MULTIPLIER = 1.0  # V11.2+ PURIST: Organic 1:1 reward
LOSS_MULTIPLIER = 1.0  # V11.2+ PURIST: Organic 1:1 loss

# Scaling Factors (V10/V11)
ENTRY_FEE_SCALING = 0.5  # Reduces fee impact on entry
UNREALIZED_SCALING = 0.01  # V11.3: Increased (0.005 -> 0.01) to encourage holding profits
PROGRESSIVE_PENALTY_CAP = -1.0  # Cap for the bag-holding penalty

# Penalties
HOLD_PENALTY = -0.0001  # V11.2+: Nearly neutral, only as a technical tie-breaker
INVALID_ACTION_PENALTY = -0.5

# Bonuses
CLOSE_BONUS = 0.0
MIN_PROFIT_FOR_BONUS = 0.005

# ==============================================================================
# A. SIDEWAYS MARKET FILTER (Value Analysis)
# ==============================================================================

# ADX threshold kept for logging only
CHOPPY_MARKET_THRESHOLD = 30.0

# Penalty zeroed to let the agent learn organically via POC/Value Area
CHOPPY_MARKET_PENALTY = 0.0

# ==============================================================================
# B. SENSE OF URGENCY (Progressive Anti-Bag-Holding)
# ==============================================================================

# Loss threshold at which HOLD starts being penalized
# V11.3: -0.5% to signal discomfort earlier
HOLDING_LOSS_THRESHOLD = -0.005

# BASE penalty per step while holding a losing position
HOLDING_LOSS_PENALTY = -0.02  # Initial value

# Penalty Growth Factor (Progressive)
# Penalty = Base * (Growth_Factor ^ Steps_In_Distress)
# V11.3: 1.02 (Increased from 1.01 to force preventive exits)
HOLDING_LOSS_GROWTH_FACTOR = 1.02

# ==============================================================================
# C. DYNAMIC PROTECTORS (V11.3 Precision Exit)
# ==============================================================================

# Enables Trailing Stop in the environment (V11.2 was False/None)
ENABLE_TRAILING_STOP = True
TRAILING_STOP_ACTIVATION_PCT = 2.5  # Activates at +2.5%
TRAILING_STOP_DISTANCE_PCT = 2.5  # 2.5% distance from the peak

# Enables catastrophic stop loss
ENABLE_CATASTROPHIC_STOP = True

# Catastrophic loss threshold (UNIFIED across train and test)
# -5% (margin for normal volatility)
CATASTROPHIC_LOSS_PCT = -5.0

# Penalty when the catastrophic stop is hit
# V11.2+: -5.0 to match the actual -5% loss (Total Purism)
CATASTROPHIC_PENALTY = -5.0

# ==============================================================================
# D. NEWS GUARD (V12)
# ==============================================================================
ENABLE_NEWS_GUARD = True
NEWS_EXIT_REASON = "NEWS_GUARD"

# ==============================================================================
# LEGACY (kept for compatibility)
# ==============================================================================

ENABLE_STOP_LOSS = False  # Technical stop disabled (uses CATASTROPHIC_STOP)
STOP_LOSS_PCT = -2.5  # Technical stop loss threshold (if ENABLE_STOP_LOSS=True)
MAX_HOLD_REWARD = 0.1  # Maximum reward per step while holding a profit
MAX_HOLDING_TIME = 200  # Maximum steps holding a position
STOP_LOSS_PENALTY = -3.0  # Penalty when the stop loss is hit

# Take Profit (optional; disabled by default)
ENABLE_TAKE_PROFIT = False
TAKE_PROFIT_PCT = 5.0  # V11.3: Increased to 5.0% (if ENABLE_TAKE_PROFIT=True)
