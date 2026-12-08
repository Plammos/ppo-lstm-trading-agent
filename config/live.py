"""
Paper-trading / testnet settings.

SCOPE: this project supports backtesting, paper trading and exchange *testnet*
only. It does NOT support real-money trading: there is no code path that sends
live orders, and the real (production) exchange mode has been removed.
API keys, safety limits and alerts below are for testnet / paper trading.
"""

import os

from dotenv import load_dotenv

# Load environment variables from the .env file
load_dotenv()

# ==============================================================================
# BINANCE API (TESTNET ONLY)
# ==============================================================================

# API keys (ALWAYS use environment variables, NEVER hardcode them).
# Use keys generated for the Binance TESTNET only.
BINANCE_API_KEY = os.getenv("BINANCE_API_KEY", "")
BINANCE_API_SECRET = os.getenv("BINANCE_API_SECRET", "")

# Testnet is the only supported mode. It is a constant and cannot be disabled.
BINANCE_TESTNET = True

if os.getenv("BINANCE_TESTNET", "true").lower() != "true":
    raise ValueError(
        "Real (non-testnet) trading is not supported. "
        "This project only supports backtest, paper trading and testnet."
    )

# Validation (prevents running without configuration).
# IMPORTANT: do not pollute training (SubprocVecEnv) with warnings from multiple processes.
# To enable the warning, set:
#   $env:WARN_MISSING_BINANCE_KEYS="1"  (PowerShell)
if os.getenv("WARN_MISSING_BINANCE_KEYS", "0") == "1":
    if not BINANCE_API_KEY or not BINANCE_API_SECRET:
        import warnings

        warnings.warn(
            "Binance testnet API keys are not configured! "
            "Set BINANCE_API_KEY and BINANCE_API_SECRET in the .env file",
            RuntimeWarning,
        )

# ==============================================================================
# TRADING PARAMETERS
# ==============================================================================

# Trading pair
PROD_SYMBOL = "BTCUSDT"  # No slash (Binance convention)

# Candle timeframe
PROD_TIMEFRAME = "1h"  # 1 hour (must match training)

# Check interval (in seconds)
PROD_CHECK_INTERVAL = 3600  # 1 hour (1 candle)

# ==============================================================================
# SAFETY LIMITS (Circuit Breakers)
# ==============================================================================

# Maximum daily loss (stops the bot)
MAX_DAILY_LOSS_PCT = -5.0  # -5% in a day -> STOP trading

# Maximum time in a position (in hours)
MAX_POSITION_TIME_HOURS = 48  # 48h -> force-close the position

# Maximum cumulative drawdown (since the start of the run)
MAX_DRAWDOWN_PCT = -15.0  # -15% -> STOP trading until manual review

# Maximum trades per day (prevents overtrading)
MAX_TRADES_PER_DAY = 10

# ==============================================================================
# ALERTS AND NOTIFICATIONS
# ==============================================================================

# Enables the alert system
ENABLE_ALERTS = True

# Telegram
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# Events that trigger alerts
ALERT_ON_TRADE_OPEN = True
ALERT_ON_TRADE_CLOSE = True
ALERT_ON_STOP_LOSS = True
ALERT_ON_DAILY_LOSS_LIMIT = True
ALERT_ON_ERROR = True

# ==============================================================================
# LOGGING
# ==============================================================================

# Log level for paper/testnet runs (DEBUG, INFO, WARNING, ERROR)
LIVE_LOG_LEVEL = "INFO"

# Save log to file
SAVE_LIVE_LOG_TO_FILE = True

# Log rotation (in days)
LOG_RETENTION_DAYS = 30

# ==============================================================================
# PERFORMANCE TRACKING
# ==============================================================================

# Save trades to CSV for analysis
SAVE_TRADES_TO_CSV = True

# Metrics save interval (in seconds)
METRICS_SAVE_INTERVAL = 300  # 5 minutes

# ==============================================================================
# DRY RUN MODE (simulation without sending orders)
# ==============================================================================

# Defaults to True: simulate trades without sending any order to the exchange.
DRY_RUN = os.getenv("DRY_RUN", "true").lower() == "true"

# If DRY_RUN=True, print the orders that WOULD be executed
VERBOSE_DRY_RUN = True
