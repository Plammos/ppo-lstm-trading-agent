"""
Configuration Module - Unified Import

IMPORTANT: Maintains backward compatibility with legacy code
that imports 'from src.core import config'

Recommended usage (new code):
    from config import paths, trading, ml_params, strategy, live

Legacy usage (old code still works):
    from src.core import config
    config.DATA_PATH  # Still works!
"""

# ==============================================================================
# IMPORT ALL MODULES
# ==============================================================================

from . import live, ml_params, paths, strategy, trading

# From live.py
from .live import (
    BINANCE_API_KEY,
    BINANCE_API_SECRET,
    BINANCE_TESTNET,
    ENABLE_ALERTS,
    MAX_DAILY_LOSS_PCT,
    MAX_DRAWDOWN_PCT,
    MAX_POSITION_TIME_HOURS,
    PROD_CHECK_INTERVAL,
    PROD_SYMBOL,
    PROD_TIMEFRAME,
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHAT_ID,
)

# From ml_params.py
from .ml_params import (
    CLIP_OBS,
    EARLY_STOP_PATIENCE,
    EVAL_FREQ,
    LOOKBACK_WINDOW,
    LSTM_FEATURES_DIM,
    LSTM_HIDDEN_SIZE,
    LSTM_NUM_LAYERS,
    MAX_STEPS_PER_EPISODE,
    MIN_DELTA,
    MIN_REWARD_THRESHOLD,
    N_ENVS,
    NORMALIZATION_GAMMA,
    NORMALIZE_OBS,
    NORMALIZE_REWARD,
    PPO_CONFIG,
    SAVE_FREQ,
    TOTAL_TIMESTEPS,
    USE_LSTM,
)

# From paths.py
from .paths import (
    DATA_DIR,
    DATA_PATH,
    LOG_DIR,
    LOGS_DIR,
    MODELS_DIR,
    PRODUCTION_MODEL_PATH,
    PRODUCTION_NORM_PATH,
    PROJECT_ROOT,
    TENSORBOARD_LOG,
    TIMEFRAME,
    VERBOSE_LEVEL,
)

# From strategy.py
from .strategy import (
    CATASTROPHIC_LOSS_PCT,
    CATASTROPHIC_PENALTY,
    CHOPPY_MARKET_PENALTY,
    CHOPPY_MARKET_THRESHOLD,
    CLOSE_BONUS,
    ENABLE_CATASTROPHIC_STOP,
    ENABLE_STOP_LOSS,
    FEATURES,
    HOLD_PENALTY,
    HOLDING_LOSS_PENALTY,
    HOLDING_LOSS_THRESHOLD,
    INVALID_ACTION_PENALTY,
    LOSS_MULTIPLIER,
    MAX_HOLDING_TIME,
    MIN_PROFIT_FOR_BONUS,
    PROFIT_MULTIPLIER,
    REWARD_SCALING,
    STOP_LOSS_PCT,
    STOP_LOSS_PENALTY,
    STRATEGY_NAME,
    STRATEGY_VERSION,
)

# From trading.py
from .trading import (
    BACKTEST_END_DATE,
    BACKTEST_START_DATE,
    INITIAL_CAPITAL,
    LEVERAGE,
    POSITION_SIZE,
    SLIPPAGE,
    TRADING_FEE,
)

# ==============================================================================
# BACKWARD COMPATIBILITY: Export all variables to the root namespace
# ==============================================================================
# Allows 'from src.core import config' and 'config.DATA_PATH' to keep working


# ==============================================================================
# COMPATIBILITY WITH src.core.config (Legacy)
# ==============================================================================

# Allows 'from src.core.config import DATA_PATH' to keep working
# Creates aliases for old names that changed:

# Old: MAX_DAILY_LOSS → New: MAX_DAILY_LOSS_PCT
MAX_DAILY_LOSS = MAX_DAILY_LOSS_PCT

# Old: MAX_POSITION_TIME → New: MAX_POSITION_TIME_HOURS * 3600
MAX_POSITION_TIME = MAX_POSITION_TIME_HOURS * 3600

# Old: MAX_DRAWDOWN → New: MAX_DRAWDOWN_PCT
MAX_DRAWDOWN = MAX_DRAWDOWN_PCT

# ==============================================================================
# METADATA
# ==============================================================================

__version__ = "6.0.0"
__all__ = [
    # Modules
    "paths",
    "trading",
    "ml_params",
    "strategy",
    "live",
    # All exported variables (for backward compatibility)
    # ... (full list omitted for brevity)
]
