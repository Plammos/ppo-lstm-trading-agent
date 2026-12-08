"""
Path and Directory Structure Configuration
Separated to make deployment to different environments easier
"""

from pathlib import Path

# ==============================================================================
# DIRECTORY STRUCTURE
# ==============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

# ==============================================================================
# DATA
# ==============================================================================

# Raw data
RAW_DATA_DIR = DATA_DIR / "raw"
DATA_PATH = str(RAW_DATA_DIR / "btc_ohlcv_1825days.csv")  # Iteration 4: 1825 days

# Processed data (computed features)
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Live data cache
LIVE_DATA_DIR = DATA_DIR / "live"

# Data timeframe
TIMEFRAME = "1h"  # 1 hour per candle

# ==============================================================================
# MODELS
# ==============================================================================

# Production (model in use for live trading)
PRODUCTION_MODEL_DIR = MODELS_DIR / "production"
PRODUCTION_MODEL_PATH = str(PRODUCTION_MODEL_DIR / "trading_agent_ppo.zip")
PRODUCTION_NORM_PATH = str(PRODUCTION_MODEL_DIR / "vec_normalize_stats.pkl")

# Staging (model under test before going to production)
STAGING_MODEL_DIR = MODELS_DIR / "staging"
STAGING_MODEL_PATH = str(STAGING_MODEL_DIR / "trading_agent_ppo.zip")
STAGING_NORM_PATH = str(STAGING_MODEL_DIR / "vec_normalize_stats.pkl")

# Experiments (training models)
EXPERIMENTS_DIR = MODELS_DIR / "experiments"

# ==============================================================================
# LOGS
# ==============================================================================

# TensorBoard
TENSORBOARD_LOG_DIR = LOGS_DIR / "tensorboard"
TENSORBOARD_LOG = str(TENSORBOARD_LOG_DIR)

# Training logs
TRAINING_LOG_DIR = LOGS_DIR / "training"

# Live trading logs
LIVE_LOG_DIR = LOGS_DIR / "live"

# General
LOG_DIR = str(LOGS_DIR)
VERBOSE_LEVEL = 1  # 0=silent, 1=info, 2=debug

# ==============================================================================
# AUTOMATIC DIRECTORY CREATION
# ==============================================================================


def ensure_directories():
    """Create the required directories if they do not exist"""
    dirs_to_create = [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        LIVE_DATA_DIR,
        PRODUCTION_MODEL_DIR,
        STAGING_MODEL_DIR,
        EXPERIMENTS_DIR,
        TENSORBOARD_LOG_DIR,
        TRAINING_LOG_DIR,
        LIVE_LOG_DIR,
    ]

    for directory in dirs_to_create:
        directory.mkdir(parents=True, exist_ok=True)


# Create directories on import
ensure_directories()
