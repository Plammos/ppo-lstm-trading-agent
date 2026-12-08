"""
Machine Learning Hyperparameters (PPO, LSTM, Training) - V11 MACRO
Optimized for high performance and capturing global sentiment
"""

# ==============================================================================
# AMBIENTE (Observation Space)
# ==============================================================================

# Observation window size (lookback)
LOOKBACK_WINDOW = 48  # V11: Increased to 48 (2 days) for better macro context

# Maximum steps per episode
MAX_STEPS_PER_EPISODE = 10000  # Anti-overfitting: longer episodes

# ==============================================================================
# LSTM (Temporal Features)
# ==============================================================================

# Enables LSTM to process temporal sequences
USE_LSTM = True

# LSTM hidden state size
LSTM_HIDDEN_SIZE = 128

# Number of stacked LSTM layers
LSTM_NUM_LAYERS = 2

# Output dimension of the feature extractor
LSTM_FEATURES_DIM = 256

# ==============================================================================
# PPO (Proximal Policy Optimization)
# ==============================================================================

PPO_CONFIG = {
    "policy": "MlpPolicy",  # Uses MlpPolicy with a custom LSTM feature extractor
    "learning_rate": 1e-4,  # Reduced (v11.1) for stability
    "n_steps": 4096,  # Increased (v10.1) for higher FPS and to dilute learning time
    "batch_size": 1024,  # Increased (v10.1) for better GPU utilization
    "n_epochs": 7,  # Slightly reduced (v10.1) to speed up the update phase
    # Discount factor (long-term view)
    # 0.98 favors swing trades over scalping
    "gamma": 0.98,
    # GAE lambda (advantage estimation)
    "gae_lambda": 0.95,
    # Clipping range (stability)
    "clip_range": 0.2,
    # Entropy coefficient (initial value, adjusted by schedule)
    "ent_coef": 0.10,
    # Value function coefficient
    "vf_coef": 0.5,
    # Gradient clipping (stability)
    "max_grad_norm": 0.5,
    # Verbose
    "verbose": 1,
    # L2 Regularization (anti-overfitting)
    "policy_kwargs": {"optimizer_kwargs": {"weight_decay": 1e-3}},  # Combats overfitting
}

# ==============================================================================
# TRAINING
# ==============================================================================

# Total timesteps to train
TOTAL_TIMESTEPS = 20_000_000  # 20M timesteps

# Logging frequency (Stable-Baselines3)
# - Controls how often SB3 "dumps" the logs (console/TensorBoard).
# - High values can give the impression of "no metrics" in TensorBoard early in training.
LOG_INTERVAL = 1

# Evaluation frequency (in timesteps)
EVAL_FREQ = 10000  # Detects overfitting early

# Checkpoint saving frequency
SAVE_FREQ = 50000  # Saves every 50k steps

# Number of parallel environments
N_ENVS = 12  # Increased (v10.1) from 8 -> 12 for greater CPU parallelism

# ==============================================================================
# ENTROPY SCHEDULE (V9: Centralized)
# ==============================================================================

# Initial entropy coefficient (high exploration)
ENT_START = 0.20  # V11.2: Increased to force the agent out of the passive comfort zone

# Final entropy coefficient (refinement)
ENT_END = 0.01  # V11.2: Allows refinement after initial exploration

# ==============================================================================
# REWARD LIMITS (V9: Centralized)
# ==============================================================================

# Maximum reward per step while holding a profit (avoids infinite holding)
MAX_HOLD_REWARD = 0.1

# Checkpoint saving frequency (in hours)
CHECKPOINT_FREQ_HOURS = 4.0

# ==============================================================================
# EARLY STOPPING (Anti-Overfitting)
# ==============================================================================

# Patience (how many evaluations without improvement before stopping)
EARLY_STOP_PATIENCE = 15  # V11.2: Purist training needs much more time to converge

# Minimum improvement threshold
MIN_DELTA = 0.01  # Requires an improvement of at least 0.01 in reward

# Minimum acceptable reward
MIN_REWARD_THRESHOLD = 0.0

# ==============================================================================
# NORMALIZATION
# ==============================================================================

# VecNormalize settings
NORMALIZE_OBS = True  # V11: ENABLED to balance scales between BTC and SPX
NORMALIZE_REWARD = False  # Do NOT normalize rewards (preserves financial magnitude)
CLIP_OBS = 5.0  # Clip outliers at ±5 standard deviations
NORMALIZATION_GAMMA = 0.98  # Must match PPO gamma
