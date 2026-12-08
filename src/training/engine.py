"""
Training Engine V11.3 - Unified logic for RL Training (Precision Exit)
Centralizes model creation, normalization (VecNormalize), and callback management.
"""

import json
import os
from datetime import datetime

import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from config import ml_params, paths, strategy, trading
from src.callbacks import TradingMetricsCallback
from src.core.trading_env import TradingEnv
from src.data import build_features
from src.models.lstm_policy import get_lstm_policy_kwargs
from src.training.callbacks import (
    CheckpointCallback,
    EarlyStoppingCallback,
    EntropyScheduleCallback,
    TimeLimitCallback,
    TradingEvalCallback,
)
from src.utils import create_train_vec_env


def run_training(
    hours: float,
    fresh: bool = False,
    seed: int = 42,
    output_dir: str = "models",
    start_date: str = None,
    end_date: str = None,
    ent_start: float = None,
    ent_end: float = None,
):
    """
    Runs unified RL training with optional date filtering.

    Args:
        ent_start: Initial entropy coefficient (default: ml_params.ENT_START)
        ent_end: Final entropy coefficient (default: ml_params.ENT_END)
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("logs/tensorboard", exist_ok=True)
    os.makedirs("logs/evaluations", exist_ok=True)

    # Resolve entropy values (CLI overrides config)
    ent_start = ent_start if ent_start is not None else ml_params.ENT_START
    ent_end = ent_end if ent_end is not None else ml_params.ENT_END

    print(f"\n[ENGINE] Starting training for {hours} hours (Fresh: {fresh}, Seed: {seed})")
    print(f"[ENGINE] Entropy schedule: {ent_start} -> {ent_end}")
    if start_date or end_date:
        print(f"[ENGINE] Filtering data: {start_date or 'Start'} to {end_date or 'End'}")

    # 1. Load Data
    df = pd.read_csv(paths.DATA_PATH)

    # 1.1 Filter Dates
    if start_date or end_date:
        df["dt"] = pd.to_datetime(df["timestamp"])
        if start_date:
            df = df[df["dt"] >= start_date]
        if end_date:
            df = df[df["dt"] <= end_date]
        df = df.drop(columns=["dt"]).reset_index(drop=True)
        print(f"[ENGINE] Data filtered: {len(df)} candles remaining.")

    df = build_features(df, feature_list=strategy.FEATURES, drop_na=True)

    # 2. Split Data (80/20)
    train_size = int(len(df) * 0.8)
    train_df = df.iloc[:train_size].copy()
    val_df = df.iloc[train_size:].copy()

    # 3. Create Environments
    train_env = create_train_vec_env(train_df, n_envs=ml_params.N_ENVS, seed=seed)

    # Normalization
    norm_path = f"{output_dir}/vec_normalize_stats.pkl"
    if ml_params.NORMALIZE_OBS:
        if fresh or not os.path.exists(norm_path):
            train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False, clip_obs=5.0)
        else:
            train_env = VecNormalize.load(norm_path, train_env)

    # Validation Env
    val_env_base = DummyVecEnv(
        [
            lambda: Monitor(
                TradingEnv(
                    val_df, use_lstm=ml_params.USE_LSTM, skip_features=True, random_start=False
                )
            )
        ]
    )
    if ml_params.NORMALIZE_OBS:
        val_env = VecNormalize(val_env_base, norm_obs=True, norm_reward=False, training=False)
        val_env.obs_rms = train_env.obs_rms
    else:
        val_env = val_env_base

    # 4. Setup Model
    model_path = f"{output_dir}/trading_agent_ppo.zip"

    policy_kwargs = None
    if ml_params.USE_LSTM:
        policy_kwargs = get_lstm_policy_kwargs(
            lstm_hidden_size=ml_params.LSTM_HIDDEN_SIZE,
            num_lstm_layers=ml_params.LSTM_NUM_LAYERS,
            features_dim=ml_params.LSTM_FEATURES_DIM,
            sequence_length=ml_params.LOOKBACK_WINDOW,
            n_market_features=len(strategy.FEATURES),
        )
        # Add optimizer_kwargs if defined
        if (
            "policy_kwargs" in ml_params.PPO_CONFIG
            and "optimizer_kwargs" in ml_params.PPO_CONFIG["policy_kwargs"]
        ):
            policy_kwargs["optimizer_kwargs"] = ml_params.PPO_CONFIG["policy_kwargs"][
                "optimizer_kwargs"
            ]

    ppo_config = ml_params.PPO_CONFIG.copy()
    ppo_config.pop("policy_kwargs", None)
    ppo_config["ent_coef"] = ent_start  # Use CLI/resolved value

    if not fresh and os.path.exists(model_path):
        print(f"  Loading existing model: {model_path}")
        model = PPO.load(model_path, env=train_env)
    else:
        print("  Creating new model...")
        model = PPO(
            **ppo_config,
            env=train_env,
            policy_kwargs=policy_kwargs,
            tensorboard_log="logs/tensorboard",
        )

    # 5. Setup Callbacks
    callbacks = [
        TradingMetricsCallback(initial_capital=trading.INITIAL_CAPITAL),
        TimeLimitCallback(max_hours=hours),
        EntropyScheduleCallback(max_hours=hours, start_ent=ent_start, end_ent=ent_end),
        TradingEvalCallback(
            eval_env=val_env,
            best_model_save_path=f"{output_dir}/best",
            log_path="logs/evaluations",
            eval_freq=ml_params.EVAL_FREQ,
            initial_capital=trading.INITIAL_CAPITAL,
        ),
        EarlyStoppingCallback(patience=ml_params.EARLY_STOP_PATIENCE),
        CheckpointCallback(hours=4.0, path=output_dir, train_env=train_env),
    ]

    # 6. Start Learning
    start_time = datetime.now()
    tb_name = f"PPO_{start_time.strftime('%Y%m%d_%H%M%S')}"

    try:
        model.learn(
            total_timesteps=100_000_000,
            callback=CallbackList(callbacks),
            tb_log_name=tb_name,
            reset_num_timesteps=fresh,
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")

    # 7. Save and Cleanup
    duration = datetime.now() - start_time
    model.save(model_path)
    if ml_params.NORMALIZE_OBS:
        train_env.save(norm_path)

    # Info
    info = {
        "duration_hours": duration.total_seconds() / 3600,
        "timesteps": model.num_timesteps,
        "normalization": ml_params.NORMALIZE_OBS,
        "seed": seed,
        "timestamp": datetime.now().isoformat(),
    }
    with open(f"{output_dir}/training_info.json", "w") as f:
        json.dump(info, f, indent=2)

    train_env.close()
    print(f"\n[ENGINE] Training completed in {duration}. Model saved to {model_path}.")
