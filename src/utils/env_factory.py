"""
Environment Factory - Centralizes creation of training/test environments
Avoids duplicating make_env() across multiple scripts
"""

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from config import ml_params as config
from src.core.trading_env import TradingEnv


def make_train_env(df, rank: int = 0, seed: int = 42):
    """
    Creates a factory function for the training environment.

    Args:
        df: DataFrame with OHLCV data and features
        rank: Worker index (for a distinct seed)
        seed: Base seed for reproducibility

    Returns:
        Function that creates an environment with the Monitor wrapper
    """

    def _init():
        env = TradingEnv(
            df,
            max_steps=config.MAX_STEPS_PER_EPISODE,
            use_lstm=config.USE_LSTM,
            skip_features=True,
            random_start=True,
        )
        if seed is not None:
            env.reset(seed=seed + rank)
        return Monitor(env)

    return _init


def make_test_env(df, use_lstm: bool = None):
    """
    Creates a factory function for the test/backtest environment.

    Args:
        df: DataFrame with OHLCV data and features
        use_lstm: If True, uses LSTM mode (default: config.USE_LSTM)

    Returns:
        Function that creates an environment without random_start
    """
    if use_lstm is None:
        use_lstm = config.USE_LSTM

    def _init():
        return TradingEnv(
            df,
            use_lstm=use_lstm,
            skip_features=True,
            random_start=False,
            training=False,  # IN TEST: Does not end the episode on catastrophic stop
        )

    return _init


def create_train_vec_env(df, n_envs: int = None, seed: int = 42):
    """
    Creates a vectorized environment for training with SubprocVecEnv.

    Args:
        df: DataFrame with OHLCV data and features
        n_envs: Number of parallel environments (default: config.N_ENVS)
        seed: Base seed

    Returns:
        SubprocVecEnv with n_envs environments
    """
    if n_envs is None:
        n_envs = config.N_ENVS

    env_fns = [make_train_env(df, rank=i, seed=seed) for i in range(n_envs)]
    return SubprocVecEnv(env_fns, start_method="spawn")


def create_test_vec_env(df, use_lstm: bool = None):
    """
    Creates a vectorized environment for testing with DummyVecEnv.

    Args:
        df: DataFrame with OHLCV data and features
        use_lstm: If True, uses LSTM mode

    Returns:
        DummyVecEnv with 1 environment
    """
    return DummyVecEnv([make_test_env(df, use_lstm=use_lstm)])
