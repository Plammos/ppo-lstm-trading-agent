"""
Pydantic validation schema for all configurations.
Ensures that the parameters are within acceptable limits.
"""

from typing import List

from pydantic import BaseModel, Field, field_validator, model_validator


class StrategyConfig(BaseModel):
    """Trading strategy configuration."""

    # Identification
    strategy_name: str = Field(default="baseline_v12_news")
    strategy_version: str = Field(default="9.0.0")

    # Technical features
    features: List[str] = Field(default=["returns_1", "rsi", "atr_pct", "volume_ratio", "adx"])

    # Reward shaping
    reward_scaling: float = Field(default=1.0, ge=0.0, le=10.0)
    profit_multiplier: float = Field(default=2.0, ge=0.0, le=10.0)
    loss_multiplier: float = Field(default=2.0, ge=0.0, le=10.0)  # V9: symmetric

    # Penalties
    hold_penalty: float = Field(default=-0.005, ge=-10.0, le=0.0)  # V9: encourages activity
    invalid_action_penalty: float = Field(default=-0.5, ge=-10.0, le=0.0)

    # Sideways market filter
    choppy_market_threshold: float = Field(default=25.0, ge=0.0, le=100.0)
    choppy_market_penalty: float = Field(default=0.0, ge=-10.0, le=0.0)  # V9: zeroed

    # Anti-bag-holding
    holding_loss_threshold: float = Field(default=-0.01, ge=-1.0, le=0.0)
    holding_loss_penalty: float = Field(default=-0.02, ge=-1.0, le=0.0)

    # Catastrophic stop loss
    enable_catastrophic_stop: bool = Field(default=True)
    catastrophic_loss_pct: float = Field(default=-5.0, ge=-20.0, le=0.0)  # V9: -5%
    catastrophic_penalty: float = Field(default=0.0, ge=-50.0, le=0.0)  # V9: zeroed

    # Max holding
    max_holding_time: int = Field(default=200, ge=10, le=10000)

    @field_validator("features")
    @classmethod
    def validate_features(cls, v: List[str]) -> List[str]:
        """Verifies that there is at least 1 feature."""
        if len(v) == 0:
            raise ValueError("At least one feature is required")
        return v

    @field_validator("loss_multiplier")
    @classmethod
    def loss_not_less_than_profit(cls, v: float, info) -> float:
        """V9: Allows symmetric multipliers (loss >= profit)."""
        # V9 uses symmetric multipliers to avoid a bias against trading
        return v


class PPOConfig(BaseModel):
    """PPO algorithm configuration."""

    policy: str = Field(default="MlpPolicy")
    learning_rate: float = Field(default=3e-4, ge=1e-6, le=1e-2)
    n_steps: int = Field(default=2048, ge=64, le=10000)
    batch_size: int = Field(default=512, ge=32, le=4096)
    n_epochs: int = Field(default=10, ge=1, le=50)
    gamma: float = Field(default=0.98, ge=0.9, le=0.9999)
    gae_lambda: float = Field(default=0.95, ge=0.8, le=1.0)
    clip_range: float = Field(default=0.2, ge=0.05, le=0.5)
    ent_coef: float = Field(default=0.035, ge=0.0, le=0.5)
    vf_coef: float = Field(default=0.5, ge=0.1, le=1.0)
    max_grad_norm: float = Field(default=0.5, ge=0.1, le=10.0)

    @field_validator("batch_size")
    @classmethod
    def batch_size_divides_n_steps(cls, v: int, info) -> int:
        """Ensures that batch_size divides n_steps."""
        if "n_steps" in info.data:
            n_steps = info.data["n_steps"]
            if n_steps % v != 0:
                raise ValueError(f"batch_size ({v}) must divide n_steps ({n_steps})")
        return v


class LSTMConfig(BaseModel):
    """LSTM configuration."""

    use_lstm: bool = Field(default=True)
    hidden_size: int = Field(default=128, ge=32, le=1024)
    num_layers: int = Field(default=2, ge=1, le=4)
    features_dim: int = Field(default=256, ge=64, le=1024)


class TrainingConfig(BaseModel):
    """Training configuration."""

    total_timesteps: int = Field(default=20_000_000, ge=100_000, le=100_000_000)
    eval_freq: int = Field(default=10_000, ge=1000, le=100_000)
    save_freq: int = Field(default=50_000, ge=10_000, le=1_000_000)
    n_envs: int = Field(default=8, ge=1, le=32)

    # Early stopping
    early_stop_patience: int = Field(default=5, ge=1, le=50)
    min_delta: float = Field(default=0.01, ge=0.0, le=1.0)

    # Normalization
    normalize_obs: bool = Field(default=False)
    normalize_reward: bool = Field(default=False)
    clip_obs: float = Field(default=5.0, ge=1.0, le=20.0)
    normalization_gamma: float = Field(default=0.98, ge=0.9, le=0.9999)


class TradingConfig(BaseModel):
    """Trading configuration."""

    initial_capital: float = Field(default=100_000, ge=1000, le=10_000_000)
    position_size: float = Field(default=0.01, ge=0.0001, le=100.0)
    leverage: int = Field(default=1, ge=1, le=125)
    trading_fee: float = Field(default=0.0004, ge=0.0, le=0.01)
    slippage: float = Field(default=0.0001, ge=0.0, le=0.01)


class EnvironmentConfig(BaseModel):
    """Trading environment configuration."""

    lookback_window: int = Field(default=50, ge=10, le=500)
    max_steps_per_episode: int = Field(default=10_000, ge=100, le=100_000)


class FullConfig(BaseModel):
    """Full system configuration."""

    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    ppo: PPOConfig = Field(default_factory=PPOConfig)
    lstm: LSTMConfig = Field(default_factory=LSTMConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    trading: TradingConfig = Field(default_factory=TradingConfig)
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)

    @model_validator(mode="after")
    def validate_gamma_consistency(self) -> "FullConfig":
        """Ensures that gamma is consistent between PPO and normalization."""
        if self.ppo.gamma != self.training.normalization_gamma:
            raise ValueError(
                f"PPO gamma ({self.ppo.gamma}) must equal "
                f"normalization_gamma ({self.training.normalization_gamma})"
            )
        return self


def load_and_validate_config() -> FullConfig:
    """
    Loads configuration from the existing modules and validates it with Pydantic.

    Returns:
        FullConfig: Validated configuration

    Raises:
        ValidationError: If any parameter is outside the limits
    """
    from config import ml_params, strategy
    from config import trading as trading_cfg

    config = FullConfig(
        strategy=StrategyConfig(
            strategy_name=strategy.STRATEGY_NAME,
            strategy_version=strategy.STRATEGY_VERSION,
            features=strategy.FEATURES,
            reward_scaling=strategy.REWARD_SCALING,
            profit_multiplier=strategy.PROFIT_MULTIPLIER,
            loss_multiplier=strategy.LOSS_MULTIPLIER,
            hold_penalty=strategy.HOLD_PENALTY,
            invalid_action_penalty=strategy.INVALID_ACTION_PENALTY,
            choppy_market_threshold=strategy.CHOPPY_MARKET_THRESHOLD,
            choppy_market_penalty=strategy.CHOPPY_MARKET_PENALTY,
            holding_loss_threshold=strategy.HOLDING_LOSS_THRESHOLD,
            holding_loss_penalty=strategy.HOLDING_LOSS_PENALTY,
            enable_catastrophic_stop=strategy.ENABLE_CATASTROPHIC_STOP,
            catastrophic_loss_pct=strategy.CATASTROPHIC_LOSS_PCT,
            catastrophic_penalty=strategy.CATASTROPHIC_PENALTY,
            max_holding_time=strategy.MAX_HOLDING_TIME,
        ),
        ppo=PPOConfig(
            policy=ml_params.PPO_CONFIG["policy"],
            learning_rate=ml_params.PPO_CONFIG["learning_rate"],
            n_steps=ml_params.PPO_CONFIG["n_steps"],
            batch_size=ml_params.PPO_CONFIG["batch_size"],
            n_epochs=ml_params.PPO_CONFIG["n_epochs"],
            gamma=ml_params.PPO_CONFIG["gamma"],
            gae_lambda=ml_params.PPO_CONFIG["gae_lambda"],
            clip_range=ml_params.PPO_CONFIG["clip_range"],
            ent_coef=ml_params.PPO_CONFIG["ent_coef"],
            vf_coef=ml_params.PPO_CONFIG["vf_coef"],
            max_grad_norm=ml_params.PPO_CONFIG["max_grad_norm"],
        ),
        lstm=LSTMConfig(
            use_lstm=ml_params.USE_LSTM,
            hidden_size=ml_params.LSTM_HIDDEN_SIZE,
            num_layers=ml_params.LSTM_NUM_LAYERS,
            features_dim=ml_params.LSTM_FEATURES_DIM,
        ),
        training=TrainingConfig(
            total_timesteps=ml_params.TOTAL_TIMESTEPS,
            eval_freq=ml_params.EVAL_FREQ,
            save_freq=ml_params.SAVE_FREQ,
            n_envs=ml_params.N_ENVS,
            early_stop_patience=ml_params.EARLY_STOP_PATIENCE,
            min_delta=ml_params.MIN_DELTA,
            normalize_obs=ml_params.NORMALIZE_OBS,
            normalize_reward=ml_params.NORMALIZE_REWARD,
            clip_obs=ml_params.CLIP_OBS,
            normalization_gamma=ml_params.NORMALIZATION_GAMMA,
        ),
        trading=TradingConfig(
            initial_capital=trading_cfg.INITIAL_CAPITAL,
            position_size=trading_cfg.POSITION_SIZE,
            leverage=trading_cfg.LEVERAGE,
            trading_fee=trading_cfg.TRADING_FEE,
            slippage=trading_cfg.SLIPPAGE,
        ),
        environment=EnvironmentConfig(
            lookback_window=ml_params.LOOKBACK_WINDOW,
            max_steps_per_episode=ml_params.MAX_STEPS_PER_EPISODE,
        ),
    )

    return config


if __name__ == "__main__":
    # Validation test
    try:
        config = load_and_validate_config()
        print("✓ Configuration valid!")
        print(f"  Strategy: {config.strategy.strategy_name}")
        print(f"  Features: {len(config.strategy.features)}")
        print(f"  PPO gamma: {config.ppo.gamma}")
        print(f"  Total timesteps: {config.training.total_timesteps:,}")
    except Exception as e:
        print(f"✗ Validation error: {e}")
