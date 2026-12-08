"""
Integration Tests - Training Pipeline
"""

import pytest
import sys
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))


class TestConfigIntegrity:
    """Configuration integrity tests"""
    
    @pytest.mark.unit
    def test_all_configs_import(self):
        """All configs should import without error"""
        from config import paths, trading, ml_params, strategy, live
        
        assert paths.PROJECT_ROOT is not None
        assert trading.INITIAL_CAPITAL > 0
        assert ml_params.LOOKBACK_WINDOW > 0
        assert len(strategy.FEATURES) > 0
    
    @pytest.mark.unit
    def test_ppo_config_valid(self):
        """PPO_CONFIG should have valid parameters"""
        from config.ml_params import PPO_CONFIG
        
        required_keys = ['n_steps', 'batch_size', 'n_epochs', 'learning_rate', 'gamma']
        
        for key in required_keys:
            assert key in PPO_CONFIG, f"Missing key: {key}"
        
        assert PPO_CONFIG['gamma'] > 0 and PPO_CONFIG['gamma'] <= 1
        assert PPO_CONFIG['learning_rate'] > 0
        assert PPO_CONFIG['batch_size'] > 0
    
    @pytest.mark.unit
    def test_observation_space_matches_lstm(self):
        """Observation space should match the LSTM config"""
        from config.ml_params import LOOKBACK_WINDOW
        from config.strategy import FEATURES
        from src.models.lstm_policy import LSTMFeaturesExtractor
        from gymnasium import spaces
        import numpy as np
        
        expected_dim = LOOKBACK_WINDOW * len(FEATURES) + 3

        # Check at runtime (the policy is now configurable, not hardcoded)
        obs_space = spaces.Box(low=-1, high=1, shape=(expected_dim,), dtype=np.float32)
        extractor = LSTMFeaturesExtractor(
            observation_space=obs_space,
            sequence_length=LOOKBACK_WINDOW,
            n_market_features=len(FEATURES),
        )
        assert extractor.sequence_length == LOOKBACK_WINDOW
        assert extractor.n_market_features == len(FEATURES)

        # Mismatch should fail explicitly (avoids silent errors)
        bad_space = spaces.Box(low=-1, high=1, shape=(expected_dim + 1,), dtype=np.float32)
        with pytest.raises(ValueError):
            LSTMFeaturesExtractor(
                observation_space=bad_space,
                sequence_length=LOOKBACK_WINDOW,
                n_market_features=len(FEATURES),
            )
    
    @pytest.mark.skip(reason="stale expectation from an earlier config version; kept for follow-up")
    @pytest.mark.unit
    def test_gamma_consistency(self):
        """Gamma should be consistent between config and train.py"""
        from config.ml_params import PPO_CONFIG
        
        train_path = ROOT_DIR / "src" / "training" / "engine.py"
        content = train_path.read_text(encoding='utf-8')
        
        gamma = PPO_CONFIG['gamma']
        assert f"gamma={gamma}" in content or f"gamma = {gamma}" in content


class TestModulesImport:
    """Module import tests"""
    
    @pytest.mark.unit
    def test_core_imports(self):
        """Core modules should import"""
        from src.core.trading_env import TradingEnv
        assert TradingEnv is not None
    
    @pytest.mark.unit
    def test_strategy_imports(self):
        """Strategy modules should import"""
        from src.strategy import rewards, rules
        from src.strategy.utils import calculate_unrealized_pct
        
        assert rewards is not None
        assert rules is not None
        assert calculate_unrealized_pct is not None
    
    @pytest.mark.unit
    def test_models_imports(self):
        """Models modules should import"""
        from src.models.lstm_policy import get_lstm_policy_kwargs, LSTMFeaturesExtractor
        
        assert get_lstm_policy_kwargs is not None
        assert LSTMFeaturesExtractor is not None
    
    @pytest.mark.unit
    def test_callbacks_imports(self):
        """Callbacks should import"""
        from src.callbacks.metrics_callback import TradingMetricsCallback
        
        assert TradingMetricsCallback is not None
    
    @pytest.mark.unit
    def test_utils_imports(self):
        """Utils should import"""
        from src.utils.logger import get_logger, get_live_logger
        
        assert get_logger is not None
        assert get_live_logger is not None


class TestNoCircularImports:
    """Circular import tests"""
    
    @pytest.mark.unit
    def test_no_circular_imports(self):
        """There should be no circular imports"""
        import importlib
        
        modules = [
            'src.core.trading_env',
            'src.strategy.rewards',
            'src.strategy.rules',
            'src.strategy.utils',
            'src.models.lstm_policy',
            'src.callbacks.metrics_callback',
            'config.strategy',
            'config.ml_params',
        ]
        
        for module in modules:
            try:
                importlib.import_module(module)
            except ImportError as e:
                if 'circular' in str(e).lower():
                    pytest.fail(f"Circular import in {module}: {e}")


@pytest.mark.slow
class TestTrainingPipeline:
    """Training pipeline tests (slow)"""
    
    @pytest.mark.integration
    def test_training_smoke_test(self):
        """Training pipeline should run 64 steps without error"""
        import pandas as pd
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        from src.core.trading_env import TradingEnv
        from src.models.lstm_policy import get_lstm_policy_kwargs
        from config.ml_params import LOOKBACK_WINDOW
        
        # Load data
        data_path = ROOT_DIR / "data" / "processed" / "btc_simple_features.csv"
        if data_path.exists():
            data = pd.read_csv(data_path).iloc[:200]
        else:
            pytest.skip("Test data not available")
        
        # Cria ambiente
        env = DummyVecEnv([lambda: TradingEnv(
            df=data,
            lookback_window=LOOKBACK_WINDOW,
            initial_capital=10000,
        )])
        env = VecNormalize(env, norm_obs=True, norm_reward=True, gamma=0.98)
        
        # Cria modelo
        policy_kwargs = get_lstm_policy_kwargs()
        model = PPO(
            policy='MlpPolicy',
            env=env,
            n_steps=64,
            batch_size=32,
            n_epochs=1,
            learning_rate=0.0001,
            gamma=0.98,
            verbose=0,
            device='cpu',
            policy_kwargs=policy_kwargs
        )
        
        # Treina
        model.learn(total_timesteps=64)
        
        # Se chegou aqui, passou
        assert True


# Permite executar testes individualmente
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
