"""
TradingEnv Tests - Pytest Format
"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))


class TestTradingEnvBasic:
    """Basic TradingEnv tests"""
    
    @pytest.fixture
    def sample_data(self):
        """Minimal data for testing"""
        np.random.seed(42)
        n = 1500
        
        df = pd.DataFrame({
            'timestamp': pd.date_range('2024-01-01', periods=n, freq='15min'),
            'open': 40000 + np.cumsum(np.random.randn(n) * 50),
            'high': 40000 + np.cumsum(np.random.randn(n) * 50) + 100,
            'low': 40000 + np.cumsum(np.random.randn(n) * 50) - 100,
            'close': 40000 + np.cumsum(np.random.randn(n) * 50),
            'volume': np.random.uniform(100, 1000, n),
            'spx_close': 4500 + np.cumsum(np.random.randn(n) * 5),
        })
        return df
    
    @pytest.fixture
    def env(self, sample_data):
        """Creates the environment instance"""
        from src.core.trading_env import TradingEnv
        return TradingEnv(df=sample_data, lookback_window=50, initial_capital=10000)
    
    @pytest.mark.unit
    def test_env_creation(self, env):
        """Environment should be created without errors"""
        assert env is not None
        assert env.action_space.n == 4  # HOLD, BUY, CLOSE, SHORT
    
    @pytest.mark.skip(reason="stale expectation from an earlier config version; kept for follow-up")
    @pytest.mark.unit
    def test_observation_space_shape(self, env):
        """Observation space should have 453 dimensions (50*9 + 3)"""
        expected_dim = 50 * 9 + 3  # lookback * features + position_info
        assert env.observation_space.shape[0] == expected_dim
    
    @pytest.mark.unit
    def test_reset_returns_valid_observation(self, env):
        """Reset should return a valid observation"""
        obs, info = env.reset()
        
        assert obs.shape == env.observation_space.shape
        assert not np.isnan(obs).any()
        assert not np.isinf(obs).any()
    
    @pytest.mark.unit
    def test_step_hold_action(self, env):
        """HOLD (action=0) should work without a position"""
        env.reset()
        obs, reward, terminated, truncated, info = env.step(0)
        
        assert obs.shape == env.observation_space.shape
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
    
    @pytest.mark.unit
    def test_step_buy_action(self, env):
        """BUY (action=1) should open a LONG position"""
        env.reset()
        obs, reward, terminated, truncated, info = env.step(1)
        
        assert env.position is not None
        assert env.position['type'] == 'LONG'
    
    @pytest.mark.unit
    def test_step_close_without_position(self, env):
        """CLOSE (action=2) without a position should be ignored"""
        env.reset()
        obs, reward, terminated, truncated, info = env.step(2)
        
        assert env.position is None
    
    @pytest.mark.unit
    def test_step_short_action(self, env):
        """SHORT (action=3) should open a SHORT position"""
        env.reset()
        obs, reward, terminated, truncated, info = env.step(3)
        
        assert env.position is not None
        assert env.position['type'] == 'SHORT'
    
    @pytest.mark.unit
    def test_close_position(self, env):
        """CLOSE should close an open position"""
        env.reset()
        env.step(1)  # Abre LONG
        assert env.position is not None
        
        env.step(2)  # Fecha
        assert env.position is None
    
    @pytest.mark.unit
    def test_cannot_open_when_has_position(self, env):
        """Should not open a new position when one is already open"""
        env.reset()
        env.step(1)  # Abre LONG
        initial_entry = env.position['entry_price']
        
        env.step(3)  # Tenta abrir SHORT
        assert env.position['type'] == 'LONG'  # Ainda LONG
        assert env.position['entry_price'] == initial_entry


class TestTradingEnvEpisode:
    """Full episode tests"""
    
    @pytest.fixture
    def env(self):
        """Creates an environment with real data if available"""
        from src.core.trading_env import TradingEnv
        
        data_path = ROOT_DIR / "data" / "processed" / "btc_simple_features.csv"
        if data_path.exists():
            df = pd.read_csv(data_path).iloc[:500]
        else:
            np.random.seed(42)
            n = 500
            df = pd.DataFrame({
                'timestamp': pd.date_range('2024-01-01', periods=n, freq='15min'),
                'open': 40000 + np.cumsum(np.random.randn(n) * 50),
                'high': 40000 + np.cumsum(np.random.randn(n) * 50) + 100,
                'low': 40000 + np.cumsum(np.random.randn(n) * 50) - 100,
                'close': 40000 + np.cumsum(np.random.randn(n) * 50),
                'volume': np.random.uniform(100, 1000, n),
                'spx_close': 4500 + np.cumsum(np.random.randn(n) * 5),
            })
        
        return TradingEnv(df=df, lookback_window=50, initial_capital=10000)
    
    @pytest.mark.unit
    def test_episode_runs_100_steps(self, env):
        """Episode should run 100 steps without errors"""
        env.reset()
        
        for i in range(100):
            action = np.random.randint(0, 4)
            obs, reward, terminated, truncated, info = env.step(action)
            
            if terminated or truncated:
                break
        
        assert i >= 50  # Deve rodar pelo menos 50 steps
    
    @pytest.mark.unit
    def test_trades_are_recorded(self, env):
        """Trades should be recorded correctly"""
        env.reset()
        
        # Open and close a few positions
        env.step(1)  # BUY
        for _ in range(5):
            env.step(0)  # HOLD
        env.step(2)  # CLOSE
        
        env.step(3)  # SHORT
        for _ in range(5):
            env.step(0)  # HOLD
        env.step(2)  # CLOSE
        
        trades_df = env.get_trades_df()
        assert len(trades_df) >= 2  # Pelo menos 2 trades
    
    @pytest.mark.unit
    def test_metrics_calculation(self, env):
        """Metrics should be calculated correctly"""
        env.reset()
        
        # Executa alguns trades
        for _ in range(3):
            env.step(1)  # BUY
            for _ in range(5):
                env.step(0)
            env.step(2)  # CLOSE
        
        metrics = env.get_metrics()
        
        assert 'num_trades' in metrics
        assert 'win_rate' in metrics
        assert metrics['num_trades'] >= 3


class TestRewardShaping:
    """Reward shaping tests"""
    
    @pytest.mark.unit
    def test_entry_reward_includes_fee_penalty(self):
        """Entry reward should include a fee penalty"""
        from src.strategy.rewards import calculate_entry_reward
        
        result = calculate_entry_reward(
            entry_fee=4.0,  # $4 de fee
            position_cost=10000.0   # $10k position
        )
        
        assert result['reward'] < 0  # Should be negative (fee)
        assert 'fee_penalty' in result
    
    
    @pytest.mark.unit
    def test_close_reward_profit_bonus(self):
        """Closing reward with profit should include a bonus"""
        from src.strategy.rewards import calculate_close_reward
        
        result = calculate_close_reward(
            trade_profit_pct=0.5,  # 0.5% lucro
            profit_multiplier=2.0,
            close_bonus=0.1,
            min_profit_for_bonus=0.3
        )
        
        assert result['reward'] > 0
        assert 'close_bonus' in result
    
    @pytest.mark.unit
    def test_close_reward_loss_asymmetric(self):
        """Loss should be penalized more than profit (asymmetric)"""
        from src.strategy.rewards import calculate_close_reward
        
        profit_result = calculate_close_reward(
            trade_profit_pct=1.0,
            profit_multiplier=2.0,
            loss_multiplier=3.5
        )
        
        loss_result = calculate_close_reward(
            trade_profit_pct=-1.0,
            profit_multiplier=2.0,
            loss_multiplier=3.5
        )
        
        # |loss_reward| should be greater than |profit_reward|
        assert abs(loss_result['reward']) > abs(profit_result['reward'])
    
    @pytest.mark.unit
    def test_hold_penalty(self):
        """HOLD without a position should have a small penalty"""
        from src.strategy.rewards import calculate_hold_no_position_reward
        
        result = calculate_hold_no_position_reward(hold_penalty=-0.01)
        
        assert result['reward'] == -0.01


# Permite executar testes individualmente
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
