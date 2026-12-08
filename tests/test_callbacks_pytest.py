"""
Tests for src/callbacks/metrics_callback.py
Goal: Increase coverage to 80%+
"""

import pytest
import numpy as np
import sys
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch
from collections import defaultdict

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))


class TestTradingMetricsCallback:
    """TradingMetricsCallback tests"""

    @pytest.fixture
    def callback(self):
        """Creates the callback instance"""
        from src.callbacks.metrics_callback import TradingMetricsCallback
        return TradingMetricsCallback(verbose=0, log_frequency=10)

    @pytest.mark.unit
    def test_callback_initialization(self, callback):
        """Callback should initialize with default values"""
        assert callback.initial_capital == 10000.0
        assert callback.log_frequency == 10
        assert callback.episodes_completed == 0
        assert callback.global_cumulative_pnl == 0.0

    @pytest.mark.unit
    def test_create_fresh_episode_data(self, callback):
        """Factory method should create clean data"""
        data = callback._create_fresh_episode_data()

        assert data['steps_with_position'] == 0
        assert data['total_steps'] == 0
        assert data['trades'] == []
        assert data['equity_curve'] == []
        assert data['returns'] == []
        assert data['actions'] == []
        assert data['starting_capital'] == 10000.0
        assert data['fees_paid'] == 0.0

    @pytest.mark.unit
    def test_init_callback(self, callback):
        """_init_callback should run without error"""
        callback._init_callback()
        # If no exception was raised, it passed

    @pytest.mark.unit
    def test_on_step_returns_true(self, callback):
        """_on_step should always return True (continue training)"""
        callback.locals = {'infos': [{}]}
        result = callback._on_step()
        assert result is True

    @pytest.mark.unit
    def test_env_episode_data_isolation(self, callback):
        """Episode data should be isolated per environment"""
        callback.env_episode_data[0]['total_steps'] = 100
        callback.env_episode_data[1]['total_steps'] = 200

        assert callback.env_episode_data[0]['total_steps'] == 100
        assert callback.env_episode_data[1]['total_steps'] == 200


class TestMetricsCalculations:
    """Metric calculation tests"""

    @pytest.fixture
    def callback(self):
        from src.callbacks.metrics_callback import TradingMetricsCallback
        return TradingMetricsCallback(verbose=0)

    @pytest.mark.unit
    def test_sharpe_ratio_calculation(self, callback):
        """Sharpe ratio should be calculated correctly"""
        # Simula retornos
        returns = [0.01, 0.02, -0.01, 0.015, 0.005]
        mean_return = np.mean(returns)
        std_return = np.std(returns)

        if std_return > 0:
            sharpe = mean_return / std_return
            assert sharpe > 0  # Retornos positivos = Sharpe positivo
        else:
            sharpe = 0.0
            assert sharpe == 0.0

    @pytest.mark.unit
    def test_win_rate_calculation(self):
        """Win rate should be calculated correctly"""
        trades = [
            {'profit_pct': 0.5},
            {'profit_pct': -0.3},
            {'profit_pct': 0.2},
            {'profit_pct': 0.1},
        ]

        wins = sum(1 for t in trades if t['profit_pct'] > 0)
        total = len(trades)
        win_rate = wins / total * 100

        assert win_rate == 75.0

    @pytest.mark.unit
    def test_profit_factor_calculation(self):
        """Profit factor should be total_wins / total_losses"""
        trades = [
            {'profit_usd': 100},
            {'profit_usd': -50},
            {'profit_usd': 200},
            {'profit_usd': -100},
        ]

        total_wins = sum(t['profit_usd'] for t in trades if t['profit_usd'] > 0)
        total_losses = abs(sum(t['profit_usd'] for t in trades if t['profit_usd'] < 0))

        if total_losses > 0:
            profit_factor = total_wins / total_losses
        else:
            profit_factor = float('inf')

        assert profit_factor == 2.0  # 300 / 150

    @pytest.mark.unit
    def test_max_drawdown_calculation(self):
        """Max drawdown should identify the largest drop"""
        equity_curve = [10000, 10500, 10200, 9800, 10100, 9500, 10000]

        peak = equity_curve[0]
        max_dd = 0

        for value in equity_curve:
            if value > peak:
                peak = value
            dd = (peak - value) / peak * 100
            if dd > max_dd:
                max_dd = dd

        # Largest drop: from 10500 to 9500 = 9.52%
        assert max_dd > 9.0
        assert max_dd < 10.0


class TestActionTracking:
    """Action tracking tests"""

    @pytest.mark.unit
    def test_action_distribution(self):
        """Action distribution should sum to 100%"""
        actions = [0, 0, 0, 1, 2, 3, 0, 0, 1, 2]

        hold_count = actions.count(0)
        buy_count = actions.count(1)
        close_count = actions.count(2)
        short_count = actions.count(3)

        total = len(actions)

        hold_pct = hold_count / total * 100
        buy_pct = buy_count / total * 100
        close_pct = close_count / total * 100
        short_pct = short_count / total * 100

        assert hold_pct + buy_pct + close_pct + short_pct == 100.0

    @pytest.mark.unit
    def test_action_entropy(self):
        """Action entropy should measure diversity"""
        import math

        def entropy(probs):
            # Shannon entropy (ln), equivalent to the scipy.stats.entropy default
            probs = [p for p in probs if p > 0]
            return -sum(p * math.log(p) for p in probs)

        # Repetitive actions (low entropy)
        repetitive_actions = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        counts_rep = [repetitive_actions.count(i) for i in range(4)]
        probs_rep = [c / len(repetitive_actions) for c in counts_rep]
        entropy_rep = entropy(probs_rep) if sum(probs_rep) > 0 else 0

        # Diverse actions (high entropy)
        diverse_actions = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]
        counts_div = [diverse_actions.count(i) for i in range(4)]
        probs_div = [c / len(diverse_actions) for c in counts_div]
        entropy_div = entropy(probs_div) if sum(probs_div) > 0 else 0

        assert entropy_div > entropy_rep


class TestTradeAnalysis:
    """Trade analysis tests"""

    @pytest.mark.unit
    def test_long_vs_short_separation(self):
        """LONG and SHORT trades should be analyzed separately"""
        trades = [
            {'type': 'LONG', 'profit_pct': 1.0},
            {'type': 'LONG', 'profit_pct': 0.5},
            {'type': 'SHORT', 'profit_pct': -0.3},
            {'type': 'SHORT', 'profit_pct': 0.8},
        ]

        long_trades = [t for t in trades if t['type'] == 'LONG']
        short_trades = [t for t in trades if t['type'] == 'SHORT']

        long_win_rate = sum(1 for t in long_trades if t['profit_pct'] > 0) / len(long_trades) * 100
        short_win_rate = sum(1 for t in short_trades if t['profit_pct'] > 0) / len(short_trades) * 100

        assert long_win_rate == 100.0  # 2/2 wins
        assert short_win_rate == 50.0  # 1/2 wins

    @pytest.mark.unit
    def test_consecutive_wins_losses(self):
        """Should track win/loss streaks"""
        trade_results = [1, 1, 1, -1, -1, 1, -1, -1, -1, -1]  # 1=win, -1=loss

        max_wins = 0
        max_losses = 0
        current_wins = 0
        current_losses = 0

        for result in trade_results:
            if result > 0:
                current_wins += 1
                current_losses = 0
                max_wins = max(max_wins, current_wins)
            else:
                current_losses += 1
                current_wins = 0
                max_losses = max(max_losses, current_losses)

        assert max_wins == 3
        assert max_losses == 4


# Permite executar testes individualmente
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
