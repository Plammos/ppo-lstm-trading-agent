"""
Consistency Tests - Pytest Format
Verifies that all P&L functions use the same logic
"""

import pytest
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.strategy import rules, rewards


class TestPnLConsistency:
    """P&L formula consistency tests"""
    
    # Common parameters
    position_size = 0.01
    trading_fee = 0.0004
    entry_price = 100000.0
    entry_capital = position_size * entry_price
    entry_fee = entry_capital * trading_fee
    
    @pytest.mark.unit
    def test_short_price_increase_consistency(self):
        """SHORT with price rising 20% - all functions should return -20%"""
        current_price = 120000.0
        expected = -20.0  # SHORT loses when price rises
        
        # Function 1: check_catastrophic_stop
        _, unrealized_cat = rules.check_catastrophic_stop(
            'SHORT', self.entry_price, current_price, 
            self.entry_capital, self.entry_fee, self.position_size, self.trading_fee
        )
        
        # Function 2: check_stop_loss_or_max_time
        _, _, unrealized_stop = rules.check_stop_loss_or_max_time(
            'SHORT', self.entry_price, current_price,
            self.entry_capital, self.entry_fee, self.position_size, self.trading_fee,
            entry_step=0, current_step=1, enabled=True
        )
        
        # Function 3: calculate_unrealized_profit_pct
        unrealized_rewards = rewards.calculate_unrealized_profit_pct(
            'SHORT', self.position_size, self.entry_price, current_price,
            self.entry_capital, self.entry_fee, self.trading_fee
        )
        
        assert abs(unrealized_cat - expected) < 0.01, f"catastrophic_stop: {unrealized_cat} != {expected}"
        assert abs(unrealized_stop - expected) < 0.01, f"stop_loss: {unrealized_stop} != {expected}"
        assert abs(unrealized_rewards - expected) < 0.01, f"rewards: {unrealized_rewards} != {expected}"
    
    @pytest.mark.unit
    def test_long_price_decrease_consistency(self):
        """LONG with price falling 15% - all functions should return -15%"""
        current_price = 85000.0
        expected = -15.0  # LONG loses when price falls
        
        _, unrealized_cat = rules.check_catastrophic_stop(
            'LONG', self.entry_price, current_price,
            self.entry_capital, self.entry_fee, self.position_size, self.trading_fee
        )
        
        _, _, unrealized_stop = rules.check_stop_loss_or_max_time(
            'LONG', self.entry_price, current_price,
            self.entry_capital, self.entry_fee, self.position_size, self.trading_fee,
            entry_step=0, current_step=1, enabled=True
        )
        
        unrealized_rewards = rewards.calculate_unrealized_profit_pct(
            'LONG', self.position_size, self.entry_price, current_price,
            self.entry_capital, self.entry_fee, self.trading_fee
        )
        
        assert abs(unrealized_cat - expected) < 0.01
        assert abs(unrealized_stop - expected) < 0.01
        assert abs(unrealized_rewards - expected) < 0.01
    
    @pytest.mark.unit
    def test_long_price_increase_consistency(self):
        """LONG with price rising 10% - all functions should return +10%"""
        current_price = 110000.0
        expected = 10.0  # LONG gains when price rises
        
        _, unrealized_cat = rules.check_catastrophic_stop(
            'LONG', self.entry_price, current_price,
            self.entry_capital, self.entry_fee, self.position_size, self.trading_fee
        )
        
        _, _, unrealized_stop = rules.check_stop_loss_or_max_time(
            'LONG', self.entry_price, current_price,
            self.entry_capital, self.entry_fee, self.position_size, self.trading_fee,
            entry_step=0, current_step=1, enabled=True
        )
        
        unrealized_rewards = rewards.calculate_unrealized_profit_pct(
            'LONG', self.position_size, self.entry_price, current_price,
            self.entry_capital, self.entry_fee, self.trading_fee
        )
        
        assert abs(unrealized_cat - expected) < 0.01
        assert abs(unrealized_stop - expected) < 0.01
        assert abs(unrealized_rewards - expected) < 0.01
    
    @pytest.mark.unit
    def test_short_price_decrease_consistency(self):
        """SHORT with price falling 5% - all functions should return +5%"""
        current_price = 95000.0
        expected = 5.0  # SHORT gains when price falls
        
        _, unrealized_cat = rules.check_catastrophic_stop(
            'SHORT', self.entry_price, current_price,
            self.entry_capital, self.entry_fee, self.position_size, self.trading_fee
        )
        
        _, _, unrealized_stop = rules.check_stop_loss_or_max_time(
            'SHORT', self.entry_price, current_price,
            self.entry_capital, self.entry_fee, self.position_size, self.trading_fee,
            entry_step=0, current_step=1, enabled=True
        )
        
        unrealized_rewards = rewards.calculate_unrealized_profit_pct(
            'SHORT', self.position_size, self.entry_price, current_price,
            self.entry_capital, self.entry_fee, self.trading_fee
        )
        
        assert abs(unrealized_cat - expected) < 0.01
        assert abs(unrealized_stop - expected) < 0.01
        assert abs(unrealized_rewards - expected) < 0.01


class TestCatastrophicStop:
    """Catastrophic stop loss tests"""
    
    position_size = 0.01
    trading_fee = 0.0004
    entry_price = 100000.0
    entry_capital = position_size * entry_price
    entry_fee = entry_capital * trading_fee
    
    @pytest.mark.unit
    def test_long_triggers_at_minus_3_percent(self):
        """LONG should trigger stop when loss >= 3%"""
        current_price = 96900.0  # -3.1%
        
        should_stop, unrealized = rules.check_catastrophic_stop(
            'LONG', self.entry_price, current_price,
            self.entry_capital, self.entry_fee, self.position_size, self.trading_fee,
            catastrophic_loss_pct=-3.0
        )
        
        assert should_stop is True
        assert unrealized < -3.0
    
    @pytest.mark.unit
    def test_long_does_not_trigger_below_threshold(self):
        """LONG should not trigger stop when loss < 3%"""
        current_price = 98000.0  # -2%
        
        should_stop, unrealized = rules.check_catastrophic_stop(
            'LONG', self.entry_price, current_price,
            self.entry_capital, self.entry_fee, self.position_size, self.trading_fee,
            catastrophic_loss_pct=-3.0
        )
        
        assert should_stop is False
        assert unrealized > -3.0
    
    @pytest.mark.unit
    def test_short_triggers_at_minus_3_percent(self):
        """SHORT should trigger stop when loss >= 3%"""
        current_price = 103100.0  # +3.1% = -3.1% for SHORT
        
        should_stop, unrealized = rules.check_catastrophic_stop(
            'SHORT', self.entry_price, current_price,
            self.entry_capital, self.entry_fee, self.position_size, self.trading_fee,
            catastrophic_loss_pct=-3.0
        )
        
        assert should_stop is True
        assert unrealized < -3.0
    
    @pytest.mark.unit
    def test_short_does_not_trigger_below_threshold(self):
        """SHORT should not trigger stop when loss < 3%"""
        current_price = 102000.0  # +2% = -2% for SHORT
        
        should_stop, unrealized = rules.check_catastrophic_stop(
            'SHORT', self.entry_price, current_price,
            self.entry_capital, self.entry_fee, self.position_size, self.trading_fee,
            catastrophic_loss_pct=-3.0
        )
        
        assert should_stop is False
        assert unrealized > -3.0


class TestUnifiedPnLFunction:
    """Unified P&L function tests"""
    
    @pytest.mark.unit
    def test_long_profit(self):
        """LONG with profit"""
        from src.strategy.utils import calculate_unrealized_pct
        result = calculate_unrealized_pct('LONG', 100.0, 110.0)
        assert abs(result - 10.0) < 0.01
    
    @pytest.mark.unit
    def test_long_loss(self):
        """LONG with loss"""
        from src.strategy.utils import calculate_unrealized_pct
        result = calculate_unrealized_pct('LONG', 100.0, 90.0)
        assert abs(result - (-10.0)) < 0.01
    
    @pytest.mark.unit
    def test_short_profit(self):
        """SHORT with profit"""
        from src.strategy.utils import calculate_unrealized_pct
        result = calculate_unrealized_pct('SHORT', 100.0, 90.0)
        assert abs(result - 10.0) < 0.01
    
    @pytest.mark.unit
    def test_short_loss(self):
        """SHORT with loss"""
        from src.strategy.utils import calculate_unrealized_pct
        result = calculate_unrealized_pct('SHORT', 100.0, 110.0)
        assert abs(result - (-10.0)) < 0.01
    
    @pytest.mark.unit
    def test_zero_entry_price_protection(self):
        """Protection against division by zero"""
        from src.strategy.utils import calculate_unrealized_pct
        result = calculate_unrealized_pct('LONG', 0.0, 100.0)
        assert result == 0.0


# Permite executar testes individualmente
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
