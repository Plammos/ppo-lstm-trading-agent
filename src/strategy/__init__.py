"""
Strategy Module - News-Guarded Baseline (v12)
Pure functions for reward shaping and trading rules
"""

from . import rewards, rules, utils
from .rewards import calculate_unrealized_profit_pct  # Wrapper with legacy parameters
from .rewards import (
    calculate_catastrophic_reward,
    calculate_close_reward,
    calculate_entry_reward,
    calculate_hold_no_position_reward,
    calculate_hold_with_position_reward,
    calculate_invalid_action_reward,
)
from .rules import (
    calculate_close_profit,
    can_open_position,
    check_catastrophic_stop,
    check_stop_loss_or_max_time,
    create_trade_record,
)
from .utils import calculate_unrealized_pct  # Unified P&L function

__all__ = [
    "rewards",
    "rules",
    "utils",
    # Utils (unified function)
    "calculate_unrealized_pct",
    # Rewards
    "calculate_entry_reward",
    "calculate_close_reward",
    "calculate_hold_no_position_reward",
    "calculate_hold_with_position_reward",
    "calculate_invalid_action_reward",
    "calculate_catastrophic_reward",
    "calculate_unrealized_profit_pct",
    # Rules
    "check_catastrophic_stop",
    "check_stop_loss_or_max_time",
    "calculate_close_profit",
    "can_open_position",
    "create_trade_record",
]
