"""
Strategy Utilities - Shared Functions
Pure functions used by multiple modules (rewards.py, rules.py)
DRY Principle: Avoids code duplication
"""

from typing import Literal


def calculate_unrealized_pct(
    position_type: Literal["LONG", "SHORT"], entry_price: float, current_price: float
) -> float:
    """
    Calculates unrealized PnL in % (FUTURES MODEL - Pure Price Change)

    UNIFIED FORMULA used throughout the system:
    - LONG: Profit if price RISES → ((current - entry) / entry) * 100
    - SHORT: Profit if price FALLS → ((entry - current) / entry) * 100

    Args:
        position_type: 'LONG' or 'SHORT'
        entry_price: Entry price
        current_price: Current price

    Returns:
        float: Profit/loss percentage (positive = profit, negative = loss)

    Notes:
        This function returns the PERCENTAGE PRICE CHANGE, not the return on margin.
        For P&L on margin, use calculate_close_profit() in rules.py.

    Examples:
        >>> calculate_unrealized_pct('LONG', 100000, 101000)
        1.0  # +1% because price rose 1%

        >>> calculate_unrealized_pct('SHORT', 100000, 99000)
        1.0  # +1% because price fell 1% (profit on SHORT)

        >>> calculate_unrealized_pct('LONG', 100000, 99000)
        -1.0  # -1% because price fell (loss on LONG)
    """
    if entry_price <= 0:
        return 0.0

    if position_type == "LONG":
        return ((current_price - entry_price) / entry_price) * 100
    elif position_type == "SHORT":
        return ((entry_price - current_price) / entry_price) * 100
    else:
        return 0.0
