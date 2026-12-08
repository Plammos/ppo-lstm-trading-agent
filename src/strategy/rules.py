"""
Trading Rules - News-Guarded Baseline (v12)
Pure functions for execution and validation logic
No dependence on state or class
AUDITED: All functions use Futures (USDT-M) math
"""

from typing import Dict, Optional, Tuple

from config import strategy

from .utils import calculate_unrealized_pct

# ==============================================================================
# HELPER: Alias for the unified function (keeps compatibility)
# ==============================================================================


def _calculate_unrealized_pct(
    position_type: str, entry_price: float, current_price: float
) -> float:
    """
    Alias for the unified function in utils.py
    Kept for compatibility with existing code
    """
    return calculate_unrealized_pct(position_type, entry_price, current_price)


# ==============================================================================
# RISK MANAGEMENT: Catastrophic Stop Loss
# ==============================================================================


def check_catastrophic_stop(
    position_type: str,
    entry_price: float,
    current_price: float,
    entry_capital: float,
    entry_fee: float,
    position_size: float,
    trading_fee: float,
    catastrophic_loss_pct: float = None,
    enabled: bool = None,
) -> Tuple[bool, Optional[float]]:
    """
    Checks whether a catastrophic loss was reached (must close IMMEDIATELY)

    Args:
        position_type: 'LONG' or 'SHORT'
        entry_price: Entry price
        current_price: Current price
        entry_capital: Invested capital
        entry_fee: Entry fee
        position_size: Position size in BTC
        trading_fee: Trading fee
        catastrophic_loss_pct: Catastrophic loss limit (default: config, e.g. -3%)
        enabled: Whether enabled (default: config)

    Returns:
        (should_stop, unrealized_pct):
            - should_stop: True if the position must be closed IMMEDIATELY
            - unrealized_pct: Current loss in % (for logging)

    Notes:
        - News-Guarded Baseline (v12): -3% stop loss
        - Prevents a single trade from wrecking the training average
        - Ends the EPISODE when triggered
    """
    if enabled is None:
        enabled = strategy.ENABLE_CATASTROPHIC_STOP
    if catastrophic_loss_pct is None:
        catastrophic_loss_pct = strategy.CATASTROPHIC_LOSS_PCT

    if not enabled:
        return False, None

    # Uses the unified helper function (FUTURES MODEL - Pure Price Change)
    unrealized_pct = _calculate_unrealized_pct(position_type, entry_price, current_price)

    # Check whether the catastrophic limit was reached
    should_stop = unrealized_pct <= catastrophic_loss_pct

    return should_stop, unrealized_pct


# ==============================================================================
# RISK MANAGEMENT: Stop Loss & Max Holding Time
# ==============================================================================


def check_stop_loss_or_max_time(
    position_type: str,
    entry_price: float,
    current_price: float,
    entry_capital: float,
    entry_fee: float,
    position_size: float,
    trading_fee: float,
    entry_step: int,
    current_step: int,
    stop_loss_pct: float = None,
    max_holding_time: int = None,
    enabled: bool = None,
) -> Tuple[bool, Optional[str], Optional[float]]:
    """
    Checks whether the stop loss or the maximum holding time was reached

    Args:
        position_type: 'LONG' or 'SHORT'
        entry_price: Entry price
        current_price: Current price
        entry_capital: Invested capital
        entry_fee: Entry fee
        position_size: Position size in BTC
        trading_fee: Trading fee
        entry_step: Entry step
        current_step: Current step
        stop_loss_pct: Stop loss limit (default: config, e.g. -2%)
        max_holding_time: Maximum time in steps (default: config)
        enabled: Whether enabled (default: config)

    Returns:
        (should_exit, exit_reason, unrealized_pct):
            - should_exit: True if the position must be closed
            - exit_reason: 'STOP_LOSS' or 'MAX_TIME' or None
            - unrealized_pct: Current profit/loss in %

    Notes:
        - Stop Loss: -2% (less aggressive than catastrophic)
        - Max Time: Prevents infinite bag-holding
        - Does NOT end the episode (only closes the trade)
    """
    # P1 (Decouple Max Time):
    # - MAX_TIME must be checked regardless of the ENABLE_STOP_LOSS flag.
    # - If stop-loss is disabled, we skip only the price check,
    #   but still close on time when max_holding_time > 0.
    stop_loss_enabled = strategy.ENABLE_STOP_LOSS if enabled is None else bool(enabled)
    if stop_loss_pct is None:
        stop_loss_pct = strategy.STOP_LOSS_PCT
    if max_holding_time is None:
        max_holding_time = strategy.MAX_HOLDING_TIME

    # Compute current P&L in % (useful for logging; cheap and consistent)
    unrealized_pct = _calculate_unrealized_pct(position_type, entry_price, current_price)

    # 1) Price-based Stop Loss (only if enabled)
    if stop_loss_enabled and unrealized_pct <= stop_loss_pct:
        return True, "STOP_LOSS", unrealized_pct

    # 2) Max Holding Time (independent of stop-loss)
    holding_time = current_step - entry_step
    if (
        max_holding_time is not None
        and int(max_holding_time) > 0
        and holding_time >= int(max_holding_time)
    ):
        return True, "MAX_TIME", unrealized_pct

    return False, None, unrealized_pct


# ==============================================================================
# INTRABAR STOPS / TAKE PROFIT (Worst case)
# ==============================================================================


def calculate_stop_price(entry_price: float, stop_loss_pct: float) -> float:
    """
    Converts a stop in % (e.g. -2.5) into an absolute price.

    Notes:
        - For LONG, stop_loss_pct is negative → stop_price < entry_price
        - For SHORT, stop_loss_pct is the SAME value (negative), but the stop level is above the entry
          (e.g. a -2.5% loss on SHORT occurs when price rises +2.5%).
    """
    return entry_price * (1.0 + (stop_loss_pct / 100.0))


def calculate_take_profit_price(
    entry_price: float, take_profit_pct: float, position_type: str
) -> float:
    """
    Converts take profit in % (positive) into an absolute price.

    - LONG: tp_price = entry * (1 + tp_pct/100)
    - SHORT: tp_price = entry * (1 - tp_pct/100)
    """
    if take_profit_pct is None:
        raise ValueError("take_profit_pct cannot be None")
    if position_type == "LONG":
        return entry_price * (1.0 + (take_profit_pct / 100.0))
    if position_type == "SHORT":
        return entry_price * (1.0 - (take_profit_pct / 100.0))
    raise ValueError(f"Invalid position_type: {position_type}")


def check_intrabar_exit(
    position_type: str,
    entry_price: float,
    candle_high: float,
    candle_low: float,
    *,
    stop_loss_pct: Optional[float] = None,
    take_profit_pct: Optional[float] = None,
) -> Tuple[bool, Optional[str], Optional[float], bool, bool]:
    """
    Checks intrabar whether Stop Loss and/or Take Profit was touched.

    Rules:
      - LONG: stop if low <= stop_price; TP if high >= tp_price
      - SHORT: stop if high >= stop_price_short; TP if low <= tp_price_short
      - Conflict (touched both stop and TP in the same candle): assumes WORST CASE (STOP first)

    Returns:
      (should_exit, exit_reason, exit_price, hit_stop, hit_tp)
    """
    hit_stop = False
    hit_tp = False
    exit_price = None
    exit_reason = None

    # Stop Loss (if configured)
    if stop_loss_pct is not None:
        if position_type == "LONG":
            stop_price = calculate_stop_price(entry_price, stop_loss_pct)
            if candle_low <= stop_price:
                hit_stop = True
        elif position_type == "SHORT":
            # For SHORT, the loss occurs when price rises; the level is entry*(1 - stop_loss_pct/100)
            stop_price = entry_price * (1.0 - (stop_loss_pct / 100.0))
            if candle_high >= stop_price:
                hit_stop = True
        else:
            raise ValueError(f"Invalid position_type: {position_type}")

    # Take Profit (if configured)
    if take_profit_pct is not None:
        tp_price = calculate_take_profit_price(entry_price, take_profit_pct, position_type)
        if position_type == "LONG":
            if candle_high >= tp_price:
                hit_tp = True
        elif position_type == "SHORT":
            if candle_low <= tp_price:
                hit_tp = True
        else:
            raise ValueError(f"Invalid position_type: {position_type}")

    if not hit_stop and not hit_tp:
        return False, None, None, False, False

    # Conflict: worst case (STOP first)
    if hit_stop:
        if position_type == "LONG":
            exit_price = calculate_stop_price(entry_price, stop_loss_pct)  # type: ignore[arg-type]
        else:  # SHORT
            exit_price = entry_price * (1.0 - (stop_loss_pct / 100.0))  # type: ignore[operator]
        exit_reason = "STOP_LOSS"
        return True, exit_reason, float(exit_price), hit_stop, hit_tp

    # TP only
    exit_price = calculate_take_profit_price(entry_price, take_profit_pct, position_type)  # type: ignore[arg-type]
    exit_reason = "TAKE_PROFIT"
    return True, exit_reason, float(exit_price), hit_stop, hit_tp


# ==============================================================================
# UTILITY: Calculates Closing Profit
# ==============================================================================


def calculate_close_profit(
    position_type: str,
    position_size: float,
    entry_price: float,
    exit_price: float,
    entry_capital: float,
    entry_fee: float,
    trading_fee: float,
) -> Tuple[float, float]:
    """
    Calculates profit when closing a position (USD and %) - FUTURES MODEL (USDT-M)

    Args:
        position_type: 'LONG' or 'SHORT'
        position_size: Position size in BTC
        entry_price: Entry price
        exit_price: Exit price
        entry_capital: Reserved margin (position_size * entry_price)
        entry_fee: Entry fee (already paid)
        trading_fee: Trading fee (for the exit fee)

    Returns:
        (trade_profit_usd, trade_profit_pct):
            - trade_profit_usd: Realized P&L in USD (fees already deducted)
            - trade_profit_pct: Profit in % on margin

    Notes:
        FUTURES MODEL (USDT-M):
        - LONG: P&L = (exit_price - entry_price) * size - exit_fee
        - SHORT: P&L = (entry_price - exit_price) * size - exit_fee
        - Entry fees were ALREADY paid (we do not subtract them again)
        - P&L % is computed on margin (entry_capital)
    """
    # Compute exit fee
    exit_value = position_size * exit_price
    exit_fee = exit_value * trading_fee

    if position_type == "LONG":
        # LONG on Futures: profit if price rises
        # P&L = (exit_price - entry_price) * size - exit_fee
        price_diff = exit_price - entry_price
        gross_pnl = price_diff * position_size
        trade_profit = gross_pnl - exit_fee

        # % on initial margin
        trade_profit_pct = (trade_profit / entry_capital) * 100

    elif position_type == "SHORT":
        # SHORT on Futures: profit if price falls
        # P&L = (entry_price - exit_price) * size - exit_fee
        price_diff = entry_price - exit_price
        gross_pnl = price_diff * position_size
        trade_profit = gross_pnl - exit_fee

        # % on initial margin
        trade_profit_pct = (trade_profit / entry_capital) * 100

    else:
        raise ValueError(f"Invalid position_type: {position_type}. Must be 'LONG' or 'SHORT'")

    return trade_profit, trade_profit_pct


# ==============================================================================
# VALIDATION: Sufficient Capital Check
# ==============================================================================


def can_open_position(
    capital: float, position_size: float, current_price: float, trading_fee: float
) -> Tuple[bool, float, float]:
    """
    Checks whether there is enough capital to open a position - FUTURES MODEL (USDT-M)

    Args:
        capital: Available capital
        position_size: Desired position size in BTC
        current_price: Current price
        trading_fee: Trading fee

    Returns:
        (can_open, position_cost, total_cost):
            - can_open: True if the position can be opened
            - position_cost: Required margin (position_size * price)
            - total_cost: Margin + entry fee

    Notes:
        FUTURES MODEL:
        - We check whether capital >= margin + fee
        - In practice, only the FEE is debited from capital
        - The margin (position_cost) is reserved but does not leave the capital
        - total_cost is used for validation only
    """
    position_cost = position_size * current_price
    entry_fee = position_cost * trading_fee
    total_cost = position_cost + entry_fee

    # Check whether we have enough capital to cover margin + fee
    can_open = total_cost <= capital

    return can_open, position_cost, total_cost


# ==============================================================================
# UTILITY: Creates a Trade Record
# ==============================================================================


def create_trade_record(
    position_type: str,
    entry_step: int,
    exit_step: int,
    entry_price: float,
    exit_price: float,
    trade_profit_pct: float,
    trade_profit_usd: float,
    forced_close: Optional[str] = None,
) -> Dict:
    """
    Creates a structured trade record

    Args:
        position_type: 'LONG' or 'SHORT'
        entry_step: Entry step
        exit_step: Exit step
        entry_price: Entry price
        exit_price: Exit price
        trade_profit_pct: Profit in %
        trade_profit_usd: Profit in USD
        forced_close: Reason for the forced close (optional)

    Returns:
        Dictionary with trade information

    Notes:
        - Used for logging and analysis
        - forced_close: 'CATASTROPHIC_STOP', 'STOP_LOSS', 'MAX_TIME', etc.
    """
    trade = {
        "type": position_type,
        "entry_step": entry_step,
        "exit_step": exit_step,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "profit_pct": trade_profit_pct,
        "profit_usd": trade_profit_usd,
    }

    if forced_close:
        trade["forced_close"] = forced_close

    return trade
