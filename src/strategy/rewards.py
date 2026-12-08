"""
Reward Shaping - News-Guarded Baseline (v12)
Pure functions for reward calculation
No dependence on state or class
"""

from typing import Dict

from config import strategy

from .utils import calculate_unrealized_pct


def calculate_entry_reward(entry_fee: float, position_cost: float) -> Dict[str, float]:
    """
    Calculates the reward for opening a position (LONG or SHORT)

    Args:
        entry_fee: Entry fee in USD
        position_cost: Position cost in USD

    Returns:
        Dict with 'reward', 'fee_penalty'

    Notes:
        - Fee penalty: ~-0.02% (V11: Reduced to encourage trades)
    """
    # Penalizes the entry fee cost (V11.3: Kept from V11)
    fee_penalty_pct = (entry_fee / position_cost) * 100
    scaling = getattr(strategy, "ENTRY_FEE_SCALING", 0.5)
    reward = -fee_penalty_pct * scaling

    return {
        "reward": reward,
        "fee_penalty": -fee_penalty_pct * scaling,
    }


# ==============================================================================
# REWARD: Closing a Position (CLOSE)
# ==============================================================================


def calculate_close_reward(
    trade_profit_pct: float,
    profit_multiplier: float = None,
    loss_multiplier: float = None,
    close_bonus: float = None,
    min_profit_for_bonus: float = None,
) -> Dict[str, float]:
    """
    Calculates the reward for closing a position

    Args:
        trade_profit_pct: Trade profit percentage (positive or negative)
        profit_multiplier: Profit multiplier (default: config)
        loss_multiplier: Loss multiplier (default: config)
        close_bonus: Bonus for closing at a profit (default: config)
        min_profit_for_bonus: Minimum profit to earn the bonus (default: config)

    Returns:
        Dict with 'reward', 'base_reward', 'close_bonus' (optional)

    Notes:
        - Profit: reward = profit_pct * 2.0 + bonus (if > 0.3%)
        - Loss: reward = profit_pct * 2.0 (symmetric - V8)
        - Anti-scalping bonus: only if profit > 0.3% (3x fees)
    """
    if profit_multiplier is None:
        profit_multiplier = strategy.PROFIT_MULTIPLIER
    if loss_multiplier is None:
        loss_multiplier = strategy.LOSS_MULTIPLIER
    if close_bonus is None:
        close_bonus = strategy.CLOSE_BONUS
    if min_profit_for_bonus is None:
        min_profit_for_bonus = strategy.MIN_PROFIT_FOR_BONUS

    result = {}

    if trade_profit_pct > 0:
        # Profit: Proportional reward
        base_reward = trade_profit_pct * profit_multiplier
        reward = base_reward

        result["base_reward"] = base_reward

        # Anti-scalping bonus: only if the profit is significant
        if trade_profit_pct >= min_profit_for_bonus:
            reward += close_bonus
            result["close_bonus"] = close_bonus
    else:
        # Loss: Asymmetric penalty (stronger)
        reward = trade_profit_pct * loss_multiplier
        result["base_reward"] = reward

    result["reward"] = reward
    return result


# ==============================================================================
# REWARD: HOLD without a Position
# ==============================================================================


def calculate_hold_no_position_reward(hold_penalty: float = None) -> Dict[str, float]:
    """
    Calculates the reward for HOLD without a position

    Args:
        hold_penalty: Penalty for staying out of the market (default: config)

    Returns:
        Dict with 'reward'

    Notes:
        - Small penalty (-0.01) to encourage participation
    """
    if hold_penalty is None:
        hold_penalty = strategy.HOLD_PENALTY

    return {
        "reward": hold_penalty,
        "hold_penalty": hold_penalty,
    }


# ==============================================================================
# REWARD: HOLD with a Position (Unrealized P&L)
# ==============================================================================


def calculate_hold_with_position_reward(
    unrealized_profit_pct: float,
    steps_in_distress: int = 0,  # NEW: Time in "distress" (loss > threshold)
    profit_multiplier: float = None,
    loss_multiplier: float = None,
    holding_loss_threshold: float = None,
    holding_loss_penalty: float = None,
    holding_loss_growth_factor: float = None,  # NEW: Growth factor
) -> Dict[str, float]:
    """
    Calculates the reward for HOLD with an open position

    Args:
        unrealized_profit_pct: Unrealized profit in %
        steps_in_distress: Number of consecutive steps with loss > threshold
        profit_multiplier: Profit multiplier (default: config)
        loss_multiplier: Loss multiplier (default: config)
        holding_loss_threshold: Loss limit for the extra penalty (default: config)
        holding_loss_penalty: Base penalty for holding a loss (default: config)
        holding_loss_growth_factor: Penalty growth factor (default: config)
        unrealized_scaling: Scaling factor for bonus/penalty (default: config)
        progressive_penalty_cap: Cap for the penalty (default: config)

    Returns:
        Dict with 'reward', 'unrealized_bonus/penalty', 'holding_loss_penalty' (optional)

    Notes:
        - Unrealized profit: small continuous bonus (0.005x)
        - Unrealized loss: small continuous penalty (0.005x)
        - Baseline v7: If loss > -1%, applies an EXPONENTIAL penalty
          Penalty = Base * (Factor ^ Steps)
          This creates a growing sense of urgency to close bad positions.
    """
    if profit_multiplier is None:
        profit_multiplier = strategy.PROFIT_MULTIPLIER
    if loss_multiplier is None:
        loss_multiplier = strategy.LOSS_MULTIPLIER
    if holding_loss_threshold is None:
        holding_loss_threshold = strategy.HOLDING_LOSS_THRESHOLD
    if holding_loss_penalty is None:
        holding_loss_penalty = strategy.HOLDING_LOSS_PENALTY
    if holding_loss_growth_factor is None:
        holding_loss_growth_factor = getattr(strategy, "HOLDING_LOSS_GROWTH_FACTOR", 1.0)

    unrealized_scaling = getattr(strategy, "UNREALIZED_SCALING", 0.005)
    progressive_penalty_cap = getattr(strategy, "PROGRESSIVE_PENALTY_CAP", -1.0)

    reward = 0.0
    result = {"unrealized_profit_pct": unrealized_profit_pct}

    if unrealized_profit_pct < 0:
        # Penalizes holding losses
        unrealized_penalty = unrealized_profit_pct * loss_multiplier * unrealized_scaling
        reward += unrealized_penalty
        result["unrealized_penalty"] = unrealized_penalty

        # Baseline v7: Progressive Anti-Bag-Holding
        # If steps_in_distress > 0, the position is in the danger zone
        if steps_in_distress > 0:
            # Compute exponential penalty: Base * (Factor ^ Steps)
            # Ex: -0.02 * (1.05 ^ 10) = -0.032
            # Ex: -0.02 * (1.05 ^ 50) = -0.23
            progressive_penalty = holding_loss_penalty * (
                holding_loss_growth_factor**steps_in_distress
            )

            # Clamp the limit so the gradient does not explode
            progressive_penalty = max(progressive_penalty, progressive_penalty_cap)

            reward += progressive_penalty
            result["holding_loss_penalty"] = progressive_penalty
            result["holding_loss_active"] = True
            result["distress_steps"] = steps_in_distress
    else:
        # Reward for holding profits
        unrealized_bonus = unrealized_profit_pct * profit_multiplier * unrealized_scaling
        # IMPROVEMENT: Maximum CAP to avoid infinite holding (V11.3: Centralized)
        from config import ml_params

        max_hold_reward = getattr(ml_params, "MAX_HOLD_REWARD", 0.1)
        unrealized_bonus = min(unrealized_bonus, max_hold_reward)
        reward += unrealized_bonus
        result["unrealized_bonus"] = unrealized_bonus
        result["capped"] = unrealized_bonus == max_hold_reward

    result["reward"] = reward
    return result


# ==============================================================================
# REWARD: Invalid Action
# ==============================================================================


def calculate_invalid_action_reward(invalid_penalty: float = None) -> Dict[str, float]:
    """
    Calculates the reward for an invalid action

    Args:
        invalid_penalty: Penalty for an invalid action (default: config)

    Returns:
        Dict with 'reward'

    Notes:
        - Invalid actions: buying without capital, closing without a position, etc.
    """
    if invalid_penalty is None:
        invalid_penalty = strategy.INVALID_ACTION_PENALTY

    return {
        "reward": invalid_penalty,
        "invalid_penalty": invalid_penalty,
    }


# ==============================================================================
# REWARD: Catastrophic Stop (Forced Exit)
# ==============================================================================


def calculate_catastrophic_reward(catastrophic_penalty: float = None) -> Dict[str, float]:
    """
    Calculates the reward for a forced exit due to catastrophic loss

    Args:
        catastrophic_penalty: Massive penalty (default: config)

    Returns:
        Dict with 'reward'

    Notes:
        - Extreme penalty to teach the agent to NEVER let a loss reach this level
        - Ends the episode immediately
    """
    if catastrophic_penalty is None:
        catastrophic_penalty = strategy.CATASTROPHIC_PENALTY

    return {
        "reward": catastrophic_penalty,
        "catastrophic_penalty": catastrophic_penalty,
    }


# ==============================================================================
# UTILITY: Calculates Unrealized Profit (consistent with Close)
# ==============================================================================


def calculate_unrealized_profit_pct(
    position_type: str,
    position_size: float,  # DEPRECATED: Unused, kept for compatibility
    entry_price: float,
    current_price: float,
    entry_capital: float,  # DEPRECATED: Unused, kept for compatibility
    entry_fee: float,  # DEPRECATED: Unused, kept for compatibility
    trading_fee: float,  # DEPRECATED: Unused, kept for compatibility
) -> float:
    """
    Calculates unrealized profit % - FUTURES MODEL (Pure Price Change)

    Args:
        position_type: 'LONG' or 'SHORT'
        position_size: [DEPRECATED] Unused, kept for compatibility
        entry_price: Entry price
        current_price: Current price
        entry_capital: [DEPRECATED] Unused, kept for compatibility
        entry_fee: [DEPRECATED] Unused, kept for compatibility
        trading_fee: [DEPRECATED] Unused, kept for compatibility

    Returns:
        Unrealized profit as a percentage

    Notes:
        FUTURES MODEL:
        - LONG: ((current - entry) / entry) * 100
        - SHORT: ((entry - current) / entry) * 100
        - Price change only, without considering fees
        - Uses the unified function from src.strategy.utils

    Deprecation Warning:
        The parameters position_size, entry_capital, entry_fee and trading_fee
        are kept only for compatibility with existing code.
        Use calculate_unrealized_pct(position_type, entry_price, current_price)
        directly for new code.
    """
    return calculate_unrealized_pct(position_type, entry_price, current_price)
