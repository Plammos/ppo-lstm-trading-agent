"""
Trading Environment for Reinforcement Learning - V12 NEWS GUARD
Gymnasium (OpenAI Gym) compatible.

Features:
    - 22 technical features (Price Action, Trend, Volume Profile, Macro SPX, News Guard)
    - Dynamic Trailing Stop (activates at +2.5%, distance 2.5%)
    - Catastrophic Stop (-5%) with a pure penalty
    - News Guard: Automatic protection against FOMC, CPI, NFP, etc.
    - BTC-SPX correlation for macro sentiment
"""

from typing import Optional, Tuple

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from config import ml_params
from config import strategy as strategy_config
from config import trading
from src.data import build_features
from src.strategy import rewards, rules


class TradingEnv(gym.Env):
    """
    Trading environment for BTC/USDT Futures (V12 NEWS GUARD)

    State (Observation):
        - 22 technical features (Price Action, Trend, Volume Profile, Macro, News)
        - Current position information (type, has_position)
        - Unrealized Profit/Loss

    Actions:
        0 = HOLD (keep current state)
        1 = BUY_LONG (open long position)
        2 = CLOSE (close current position)
        3 = SELL_SHORT (open short position)

    Automatic Protections:
        - News Guard: Closes positions and blocks entries before FOMC/CPI/NFP
        - Trailing Stop: Protects profits (+2.5% activation, 2.5% distance)
        - Catastrophic Stop: Stop loss at -5% (ends the episode in training)

    Reward:
        - Pure Profit % (1:1 multiplier)
        - Progressive penalty for Bag-Holding (>-0.5%)
        - Optional normalization via VecNormalize
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        df: pd.DataFrame,
        initial_capital: float = trading.INITIAL_CAPITAL,
        trading_fee: float = trading.TRADING_FEE,
        slippage: float = trading.SLIPPAGE,
        position_size: float = trading.POSITION_SIZE,
        lookback_window: int = ml_params.LOOKBACK_WINDOW,
        max_steps: Optional[int] = None,
        use_lstm: bool = True,  # NEW: Enables LSTM mode (sequences)
        skip_features: bool = False,  # OPTIMIZATION: Skips feature calculation if already computed
        random_start: bool = False,  # TRAINING: random start to decorrelate episodes
        training: bool = True,  # NEW: If False, catastrophic stop does not end the episode
    ):
        super().__init__()

        self.df = df.reset_index(drop=True)
        self.initial_capital = initial_capital
        self.trading_fee = trading_fee
        self.slippage = slippage
        self.position_size = position_size  # Fixed position size in BTC
        self.lookback_window = lookback_window
        self.use_lstm = use_lstm
        self.random_start = random_start
        self.training = training

        # OPTIMIZATION: Compute features only when needed
        # If skip_features=True, assume features were already computed
        if not skip_features:
            self._calculate_features()
        else:
            # Validate that features exist
            missing_features = [f for f in strategy_config.FEATURES if f not in self.df.columns]
            if missing_features:
                raise ValueError(f"Missing features (skip_features=True): {missing_features}")

        # Compute max_steps AFTER dropna() on the features
        self.max_steps = max_steps or len(self.df) - lookback_window

        # OPTIMIZATION: Cache feature column indices (avoids get_loc() on every observation)
        self._feature_cols = np.array(
            [self.df.columns.get_loc(f) for f in strategy_config.FEATURES], dtype=np.int32
        )

        # Define action and observation spaces
        self.action_space = spaces.Discrete(4)  # 0=HOLD, 1=BUY_LONG, 2=CLOSE, 3=SELL_SHORT

        # Observation space depends on the mode
        n_features = len(strategy_config.FEATURES)

        if use_lstm:
            # LSTM mode: returns a sequence of lookback_window candles
            # Shape: (lookback_window * n_features + 3,)
            # 3 = has_position, position_profit, position_type
            obs_shape = lookback_window * n_features + 3
        else:
            # MLP mode (original): returns only the current candle
            # Shape: (n_features + 3,)
            obs_shape = n_features + 3

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_shape,), dtype=np.float32
        )

        # Internal state
        self.current_step = 0
        self.episode_start_step = 0  # used for truncation by max_steps
        self.capital = initial_capital
        self.position = None  # None or {'size': float, 'entry_price': float, 'entry_step': int}
        self.trades = []
        self.total_profit = 0
        self.steps_in_distress = 0  # NEW (Iteration 7): Counter of steps at a loss

    def _calculate_features(self):
        """
        Computes technical indicators using the centralized module

        REFACTORED (Iteration 6 - PHASE 3):
        - Uses src.data.build_features() to centralize logic
        - Ensures parity with the backtester and live trader
        - Features configured in config.strategy.FEATURES
        """
        # Use the centralized feature engineering function
        self.df = build_features(self.df, feature_list=strategy_config.FEATURES, drop_na=True)

    def reset(
        self, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> Tuple[np.ndarray, dict]:
        """Resets the environment for a new episode

        LOOK-AHEAD FIX (Iteration 7):
        - current_step starts at lookback_window (not lookback_window - 1)
        - _get_observation() uses candles [0 : lookback_window] (closed, does not include the current step)
        - Execution at step lookback_window uses that candle's 'open'
        """
        super().reset(seed=seed)

        # Define the episode start:
        # - default: deterministic (lookback_window)
        # - training: random start (decorrelates episodes, improves exploration)
        min_start = self.lookback_window
        # Ensure enough "runway" for a full episode (when possible)
        max_start = max(min_start, (len(self.df) - 2) - int(self.max_steps))
        if self.random_start and max_start > min_start:
            self.current_step = int(self.np_random.integers(min_start, max_start + 1))
        else:
            # LOOK-AHEAD FIX: start at lookback_window to have lookback_window CLOSED candles
            self.current_step = min_start

        self.episode_start_step = self.current_step
        self.capital = self.initial_capital
        self.position = None
        self.trades = []
        self.total_profit = 0
        self.steps_in_distress = 0
        self.peak_unrealized_pct = 0.0  # V11.3: Tracking for Trailing Stop

        return self._get_observation(), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Executes an action in the environment (REFACTORED - Iteration 6 PHASE 4)

        It is now a clean ORCHESTRATOR that delegates logic to modules:
        - src.strategy.rewards: Reward calculation
        - src.strategy.rules: Exit rules and validations

        LOOK-AHEAD BIAS FIX (Iteration 7):
        - Observation uses CLOSED candles (up to step-1)
        - Trade execution uses the current candle's 'open' price
        - This guarantees there is no future information leakage

        Returns:
            observation, reward, terminated, truncated, info
        """
        # Base price of the step (decision at step T, execution at the open of candle T)
        # NOTE: slippage should only affect transactions (entry/exit), not valuation/risk.
        raw_open = float(self.df.loc[self.current_step, "open"])
        reward = 0.0
        info = {}

        # ==================================================================
        # NEWS GUARD (V12)
        # ==================================================================
        if bool(strategy_config.ENABLE_NEWS_GUARD):
            news_danger = float(self.df.loc[self.current_step, "news_danger"])

            # 1. Force close if in position and news is coming
            if news_danger == 1.0 and self.position is not None:
                trade_profit_pct = self._execute_forced_close(
                    raw_open, strategy_config.NEWS_EXIT_REASON
                )
                reward_data = rewards.calculate_close_reward(trade_profit_pct)
                reward = reward_data["reward"]
                info.update(reward_data)
                info["action"] = strategy_config.NEWS_EXIT_REASON

                # Advance and return (no other actions allowed on this candle)
                self.current_step += 1
                return self._get_observation(), reward, False, False, info

            # 2. Block new entries if news is coming
            if news_danger == 1.0 and action in [1, 3]:
                reward_data = rewards.calculate_invalid_action_reward()
                reward = reward_data["reward"]
                info.update(reward_data)
                info["action"] = "NEWS_BLOCKED"

                # Treated as HOLD without a position so as not to break the sequence
                self.current_step += 1
                return self._get_observation(), reward, False, False, info

        # ==================================================================

        # ==================================================================
        # ACTION 1: BUY_LONG (Buy BTC)
        # ==================================================================
        if action == 1:
            if self.position is None:
                # LONG entry = BUY
                execution_price = self._apply_slippage(raw_open, "BUY")
                # Check for sufficient capital
                can_open, position_cost, total_cost = rules.can_open_position(
                    self.capital, self.position_size, execution_price, self.trading_fee
                )

                if can_open:
                    # Open LONG position (FUTURES model - USDT-M)
                    # In Futures: Only the fee is debited from capital
                    # position_cost stays as reserved margin (does not leave capital)
                    entry_fee = position_cost * self.trading_fee
                    self.capital -= entry_fee  # FIX: Only the fee, not total_cost

                    self.position = {
                        "type": "LONG",
                        "size": self.position_size,
                        "entry_price": execution_price,
                        "entry_step": self.current_step,
                        "entry_capital": position_cost,  # Reserved margin
                        "entry_fee": entry_fee,
                    }
                    self.peak_unrealized_pct = 0.0  # Reset trailing stop

                    # Compute entry reward
                    reward_data = rewards.calculate_entry_reward(entry_fee, position_cost)
                    reward = reward_data["reward"]
                    info.update(reward_data)

                    # Add extra info
                    info["action"] = "BUY_LONG"
                else:
                    # Insufficient capital
                    reward_data = rewards.calculate_invalid_action_reward()
                    reward = reward_data["reward"]
                    info["action"] = "INSUFFICIENT_CAPITAL"
            else:
                # Already has a position
                reward_data = rewards.calculate_invalid_action_reward()
                reward = reward_data["reward"]
                info.update(reward_data)
                info["action"] = "INVALID_BUY"

        # ==================================================================
        # ACTION 2: CLOSE (Close Position)
        # ==================================================================
        elif action == 2:
            if self.position is not None:
                # Exit depends on the type:
                # - Closing LONG = SELL
                # - Closing SHORT = BUY
                execution_price = self._apply_slippage(
                    raw_open, "SELL" if self.position["type"] == "LONG" else "BUY"
                )
                # Compute the trade profit
                trade_profit, trade_profit_pct = rules.calculate_close_profit(
                    self.position["type"],
                    self.position["size"],
                    self.position["entry_price"],
                    execution_price,
                    self.position["entry_capital"],
                    self.position["entry_fee"],
                    self.trading_fee,
                )

                # Update capital (FUTURES model - USDT-M)
                # In Futures: capital receives only the realized P&L (trade_profit already includes fees)
                # The margin never left capital, so we simply add/subtract the profit/loss
                self.capital += trade_profit

                # Compute close reward
                reward_data = rewards.calculate_close_reward(trade_profit_pct)
                reward = reward_data["reward"]
                info.update(reward_data)

                # Record the trade
                trade_record = rules.create_trade_record(
                    self.position["type"],
                    self.position["entry_step"],
                    self.current_step,
                    self.position["entry_price"],
                    execution_price,
                    trade_profit_pct,
                    trade_profit,
                )
                self.trades.append(trade_record)
                self.total_profit += trade_profit

                # Clear position
                self.position = None
                info["action"] = f"CLOSE_{trade_record['type']}"
                info["trade_profit"] = trade_profit_pct
            else:
                # No position to close
                reward_data = rewards.calculate_invalid_action_reward()
                reward = reward_data["reward"]
                info.update(reward_data)
                info["action"] = "INVALID_CLOSE"

        # ==================================================================
        # ACTION 3: SELL_SHORT (Short Sell BTC)
        # ==================================================================
        elif action == 3:
            if self.position is None:
                # SHORT entry = SELL
                execution_price = self._apply_slippage(raw_open, "SELL")
                # Check for sufficient capital
                can_open, position_cost, total_cost = rules.can_open_position(
                    self.capital, self.position_size, execution_price, self.trading_fee
                )

                if can_open:
                    # Open SHORT position (FUTURES model - USDT-M)
                    # In Futures: Only the fee is debited from capital
                    # position_cost stays as reserved margin (does not leave capital)
                    entry_fee = position_cost * self.trading_fee
                    self.capital -= entry_fee  # FIX: Only the fee, not total_cost

                    self.position = {
                        "type": "SHORT",
                        "size": self.position_size,
                        "entry_price": execution_price,
                        "entry_step": self.current_step,
                        "entry_capital": position_cost,  # Reserved margin
                        "entry_fee": entry_fee,
                    }
                    self.peak_unrealized_pct = 0.0  # Reset trailing stop

                    # Compute entry reward
                    reward_data = rewards.calculate_entry_reward(entry_fee, position_cost)
                    reward = reward_data["reward"]
                    info.update(reward_data)

                    # Add extra info
                    info["action"] = "SELL_SHORT"
                else:
                    # Insufficient capital
                    reward_data = rewards.calculate_invalid_action_reward()
                    reward = reward_data["reward"]
                    info["action"] = "INSUFFICIENT_CAPITAL"
            else:
                # Already has a position
                reward_data = rewards.calculate_invalid_action_reward()
                reward = reward_data["reward"]
                info.update(reward_data)
                info["action"] = "INVALID_SHORT"

        # ==================================================================
        # ACTION 0: HOLD (Keep State)
        # ==================================================================
        else:  # action == 0
            if self.position is None:
                # HOLD without a position
                reward_data = rewards.calculate_hold_no_position_reward()
                reward = reward_data["reward"]
                info.update(reward_data)
                info["action"] = "HOLD_NO_POSITION"
            else:
                # HOLD with a position: compute unrealized P&L
                unrealized_profit_pct = rewards.calculate_unrealized_profit_pct(
                    self.position["type"],
                    self.position["size"],
                    self.position["entry_price"],
                    raw_open,
                    self.position["entry_capital"],
                    self.position["entry_fee"],
                    self.trading_fee,
                )

                # If P&L < threshold (danger zone), increment the distress counter
                # Threshold -1% (config.strategy.HOLDING_LOSS_THRESHOLD)
                holding_thresh_pct = strategy_config.HOLDING_LOSS_THRESHOLD * 100
                if unrealized_profit_pct < holding_thresh_pct:
                    self.steps_in_distress += 1
                else:
                    self.steps_in_distress = 0

                reward_data = rewards.calculate_hold_with_position_reward(
                    unrealized_profit_pct, steps_in_distress=self.steps_in_distress
                )
                reward = reward_data["reward"]
                info.update(reward_data)
                info["action"] = "HOLD_WITH_POSITION"
                info["unrealized_profit"] = unrealized_profit_pct
                if self.steps_in_distress > 0:
                    info["steps_in_distress"] = self.steps_in_distress

        # ==================================================================
        # V11.3 Trailing Stop Update
        # ==================================================================
        if self.position is not None:
            # Current P&L for the step (simplified OHLC using next Open or High/Low in Risk Mgt)
            # Here in HOLD/Step we use current_price (open of the current candle for reward shaping)
            current_unrealized_pct = rewards.calculate_unrealized_profit_pct(
                self.position["type"],
                self.position["size"],
                self.position["entry_price"],
                raw_open,
                self.position["entry_capital"],
                self.position["entry_fee"],
                self.trading_fee,
            )
            self.peak_unrealized_pct = max(self.peak_unrealized_pct, current_unrealized_pct)

        # ==================================================================
        # RISK MANAGEMENT: Dynamic Stops (Catastrophic + Trailing)
        # ==================================================================
        if self.position is not None:
            candle_high = float(self.df.loc[self.current_step, "high"])
            candle_low = float(self.df.loc[self.current_step, "low"])

            # 1. Trailing Stop (V11.3)
            # --------------------------------------------------------------
            if bool(strategy_config.ENABLE_TRAILING_STOP):
                # If the peak profit reached the activation trigger (e.g. 2.5%)
                if self.peak_unrealized_pct >= strategy_config.TRAILING_STOP_ACTIVATION_PCT:
                    # Compute drawdown from the peak
                    # current_unrealized_pct was already computed above in the V11.3 Trailing Stop Update block
                    # But to be fair intrabar, we should check whether the candle's Low (for Long)
                    # or High (for Short) violated the stop.

                    if self.position["type"] == "LONG":
                        # For Long, the stop price is based on the Peak Price reached
                        # Peak unrealized pct = (Peak Price - Entry) / Entry * 100
                        # Therefore, Peak Price = Entry * (1 + Peak_Pct/100)
                        peak_price = self.position["entry_price"] * (
                            1.0 + (self.peak_unrealized_pct / 100.0)
                        )
                        # Trailing Stop Price = Peak Price * (1 - Distance/100)
                        trailing_stop_price = peak_price * (
                            1.0 - (strategy_config.TRAILING_STOP_DISTANCE_PCT / 100.0)
                        )

                        if candle_low <= trailing_stop_price:
                            trade_profit_pct = self._execute_forced_close(
                                trailing_stop_price, "TRAILING_STOP"
                            )
                            # Normal close reward (positive)
                            reward_data = rewards.calculate_close_reward(trade_profit_pct)
                            reward = reward_data["reward"]
                            info.update(reward_data)
                            info["action"] = "TRAILING_STOP"
                            # Trailing Stop does NOT end the episode (it only closes the position)
                            return self._get_observation(), reward, False, False, info

                    elif self.position["type"] == "SHORT":
                        # For Short, Peak unrealized pct = (Entry - Peak Price Min) / Entry * 100
                        # Therefore, Peak Price Min = Entry * (1 - Peak_Pct/100)
                        peak_price_min = self.position["entry_price"] * (
                            1.0 - (self.peak_unrealized_pct / 100.0)
                        )
                        # Trailing Stop Price = Peak Price Min * (1 + Distance/100)
                        trailing_stop_price = peak_price_min * (
                            1.0 + (strategy_config.TRAILING_STOP_DISTANCE_PCT / 100.0)
                        )

                        if candle_high >= trailing_stop_price:
                            trade_profit_pct = self._execute_forced_close(
                                trailing_stop_price, "TRAILING_STOP"
                            )
                            reward_data = rewards.calculate_close_reward(trade_profit_pct)
                            reward = reward_data["reward"]
                            info.update(reward_data)
                            info["action"] = "TRAILING_STOP"
                            return self._get_observation(), reward, False, False, info

            # 2. Catastrophic Stop Loss (V11.2+)
            # --------------------------------------------------------------
            if self.position is not None and bool(strategy_config.ENABLE_CATASTROPHIC_STOP):
                # P1: Honest intrabar stop - if the stop is touched at any moment of the candle, close at the stop price.
                should_exit, exit_reason, exit_price_raw, hit_stop, _hit_tp = (
                    rules.check_intrabar_exit(
                        self.position["type"],
                        self.position["entry_price"],
                        candle_high,
                        candle_low,
                        stop_loss_pct=strategy_config.CATASTROPHIC_LOSS_PCT,
                        take_profit_pct=None,
                    )
                )

                if should_exit and exit_reason == "STOP_LOSS":
                    self._execute_forced_close(exit_price_raw, "CATASTROPHIC_STOP")
                    # When the catastrophic stop is hit by price, we apply the massive reward and terminate
                    reward_data = rewards.calculate_catastrophic_reward()
                    reward = reward_data["reward"]
                    info.update(reward_data)
                    info["action"] = "CATASTROPHIC_STOP"

                    # FIX: Add trades to info before returning (P1 Observability)
                    if self.training:
                        info["trades"] = self.trades.copy()

                    # In training, the episode ends (purism)
                    # In evaluation, env_factory ensures training=False so the backtest is not truncated
                    return self._get_observation(), reward, self.training, False, info

        # ==================================================================
        # RISK MANAGEMENT: Stop Loss & Max Holding Time
        # ==================================================================
        if self.position is not None:
            # 1) Intrabar stop/take-profit (if enabled)
            candle_high = float(self.df.loc[self.current_step, "high"])
            candle_low = float(self.df.loc[self.current_step, "low"])

            intrabar_enabled = bool(
                strategy_config.ENABLE_STOP_LOSS or strategy_config.ENABLE_TAKE_PROFIT
            )
            if intrabar_enabled:
                sl_pct = strategy_config.STOP_LOSS_PCT if strategy_config.ENABLE_STOP_LOSS else None
                tp_pct = (
                    strategy_config.TAKE_PROFIT_PCT if strategy_config.ENABLE_TAKE_PROFIT else None
                )
                intrabar_exit, intrabar_reason, intrabar_price_raw, hit_stop, hit_tp = (
                    rules.check_intrabar_exit(
                        self.position["type"],
                        self.position["entry_price"],
                        candle_high,
                        candle_low,
                        stop_loss_pct=sl_pct,
                        take_profit_pct=tp_pct,
                    )
                )
            else:
                intrabar_exit, intrabar_reason, intrabar_price_raw, hit_stop, hit_tp = (
                    False,
                    None,
                    None,
                    False,
                    False,
                )

            if intrabar_exit and intrabar_price_raw is not None:
                # Execute the exit at the level (stop/tp) with adverse slippage
                execution_price = self._apply_slippage(
                    intrabar_price_raw, "SELL" if self.position["type"] == "LONG" else "BUY"
                )

                trade_profit, trade_profit_pct = rules.calculate_close_profit(
                    self.position["type"],
                    self.position["size"],
                    self.position["entry_price"],
                    execution_price,
                    self.position["entry_capital"],
                    self.position["entry_fee"],
                    self.trading_fee,
                )

                self.capital += trade_profit

                trade_record = rules.create_trade_record(
                    self.position["type"],
                    self.position["entry_step"],
                    self.current_step,
                    self.position["entry_price"],
                    execution_price,
                    trade_profit_pct,
                    trade_profit,
                    forced_close=intrabar_reason,
                )
                self.trades.append(trade_record)
                self.total_profit += trade_profit
                self.position = None

                # Reward: STOP_LOSS uses a penalty; TAKE_PROFIT uses the close reward (PnL)
                if intrabar_reason == "STOP_LOSS":
                    reward = strategy_config.STOP_LOSS_PENALTY
                else:
                    reward = rewards.calculate_close_reward(trade_profit_pct)["reward"]

                info["action"] = intrabar_reason
                info["forced_close_reason"] = intrabar_reason
                info["intrabar"] = True
                info["exit_level_price"] = float(intrabar_price_raw)
                info["hit_stop"] = bool(hit_stop)
                info["hit_take_profit"] = bool(hit_tp)

            else:
                # 2) Max holding time (keeps the existing rule; only runs if ENABLE_STOP_LOSS is True)
                should_exit, exit_reason, unrealized_pct = rules.check_stop_loss_or_max_time(
                    self.position["type"],
                    self.position["entry_price"],
                    raw_open,
                    self.position["entry_capital"],
                    self.position["entry_fee"],
                    self.position["size"],
                    self.trading_fee,
                    self.position["entry_step"],
                    self.current_step,
                )

                if should_exit:
                    # Forced exit is a transaction: apply slippage in the adverse direction
                    execution_price = self._apply_slippage(
                        raw_open, "SELL" if self.position["type"] == "LONG" else "BUY"
                    )
                    # Close the position by force (but do NOT end the episode)
                    trade_profit, trade_profit_pct = rules.calculate_close_profit(
                        self.position["type"],
                        self.position["size"],
                        self.position["entry_price"],
                        execution_price,
                        self.position["entry_capital"],
                        self.position["entry_fee"],
                        self.trading_fee,
                    )

                    # Update capital (FUTURES model - USDT-M)
                    # In Futures: capital receives only the realized P&L
                    self.capital += trade_profit

                    # Record the trade
                    trade_record = rules.create_trade_record(
                        self.position["type"],
                        self.position["entry_step"],
                        self.current_step,
                        self.position["entry_price"],
                        execution_price,
                        trade_profit_pct,
                        trade_profit,
                        forced_close=exit_reason,
                    )
                    self.trades.append(trade_record)
                    self.total_profit += trade_profit

                    # Clear position
                    self.position = None

                    # Stop loss penalty (MAX_TIME must not use STOP_LOSS_PENALTY)
                    if exit_reason == "STOP_LOSS":
                        reward = strategy_config.STOP_LOSS_PENALTY
                    else:
                        reward = 0.0
                    info["action"] = exit_reason
                    info["forced_close_reason"] = exit_reason

        # ==================================================================
        # FINALIZATION: Advance Step and Check for End
        # ==================================================================
        self.current_step += 1

        # Check whether the end of the dataset or the episode limit was reached
        terminated = self.current_step >= len(self.df) - 1
        if terminated:
            truncated = False
        else:
            episode_len = self.current_step - self.episode_start_step
            truncated = episode_len >= int(self.max_steps)

        # Add final information
        # equity_mtm: mark-to-market for metrics (Sharpe/Drawdown), using the raw_open price
        if self.position is not None:
            entry_price = self.position["entry_price"]
            if self.position["type"] == "LONG":
                unrealized_pnl = (raw_open - entry_price) * self.position["size"]
            else:
                unrealized_pnl = (entry_price - raw_open) * self.position["size"]
            est_exit_fee = (self.position["size"] * raw_open) * self.trading_fee
            equity_mtm = self.capital + unrealized_pnl - est_exit_fee
        else:
            equity_mtm = self.capital

        info.update(
            {
                "capital": self.capital,
                "equity_mtm": float(equity_mtm),
                "price_open": raw_open,
                "total_profit": self.total_profit,
                "num_trades": len(self.trades),
                "current_step": self.current_step,
                "episode_start_step": self.episode_start_step,
                "has_position": self.position is not None,
                "position_type": self.position["type"] if self.position is not None else "NONE",
            }
        )

        # P1 (Total Observability): If the episode ended (terminated OR truncated), attach trades.
        # Without this, long episodes that end by time (truncated) lose their history,
        # biasing metrics/callbacks toward short episodes.
        if terminated or truncated:
            info["trades"] = self.trades.copy()

        observation = self._get_observation()
        return observation, reward, terminated, truncated, info

    def _apply_slippage(self, price: float, side: str) -> float:
        """
        Computes the slippage-adjusted price
        side:
          - 'BUY'  : worsens the price for the buyer (price * (1 + slippage))
          - 'SELL' : worsens the price for the seller (price * (1 - slippage))
        """
        s = float(self.slippage or 0.0)
        if s <= 0:
            return price
        if side == "BUY":
            return price * (1.0 + s)
        if side == "SELL":
            return price * (1.0 - s)
        return price

    def _execute_forced_close(self, exit_price_raw: float, reason: str) -> float:
        """Helper to execute a forced close (Stop Loss, Trailing Stop, etc.)"""
        if self.position is None:
            return 0.0

        # Apply slippage
        execution_price = self._apply_slippage(
            exit_price_raw, "SELL" if self.position["type"] == "LONG" else "BUY"
        )

        # Compute profit
        trade_profit, trade_profit_pct = rules.calculate_close_profit(
            self.position["type"],
            self.position["size"],
            self.position["entry_price"],
            execution_price,
            self.position["entry_capital"],
            self.position["entry_fee"],
            self.trading_fee,
        )

        # Update capital
        self.capital += trade_profit
        self.total_profit += trade_profit

        # Record the trade
        trade_record = rules.create_trade_record(
            self.position["type"],
            self.position["entry_step"],
            self.current_step,
            self.position["entry_price"],
            execution_price,
            trade_profit_pct,
            trade_profit,
            forced_close=reason,
        )
        self.trades.append(trade_record)

        # Clear position and metadata
        self.position = None
        self.peak_unrealized_pct = 0.0
        self.steps_in_distress = 0

        return trade_profit_pct

    def _get_observation(self) -> np.ndarray:
        """Returns the current observation (state).

        IMPORTANT - LOOK-AHEAD BIAS FIX:
        The observation MUST use only COMPLETELY CLOSED candles (up to step-1).
        The agent makes its decision at step T seeing data up to T-1.
        Trade execution happens at the 'open' of candle T.
        This guarantees there is no future information leakage.
        """

        if self.use_lstm:
            # LSTM MODE: Returns a sequence of lookback_window CLOSED candles
            # OPTIMIZATION: Uses iloc and NumPy for performance
            end_idx = self.current_step  # Exclusive - does not include current_step
            start_idx = max(0, end_idx - self.lookback_window)
            current_sequence_len = end_idx - start_idx

            # OPTIMIZATION: Uses iloc (faster than loc) and NumPy array slicing
            # Uses the column index cache (computed in __init__)
            if current_sequence_len < self.lookback_window:
                # Padding needed: replicate the first observation
                padding_needed = self.lookback_window - current_sequence_len
                first_available_idx = start_idx if start_idx < end_idx else 0

                # Get the first observation (only once)
                first_obs = self.df.iloc[first_available_idx, self._feature_cols].values

                # Create the NumPy array directly (much faster)
                if start_idx < end_idx:
                    sequence_data = self.df.iloc[start_idx:end_idx, self._feature_cols].values
                    # Replicate the first observation N times and concatenate
                    padding = np.tile(first_obs, (padding_needed, 1))
                    market_features = np.concatenate([padding, sequence_data]).flatten()
                else:
                    # Special case: not enough data yet
                    market_features = np.tile(first_obs, self.lookback_window)
            else:
                # OPTIMIZATION: Uses iloc and NumPy array (much faster)
                sequence_data = self.df.iloc[start_idx:end_idx, self._feature_cols].values
                market_features = sequence_data.flatten()

        else:
            # MLP MODE: Returns the previous CLOSED candle (not the current one)
            # OPTIMIZATION: Uses iloc and NumPy
            obs_step = max(0, self.current_step - 1)
            market_features = self.df.iloc[obs_step, self._feature_cols].values.tolist()

        # Position information (always instantaneous, not sequential)
        has_position = 1.0 if self.position is not None else 0.0

        # Unrealized profit (if there is a position)
        # LOOK-AHEAD FIX: Uses the current candle's 'open' (not 'close')
        # The agent can only see the price at the moment of decision (open)
        if self.position is not None:
            # Uses the current candle's open to compute unrealized P&L
            obs_price = self.df.loc[self.current_step, "open"]
            entry_price = self.position["entry_price"]
            position_type = self.position["type"]

            # FUTURES MODEL - Pure Price Change (consistent with rules.py)
            if position_type == "LONG":
                # LONG: Profit if price goes up
                position_profit = (obs_price - entry_price) / entry_price
            else:  # SHORT
                # SHORT: Profit if price goes down
                position_profit = (entry_price - obs_price) / entry_price
        else:
            position_profit = 0.0

        # Position type: -1=SHORT, 0=NO_POSITION, 1=LONG
        if self.position is not None:
            position_type_encoded = 1.0 if self.position["type"] == "LONG" else -1.0
        else:
            position_type_encoded = 0.0

        # Join market features (sequential or not) with position features (always instantaneous)
        # OPTIMIZATION/BUGFIX: market_features can be np.ndarray (LSTM mode) or list (MLP mode).
        # Avoids accidental NumPy summation/broadcasting.
        market_arr = np.asarray(market_features, dtype=np.float32).reshape(-1)
        pos_arr = np.asarray(
            [has_position, position_profit, position_type_encoded], dtype=np.float32
        )
        return np.concatenate([market_arr, pos_arr])

    def render(self, mode="human"):
        """Renders the current state (for debugging)"""
        current_price = self.df.loc[self.current_step, "close"]

        print(f"\n{'='*60}")
        print(f"Step: {self.current_step}/{len(self.df)}")
        print(f"Price: ${current_price:.2f}")
        print(f"Capital: ${self.capital:.2f}")
        print(
            f"Total Profit: ${self.total_profit:.2f} ({self.total_profit/self.initial_capital*100:.2f}%)"
        )
        print(f"Trades: {len(self.trades)}")

        if self.position:
            entry_price = self.position["entry_price"]
            pos_type = self.position["type"]
            # Uses the same Futures formula for consistency
            if pos_type == "LONG":
                unrealized = (current_price - entry_price) / entry_price * 100
            else:  # SHORT
                unrealized = (entry_price - current_price) / entry_price * 100
            print(f"Position: {pos_type} @ ${entry_price:.2f} (P/L: {unrealized:.2f}%)")
        else:
            print(f"Position: CLOSED")
        print(f"{'='*60}")

    def get_trades_df(self) -> pd.DataFrame:
        """Returns a DataFrame with all trades"""
        if len(self.trades) == 0:
            return pd.DataFrame()
        return pd.DataFrame(self.trades)

    def get_metrics(self) -> dict:
        """Computes performance metrics"""
        if len(self.trades) == 0:
            return {"total_return": 0.0, "num_trades": 0, "win_rate": 0.0, "sharpe_ratio": 0.0}

        trades_df = self.get_trades_df()

        total_return = (self.capital - self.initial_capital) / self.initial_capital * 100
        num_trades = len(self.trades)
        win_rate = (trades_df["profit_pct"] > 0).mean() * 100

        # Sharpe Ratio
        if trades_df["profit_pct"].std() > 0:
            sharpe = (trades_df["profit_pct"].mean() / trades_df["profit_pct"].std()) * np.sqrt(
                num_trades
            )
        else:
            sharpe = 0.0

        return {
            "total_return": total_return,
            "num_trades": num_trades,
            "win_rate": win_rate,
            "sharpe_ratio": sharpe,
            "avg_profit": trades_df["profit_pct"].mean(),
            "max_profit": trades_df["profit_pct"].max(),
            "max_loss": trades_df["profit_pct"].min(),
        }
