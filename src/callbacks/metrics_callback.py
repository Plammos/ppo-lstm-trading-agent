"""
Custom Metrics Callback for TensorBoard - VERSION 3.0 (Simplified)
ESSENTIAL metrics only - clean, focused TensorBoard

=============================================================================
ACTIVE METRICS (Essentials Only)
=============================================================================

📊 PNL/ (Profit & Loss)
   - episode_pnl_usd: Final capital - initial
   - cumulative_pnl_usd: Cumulative PnL of the training run
   - global_trades_count: Total number of trades

📈 PERFORMANCE/ (Quant Metrics)
   - sharpe_ratio: Risk-adjusted return (annualized)
   - profit_factor: Total Wins / Total Losses

📉 RISK/
   - max_drawdown_pct: Largest drop from the peak

🎯 TRADES/
   - total_trades: Number of trades
   - win_rate: % of winning trades

=============================================================================
DISABLED METRICS (Commented out - can be re-enabled if needed)
=============================================================================

- Sortino Ratio, Calmar Ratio, Expectancy, Risk/Reward Ratio
- Avg Win/Loss, Trade Duration, Trades per 1000 steps
- Long vs Short analysis
- Behavior metrics (exposure, action entropy, etc.)
- Exit analysis (voluntary, catastrophic, etc.)
- Episode summary

NOTE: Disabled metrics can be re-enabled by removing the comments.
Only the essentials are kept for quick, clear analysis in TensorBoard.
"""

from collections import defaultdict, deque
from typing import Dict, List

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from config import paths as core_config


class TradingMetricsCallback(BaseCallback):
    """
    FULL callback for trading metrics in TensorBoard

    VERSION 2.0 - Iteration 6:
    - Adds quant metrics (Sharpe, Sortino, Calmar)
    - Adds real PnL in USD
    - Adds separate LONG vs SHORT analysis
    - Adds streak tracking (sequences)
    - Adds action entropy to detect repetitive behavior

    Args:
        verbose: Verbosity level
            0 = Silent (TensorBoard only)
            1 = Summary (aggregated print every log_frequency episodes)
            2 = Verbose (print every episode - useful for debugging)
        log_frequency: Aggregated logging frequency (default: 50 episodes)
        initial_capital: Initial capital for ROI calculation (default: 10000)
        annualization_factor: Factor used to annualize Sharpe.
            - If None (default), it is inferred from config.TIMEFRAME (e.g. "1h", "15m").
            - For crypto (24/7), we use 365 days/year (e.g. 1h -> √(365*24) ≈ 93.6).
    """

    def __init__(
        self,
        verbose: int = 1,
        log_frequency: int = 50,
        initial_capital: float = 10000.0,
        annualization_factor: float | None = None,
        equity_sample_freq: int = 10,  # OPTIMIZATION: Sample equity every N steps
    ):
        super().__init__(verbose)

        self.initial_capital = initial_capital
        self.annualization_factor = (
            float(annualization_factor)
            if annualization_factor is not None
            else float(
                self._infer_annualization_factor(str(getattr(core_config, "TIMEFRAME", "1h")))
            )
        )

        # V11.3 ADJUSTMENT: If we sample every N steps, Sharpe must be adjusted
        # sqrt(steps_per_year / sample_freq)
        self.annualization_factor /= np.sqrt(equity_sample_freq)

        # OPTIMIZATION: Sample equity_curve every N steps (not every step)
        self.equity_sample_freq = equity_sample_freq
        self.step_counters = defaultdict(int)  # Step counter per environment

        # Track data separately for each parallel environment
        # Key = env_idx, Value = dict with episode data
        self.env_episode_data = defaultdict(self._create_fresh_episode_data)

        # Aggregated metrics (average over multiple episodes)
        self.aggregated_metrics = defaultdict(list)

        # Aggregated logging control
        self.log_frequency = log_frequency
        self.episodes_completed = 0
        self.episodes_buffer = []  # Buffer to accumulate data from N episodes

        # Global progress tracking
        self.global_cumulative_pnl = 0.0  # Cumulative PnL of the entire training run
        self.global_trades_count = 0  # Total trades in training

        # ====================================================================
        # MOVING AVERAGE: Histories for chart smoothing
        # ====================================================================
        self.ma_window = 50  # Moving average window
        # Use a deque with maxlen to avoid unbounded memory growth
        self._pnl_history: deque = deque(maxlen=self.ma_window)
        self._roi_history: deque = deque(maxlen=self.ma_window)
        self._sharpe_history: deque = deque(maxlen=self.ma_window)
        self._winrate_history: deque = deque(maxlen=self.ma_window)
        self._drawdown_history: deque = deque(maxlen=self.ma_window)
        self._profit_factor_history: deque = deque(maxlen=self.ma_window)

    @staticmethod
    def _infer_annualization_factor(timeframe: str) -> float:
        """
        Infers the annualization factor (sqrt(steps_per_year)) from the timeframe.

        Rules:
          - '1h' -> 365*24 steps/year
          - '15m' -> 365*24*60/15 steps/year

        Note:
          - For crypto, we use 365 days (24/7 market).
        """
        tf = (timeframe or "").strip().lower()
        days_per_year = 365.0

        def _num_prefix(s: str) -> float:
            num = ""
            for ch in s:
                if ch.isdigit() or ch == ".":
                    num += ch
                else:
                    break
            try:
                return float(num) if num else 1.0
            except Exception:
                return 1.0

        if tf.endswith("m"):
            minutes = _num_prefix(tf)
            minutes = minutes if minutes > 0 else 60.0
            steps_per_year = days_per_year * 24.0 * (60.0 / minutes)
            return float(np.sqrt(steps_per_year))

        if tf.endswith("h"):
            hours = _num_prefix(tf)
            hours = hours if hours > 0 else 1.0
            steps_per_year = days_per_year * 24.0 / hours
            return float(np.sqrt(steps_per_year))

        if tf.endswith("d"):
            days = _num_prefix(tf)
            days = days if days > 0 else 1.0
            steps_per_year = days_per_year / days
            return float(np.sqrt(steps_per_year))

        # Conservative fallback: assume 1h
        return float(np.sqrt(days_per_year * 24.0))

    def _create_fresh_episode_data(self) -> Dict:
        """Factory method to create clean episode data"""
        return {
            "steps_with_position": 0,
            "total_steps": 0,
            "trades": [],
            "equity_curve": [],
            "returns": [],  # NEW: List of returns for Sharpe/Sortino
            "actions": [],
            "choppy_entries": 0,
            "total_entries": 0,
            "voluntary_exits": 0,
            "forced_exits": 0,
            "starting_capital": self.initial_capital,  # NEW
            "fees_paid": 0.0,  # NEW: Total fees paid
        }

    def _init_callback(self) -> None:
        """Callback initialization"""
        if self.verbose > 0:
            print("=" * 70)
            print("TradingMetricsCallback v2.0 initialized")
            print("=" * 70)
            # Windows compatibility (cp1252): avoid emojis in prints
            print(f"  [INFO] Log frequency: {self.log_frequency} episodes")
            print(f"  [INFO] Initial capital: ${self.initial_capital:,.2f}")
            print(f"  [INFO] Annualization factor: {self.annualization_factor:.2f}")
            print("=" * 70)

    def _on_step(self) -> bool:
        """
        Called at every environment step
        Accumulates the data needed to compute the metrics
        """
        # Get information from the environment (works with VecEnv)
        # infos is a list (one per parallel environment)
        infos = self.locals.get("infos", [])

        # Process each environment SEPARATELY
        for env_idx, info in enumerate(infos):
            # FIX: Access the specific environment's data
            episode_data = self.env_episode_data[env_idx]

            # Increment the step counter
            episode_data["total_steps"] += 1

            # P0 FIX: do not use new_obs for has_position when VecNormalize(norm_obs=True),
            # since the observation arrives normalized (no longer 0/1).
            if info.get("has_position", False):
                episode_data["steps_with_position"] += 1

            # Record the action taken
            actions = self.locals.get("actions", None)
            if actions is not None and len(actions) > 0:
                action = int(actions[env_idx])
                episode_data["actions"].append(action)

                # Count entries (BUY_LONG=1, SELL_SHORT=3)
                if action in [1, 3]:
                    episode_data["total_entries"] += 1

                    # Check whether it was an entry in a choppy market
                    if info.get("choppy_market", False):
                        episode_data["choppy_entries"] += 1

                # Count voluntary closes (CLOSE=2)
                if action == 2 and "CLOSE" in info.get("action", ""):
                    episode_data["voluntary_exits"] += 1

            # OPTIMIZATION: Sample equity_curve every N steps (not every step)
            # This drastically reduces memory and processing usage
            self.step_counters[env_idx] += 1
            if self.step_counters[env_idx] % self.equity_sample_freq == 0:
                # Prefer mark-to-market equity (more stable and useful for Sharpe/DD)
                equity = info.get("equity_mtm", info.get("capital", None))
                if equity is not None:
                    episode_data["equity_curve"].append(float(equity))

            # Ensure at least one initial/final equity point (avoids short episodes without a curve)
            if not episode_data["equity_curve"]:
                equity = info.get("equity_mtm", info.get("capital", None))
                if equity is not None:
                    episode_data["equity_curve"].append(float(equity))

            # Detect forced closes
            action_type = info.get("action", "")
            if action_type in ["CATASTROPHIC_STOP", "STOP_LOSS"]:
                episode_data["forced_exits"] += 1

            # Detect end of episode
            dones = self.locals.get("dones", [])
            if len(dones) > 0 and dones[env_idx]:
                # Force recording of the final capital in the episode
                equity = info.get("equity_mtm", info.get("capital", None))
                if equity is not None:
                    episode_data["equity_curve"].append(float(equity))

                # Collect the episode's completed trades
                trades = info.get("trades", [])
                if len(trades) > 0:
                    episode_data["trades"] = trades

                # Compute and log this environment's episode metrics
                self._log_episode_metrics(episode_data)

                # Accumulate episode data in the buffer
                self._accumulate_episode_data(episode_data)

                # Reset accumulators for THIS environment ONLY
                self._reset_episode_data(env_idx)

        return True

    def _reset_episode_data(self, env_idx: int):
        """Resets the accumulated episode data of a specific environment"""
        self.env_episode_data[env_idx] = self._create_fresh_episode_data()
        self.step_counters[env_idx] = 0  # OPTIMIZATION: Reset the step counter

    def _log_episode_metrics(self, episode_data: Dict):
        """
        Computes and logs custom metrics at the end of each episode
        VERSION 2.0: Complete professional trading metrics

        Args:
            episode_data: Dictionary with the episode's accumulated data
        """
        trades = episode_data["trades"]
        total_steps = episode_data["total_steps"]
        equity_curve = episode_data["equity_curve"]

        # ====================================================================
        # 1. PNL METRICS (Profit & Loss)
        # ====================================================================
        if len(equity_curve) >= 2:
            starting_capital = equity_curve[0] if len(equity_curve) > 0 else self.initial_capital
            final_capital = equity_curve[-1] if len(equity_curve) > 0 else self.initial_capital

            # 1.1 Episode PnL in USD
            episode_pnl_usd = final_capital - starting_capital
            self.logger.record("pnl/episode_pnl_usd", episode_pnl_usd)

            # 1.2 Episode ROI % (RE-ENABLED for analysis)
            if starting_capital > 0:
                episode_roi_pct = (episode_pnl_usd / starting_capital) * 100
                self.logger.record("pnl/episode_roi_pct", episode_roi_pct)
                self.aggregated_metrics["roi_pct"].append(episode_roi_pct)

            # 1.3 Update global cumulative PnL
            self.global_cumulative_pnl += episode_pnl_usd
            self.logger.record("pnl/cumulative_pnl_usd", self.global_cumulative_pnl)

            # ================================================================
            # MOVING AVERAGE: Smoothed PnL and ROI
            # ================================================================
            self._pnl_history.append(episode_pnl_usd)
            if len(self._pnl_history) >= self.ma_window:
                pnl_ma = float(  # noqa: F841
                    np.mean(self._pnl_history)
                )  # deque already has a fixed size
                # self.logger.record("pnl/episode_pnl_usd_ma50", pnl_ma)

            if starting_capital > 0:
                self._roi_history.append(episode_roi_pct)
                if len(self._roi_history) >= self.ma_window:
                    roi_ma = float(np.mean(self._roi_history))  # deque already has a fixed size
                    self.logger.record("pnl/episode_roi_pct_ma50", roi_ma)

        # 1.4 Average PnL per trade (DISABLED - not essential)
        # if len(trades) > 0:
        #     avg_trade_pnl_usd = np.mean([t.get('profit_usd', 0) for t in trades])
        #     self.logger.record("pnl/avg_trade_pnl_usd", avg_trade_pnl_usd)
        #     self.aggregated_metrics['avg_trade_pnl'].append(avg_trade_pnl_usd)

        # 1.5 Global total trades (kept - useful)
        if len(trades) > 0:
            self.global_trades_count += len(trades)
            self.logger.record("pnl/global_trades_count", self.global_trades_count)

        # ====================================================================
        # 2. PERFORMANCE METRICS (Quant)
        # ====================================================================

        # 2.1 Sharpe Ratio (annualized)
        if len(equity_curve) >= 10:
            returns = np.diff(equity_curve) / np.array(equity_curve[:-1])
            returns = returns[np.isfinite(returns)]  # Remove inf/nan

            if len(returns) > 1 and np.std(returns) > 0:
                sharpe_ratio = (np.mean(returns) / np.std(returns)) * self.annualization_factor
                self.logger.record("performance/sharpe_ratio", sharpe_ratio)
                self.aggregated_metrics["sharpe_ratio"].append(sharpe_ratio)

                # MOVING AVERAGE: Smoothed Sharpe (DISABLED)
                # self._sharpe_history.append(sharpe_ratio)
                # if len(self._sharpe_history) >= self.ma_window:
                #     sharpe_ma = float(np.mean(self._sharpe_history))
                #     self.logger.record("performance/sharpe_ratio_ma50", sharpe_ma)

                # 2.2 Sortino Ratio (DISABLED - keep only Sharpe)
                # negative_returns = returns[returns < 0]
                # if len(negative_returns) > 0 and np.std(negative_returns) > 0:
                #     sortino_ratio = (np.mean(returns) / np.std(negative_returns)) * self.annualization_factor
                #     self.logger.record("performance/sortino_ratio", sortino_ratio)

        # 2.3 Calmar Ratio (DISABLED - keep only max_drawdown)
        max_drawdown = self._calculate_max_drawdown(equity_curve) if len(equity_curve) > 0 else 0
        # if max_drawdown < 0 and abs(max_drawdown) > 0.01:  # Avoids division by zero
        #     if len(equity_curve) >= 2:
        #         total_return = (equity_curve[-1] - equity_curve[0]) / equity_curve[0] * 100
        #         calmar_ratio = total_return / abs(max_drawdown)
        #         self.logger.record("performance/calmar_ratio", calmar_ratio)

        # 2.4 Profit Factor, Expectancy, Risk/Reward (if there are trades)
        if len(trades) > 0:
            profits = [t["profit_pct"] for t in trades]
            wins = [p for p in profits if p > 0]
            losses = [p for p in profits if p < 0]

            # Profit Factor
            total_wins = sum(wins) if len(wins) > 0 else 0
            total_losses = abs(sum(losses)) if len(losses) > 0 else 0
            profit_factor = total_wins / total_losses if total_losses > 0 else 0
            self.logger.record("performance/profit_factor", profit_factor)
            self.aggregated_metrics["profit_factor"].append(profit_factor)

            # MOVING AVERAGE: Smoothed Profit Factor (DISABLED)
            # self._profit_factor_history.append(profit_factor)
            # if len(self._profit_factor_history) >= self.ma_window:
            #     pf_ma = float(np.mean(self._profit_factor_history))
            #     self.logger.record("performance/profit_factor_ma50", pf_ma)

            # Expectancy (DISABLED - redundant with profit_factor and win_rate)
            # win_rate = len(wins) / len(trades) if len(trades) > 0 else 0
            # loss_rate = len(losses) / len(trades) if len(trades) > 0 else 0
            # avg_win = np.mean(wins) if len(wins) > 0 else 0
            # avg_loss = abs(np.mean(losses)) if len(losses) > 0 else 0
            # expectancy = (win_rate * avg_win) - (loss_rate * avg_loss)
            # self.logger.record("performance/expectancy", expectancy)
            # self.aggregated_metrics['expectancy'].append(expectancy)

            # Risk/Reward Ratio (DISABLED - redundant with profit_factor)
            # if avg_loss > 0:
            #     risk_reward_ratio = avg_win / avg_loss
            #     self.logger.record("performance/risk_reward_ratio", risk_reward_ratio)

        # ====================================================================
        # 3. RISK METRICS
        # ====================================================================

        # 3.1 Max Drawdown
        if len(equity_curve) > 0:
            self.logger.record("risk/max_drawdown_pct", max_drawdown)
            self.aggregated_metrics["max_drawdown"].append(max_drawdown)

            # MOVING AVERAGE: Smoothed Max Drawdown (DISABLED)
            # self._drawdown_history.append(max_drawdown)
            # if len(self._drawdown_history) >= self.ma_window:
            #     dd_ma = float(np.mean(self._drawdown_history))
            #     self.logger.record("risk/max_drawdown_pct_ma50", dd_ma)

            # 3.2 Average Drawdown (DISABLED - keep only max_drawdown)
            # avg_drawdown = self._calculate_avg_drawdown(equity_curve)
            # self.logger.record("risk/avg_drawdown_pct", avg_drawdown)

        # 3.3 Consecutive Wins/Losses (DISABLED - not essential)
        # if len(trades) > 0:
        #     max_consec_wins, max_consec_losses = self._calculate_streaks(trades)
        #     self.logger.record("risk/max_consecutive_wins", max_consec_wins)
        #     self.logger.record("risk/max_consecutive_losses", max_consec_losses)
        #     self.aggregated_metrics['max_consec_losses'].append(max_consec_losses)

        #     # 3.4 Recovery Factor (DISABLED - redundant)
        #     # if max_drawdown < 0 and abs(max_drawdown) > 0.01:
        #     #     total_profit_pct = sum(profits)
        #     #     recovery_factor = total_profit_pct / abs(max_drawdown)
        #     #     self.logger.record("risk/recovery_factor", recovery_factor)

        # ====================================================================
        # 4. TRADES METRICS
        # ====================================================================

        if len(trades) > 0:
            # 4.1 Total trades
            self.logger.record("trades/total_trades", len(trades))

            # 4.2 Win Rate
            profits = [t["profit_pct"] for t in trades]
            wins = [p for p in profits if p > 0]
            win_rate = (len(wins) / len(trades)) * 100 if len(trades) > 0 else 0
            self.logger.record("trades/win_rate", win_rate)

            # MOVING AVERAGE: Smoothed Win Rate (DISABLED)
            # self._winrate_history.append(win_rate)
            # if len(self._winrate_history) >= self.ma_window:
            #     wr_ma = float(np.mean(self._winrate_history))
            #     self.logger.record("trades/win_rate_ma50", wr_ma)

            # 4.3 Avg Win/Loss (DISABLED - redundant with profit_factor)
            # if len(wins) > 0:
            #     self.logger.record("trades/avg_win_pct", np.mean(wins))
            #     self.logger.record("trades/max_win_pct", np.max(wins))

            # losses = [p for p in profits if p < 0]
            # if len(losses) > 0:
            #     self.logger.record("trades/avg_loss_pct", np.mean(losses))
            #     self.logger.record("trades/max_loss_pct", np.min(losses))

            # 4.4 Trade Duration (DISABLED - not essential)
            # trade_durations = [t['exit_step'] - t['entry_step'] for t in trades]
            # avg_duration = np.mean(trade_durations)
            # self.logger.record("trades/avg_trade_duration", avg_duration)
            # self.logger.record("trades/min_trade_duration", np.min(trade_durations))
            # self.logger.record("trades/max_trade_duration", np.max(trade_durations))
            # self.aggregated_metrics['avg_trade_duration'].append(avg_duration)

            # 4.5 Trades per 1000 steps (DISABLED - not essential)
            # if total_steps > 0:
            #     trades_per_1000 = (len(trades) / total_steps) * 1000
            #     self.logger.record("trades/trades_per_1000_steps", trades_per_1000)

        # ====================================================================
        # 5. LONG VS SHORT ANALYSIS (DISABLED - not essential)
        # ====================================================================

        # if len(trades) > 0:
        #     long_trades = [t for t in trades if t['type'] == 'LONG']
        #     short_trades = [t for t in trades if t['type'] == 'SHORT']

        #     # 5.1 Count
        #     self.logger.record("long_vs_short/long_trade_count", len(long_trades))
        #     self.logger.record("long_vs_short/short_trade_count", len(short_trades))

        #     # 5.2 Separate Win Rates
        #     if len(long_trades) > 0:
        #         long_wins = sum(1 for t in long_trades if t['profit_pct'] > 0)
        #         long_win_rate = (long_wins / len(long_trades)) * 100
        #         long_avg_pnl = np.mean([t['profit_pct'] for t in long_trades])
        #         self.logger.record("long_vs_short/long_win_rate", long_win_rate)
        #         self.logger.record("long_vs_short/long_avg_pnl", long_avg_pnl)

        #     if len(short_trades) > 0:
        #         short_wins = sum(1 for t in short_trades if t['profit_pct'] > 0)
        #         short_win_rate = (short_wins / len(short_trades)) * 100
        #         short_avg_pnl = np.mean([t['profit_pct'] for t in short_trades])
        #         self.logger.record("long_vs_short/short_win_rate", short_win_rate)
        #         self.logger.record("long_vs_short/short_avg_pnl", short_avg_pnl)

        # ====================================================================
        # 6. BEHAVIOR METRICS (DISABLED - not essential)
        # ====================================================================

        # 6.1 Exposure Rate (DISABLED)
        # if total_steps > 0:
        #     exposure_rate = (episode_data['steps_with_position'] / total_steps) * 100
        #     self.logger.record("behavior/exposure_rate", exposure_rate)
        #     self.aggregated_metrics['exposure_rate'].append(exposure_rate)

        # 6.2 Action Distribution (DISABLED)
        # actions = episode_data['actions']
        # if len(actions) > 0:
        #     # HOLD %
        #     hold_count = sum(1 for a in actions if a == 0)
        #     hold_pct = (hold_count / len(actions)) * 100
        #     self.logger.record("behavior/hold_pct", hold_pct)

        #     # Action entropy (0 = repetitive, ~1.4 = diverse for 4 actions)
        #     action_counts = [
        #         sum(1 for a in actions if a == 0),  # HOLD
        #         sum(1 for a in actions if a == 1),  # BUY_LONG
        #         sum(1 for a in actions if a == 2),  # CLOSE
        #         sum(1 for a in actions if a == 3),  # SELL_SHORT
        #     ]
        #     action_probs = np.array(action_counts) / len(actions)
        #     action_probs = action_probs[action_probs > 0]  # Remove zeros
        #     if len(action_probs) > 1:
        #         action_ent = scipy_entropy(action_probs)
        #         self.logger.record("behavior/action_entropy", action_ent)

        #     # Detailed distribution
        #     self.logger.record("behavior/buy_long_pct", (sum(1 for a in actions if a == 1) / len(actions)) * 100)
        #     self.logger.record("behavior/close_pct", (sum(1 for a in actions if a == 2) / len(actions)) * 100)
        #     self.logger.record("behavior/sell_short_pct", (sum(1 for a in actions if a == 3) / len(actions)) * 100)

        # ====================================================================
        # 7. EXIT ANALYSIS (DISABLED - not essential)
        # ====================================================================

        # if len(trades) > 0:
        #     # Count close reasons
        #     voluntary_closes = 0
        #     catastrophic_stops = 0
        #     stop_losses = 0
        #     max_time_exits = 0
        #     forced_closes = 0

        #     for trade in trades:
        #         forced_close_reason = trade.get('forced_close', None)
        #         if forced_close_reason == 'CATASTROPHIC_STOP':
        #             catastrophic_stops += 1
        #         elif forced_close_reason == 'STOP_LOSS':
        #             stop_losses += 1
        #         elif forced_close_reason == 'MAX_TIME':
        #             max_time_exits += 1
        #         elif forced_close_reason:
        #             forced_closes += 1
        #         else:
        #             voluntary_closes += 1

        #     total = len(trades)
        #     self.logger.record("exits/voluntary_close_pct", (voluntary_closes / total) * 100)
        #     self.logger.record("exits/catastrophic_stop_pct", (catastrophic_stops / total) * 100)
        #     self.logger.record("exits/stop_loss_pct", (stop_losses / total) * 100)
        #     self.logger.record("exits/max_time_exit_pct", (max_time_exits / total) * 100)
        #     self.logger.record("exits/other_forced_pct", (forced_closes / total) * 100)

        #     self.aggregated_metrics['voluntary_close_pct'].append((voluntary_closes / total) * 100)
        #     self.aggregated_metrics['catastrophic_stop_pct'].append((catastrophic_stops / total) * 100)

        # # 7.2 Choppy Market Entry Rate (DISABLED)
        # if episode_data['total_entries'] > 0:
        #     choppy_entry_pct = (episode_data['choppy_entries'] / episode_data['total_entries']) * 100
        #     self.logger.record("behavior/choppy_entry_pct", choppy_entry_pct)
        #     self.aggregated_metrics['choppy_entry_pct'].append(choppy_entry_pct)

        # ====================================================================
        # 8. EPISODE SUMMARY (DISABLED - not essential)
        # ====================================================================

        # self.logger.record("episode/total_steps", total_steps)

        # Verbose mode 2: Detailed print
        if self.verbose >= 2 and len(trades) > 0:
            profits = [t["profit_pct"] for t in trades]
            wins = [p for p in profits if p > 0]
            print(f"\n[TradingMetrics] Episode finished:")
            print(f"  - Trades: {len(trades)}")
            print(f"  - Win Rate: {(len(wins)/len(trades))*100:.1f}%")
            # Compute exposure_rate if needed
            if total_steps > 0:
                exposure_rate = (episode_data["steps_with_position"] / total_steps) * 100
                print(f"  - Exposure: {exposure_rate:.1f}%")
            if len(equity_curve) >= 2:
                starting_capital = (
                    equity_curve[0] if len(equity_curve) > 0 else self.initial_capital
                )
                episode_roi_pct = (
                    (episode_pnl_usd / starting_capital) * 100 if starting_capital > 0 else 0.0
                )
                print(f"  - PnL: ${episode_pnl_usd:.2f} ({episode_roi_pct:.2f}%)")

    # ========================================================================
    # HELPER METHODS
    # ========================================================================

    def _calculate_streaks(self, trades: List[Dict]) -> tuple:
        """
        Calculates the longest streak of consecutive wins and losses

        Returns:
            (max_consecutive_wins, max_consecutive_losses)
        """
        if len(trades) == 0:
            return 0, 0

        max_wins = 0
        max_losses = 0
        current_wins = 0
        current_losses = 0

        for trade in trades:
            if trade["profit_pct"] > 0:
                current_wins += 1
                current_losses = 0
                max_wins = max(max_wins, current_wins)
            else:
                current_losses += 1
                current_wins = 0
                max_losses = max(max_losses, current_losses)

        return max_wins, max_losses

    def _calculate_avg_drawdown(self, equity_curve: List[float]) -> float:
        """
        Calculates the average drawdown of the equity curve

        Returns:
            Average drawdown in % (negative value)
        """
        if len(equity_curve) < 2:
            return 0.0

        equity = np.array(equity_curve)
        running_max = np.maximum.accumulate(equity)

        # Avoid division by zero
        running_max = np.where(running_max == 0, 1e-10, running_max)

        drawdown = ((equity - running_max) / running_max) * 100

        # Return the mean of the drawdowns (negative values only)
        negative_dd = drawdown[drawdown < 0]
        return np.mean(negative_dd) if len(negative_dd) > 0 else 0.0

    def _calculate_max_drawdown(self, equity_curve: List[float]) -> float:
        """
        Calculates the maximum percentage drawdown of the equity curve

        Args:
            equity_curve: List of capital values over the episode

        Returns:
            Max drawdown in % (negative value)
        """
        if len(equity_curve) < 2:
            return 0.0

        equity = np.array(equity_curve)

        # Compute the running maximum (historical peak)
        running_max = np.maximum.accumulate(equity)

        # GUARD: Avoid division by zero if running_max contains zeros
        running_max = np.where(running_max == 0, 1e-10, running_max)

        # Compute drawdown at each point
        drawdown = ((equity - running_max) / running_max) * 100

        # Return the LARGEST drawdown (most negative)
        max_dd = np.min(drawdown)

        return max_dd

    def _accumulate_episode_data(self, episode_data: Dict):
        """
        Accumulates episode data in the buffer for aggregated logging

        Args:
            episode_data: Data of the finished episode
        """
        # Increment the episode counter
        self.episodes_completed += 1

        # Add data to the buffer
        trades = episode_data["trades"]
        total_steps = episode_data["total_steps"]
        equity_curve = episode_data["equity_curve"]

        if len(trades) > 0 and total_steps > 0:
            # Compute the episode metrics
            trade_durations = [t["exit_step"] - t["entry_step"] for t in trades]
            profits = [t["profit_pct"] for t in trades]
            wins = [p for p in profits if p > 0]

            # Compute the episode PnL
            pnl_usd = 0.0
            if len(equity_curve) >= 2:
                pnl_usd = equity_curve[-1] - equity_curve[0]

            episode_summary = {
                "total_trades": len(trades),
                "win_rate": (len(wins) / len(trades)) * 100,
                "avg_duration": np.mean(trade_durations),
                "exposure_rate": (episode_data["steps_with_position"] / total_steps) * 100,
                "pnl_usd": pnl_usd,
            }

            self.episodes_buffer.append(episode_summary)

        # Verbose mode 1: Aggregated print every log_frequency episodes
        if self.verbose == 1 and self.episodes_completed % self.log_frequency == 0:
            self._print_aggregated_summary()

    def _print_aggregated_summary(self):
        """
        Prints an aggregated summary of the last N episodes - VERSION 2.0
        """
        if len(self.episodes_buffer) == 0:
            return

        # Compute aggregated averages
        total_trades = sum(ep["total_trades"] for ep in self.episodes_buffer)
        avg_trades_per_episode = np.mean([ep["total_trades"] for ep in self.episodes_buffer])
        avg_win_rate = np.mean([ep["win_rate"] for ep in self.episodes_buffer])
        avg_duration = np.mean([ep["avg_duration"] for ep in self.episodes_buffer])
        avg_exposure = np.mean([ep["exposure_rate"] for ep in self.episodes_buffer])
        total_pnl = sum(ep.get("pnl_usd", 0) for ep in self.episodes_buffer)

        # IMPROVED formatted print
        print(f"\n{'='*80}")
        print(f"[TradingMetrics v2.0] Summary of {len(self.episodes_buffer)} episodes")
        print(f"{'='*80}")
        print(f"  Total PnL:                 ${total_pnl:,.2f}")
        print(f"  Trades per Episode:       {avg_trades_per_episode:.1f} (total: {total_trades})")
        print(f"  Mean Win Rate:            {avg_win_rate:.1f}%")
        # Windows compatibility (cp1252): avoid emojis in prints
        print(f"  Avg Duration:              {avg_duration:.1f} candles")
        print(f"  Mean Exposure Rate:       {avg_exposure:.1f}%")
        print(f"  Episodes Completed:       {self.episodes_completed}")
        print(f"  Training Cumulative PnL:  ${self.global_cumulative_pnl:,.2f}")
        print(f"{'='*80}\n")

        # Clear the buffer after printing
        self.episodes_buffer.clear()

    def _on_rollout_end(self) -> None:
        """
        Called at the end of each rollout (after n_steps)
        Logs aggregated averages over multiple episodes
        """
        # If we have accumulated episodes, log averages
        for metric_name, values in self.aggregated_metrics.items():
            if len(values) > 0:
                avg_value = np.mean(values)
                self.logger.record(f"rollout/{metric_name}_mean", avg_value)

                # Also log min/max for critical metrics
                if metric_name in ["max_drawdown", "max_consec_losses", "sharpe_ratio"]:
                    self.logger.record(f"rollout/{metric_name}_min", np.min(values))
                    self.logger.record(f"rollout/{metric_name}_max", np.max(values))

        # Clear aggregated metrics after logging
        self.aggregated_metrics.clear()

    def _on_training_end(self) -> None:
        """Called at the end of training"""
        if self.verbose > 0:
            print("\n" + "=" * 70)
            print("[TradingMetrics v2.0] Training Finished!")
            print("=" * 70)
            print(f"  Total Episodes:            {self.episodes_completed}")
            print(f"  Total Trades:              {self.global_trades_count}")
            print(f"  Final Cumulative PnL:      ${self.global_cumulative_pnl:,.2f}")
            print("=" * 70)
            print("[OK] Custom metrics logged to TensorBoard successfully!")
            print("=" * 70 + "\n")
