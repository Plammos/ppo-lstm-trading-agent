import os
from datetime import datetime

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.vec_env import sync_envs_normalization


class EarlyStoppingCallback(BaseCallback):
    """
    Stops training if the validation metric does not improve for N consecutive evaluations
    """

    def __init__(self, patience: int = 10, min_delta: float = 0.0, verbose: int = 1):
        super().__init__(verbose)
        self.patience = patience
        self.min_delta = min_delta
        self.best_mean_reward = -np.inf
        self.wait = 0
        self.stopped_epoch = 0
        self.last_eval_count = 0

    def _on_training_start(self):
        if self.verbose > 0:
            print(
                f"\n[EARLY STOPPING] Configured (Patience: {self.patience}, Min Delta: {self.min_delta})"
            )

    def _on_step(self) -> bool:
        eval_callback = None
        if hasattr(self, "parent") and self.parent is not None:
            if hasattr(self.parent, "callbacks"):
                for cb in self.parent.callbacks:
                    if hasattr(cb, "best_mean_reward") and hasattr(cb, "last_mean_reward"):
                        eval_callback = cb
                        break
        if eval_callback is None:
            return True

        current_eval_count = len(getattr(eval_callback, "evaluations_timesteps", []))
        if current_eval_count == 0 or current_eval_count == self.last_eval_count:
            return True

        self.last_eval_count = current_eval_count
        if eval_callback.last_mean_reward is not None:
            current_reward = float(eval_callback.last_mean_reward)
            if current_reward > self.best_mean_reward + self.min_delta:
                self.best_mean_reward = current_reward
                self.wait = 0
            else:
                self.wait += 1
                if self.wait >= self.patience:
                    self.stopped_epoch = self.num_timesteps
                    if self.verbose > 0:
                        print(
                            f"\n[EARLY STOP] Training stopped due to lack of improvement (Best: {self.best_mean_reward:.4f})"
                        )
                    return False
        return True


class TradingEvalCallback(EvalCallback):
    """
    Custom EvalCallback for trading:
    - Syncs normalization (VecNormalize) before evaluating
    - Logs financial metrics (PnL USD, Win Rate)
    """

    def __init__(self, *args, initial_capital: float = 100000.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.initial_capital = float(initial_capital)
        self.last_mean_pnl_usd: float | None = None
        self.last_mean_win_rate: float | None = None
        self._last_eval_timesteps: int = 0

    def _evaluate_trading_policy(self):
        episode_rewards, episode_lengths, episode_pnls_usd, episode_win_rates_pct = [], [], [], []
        for _ in range(self.n_eval_episodes):
            obs = self.eval_env.reset()
            done, ep_reward, ep_len, final_info = False, 0.0, 0, {}
            while not done:
                action, _ = self.model.predict(obs, deterministic=self.deterministic)
                obs, rewards, dones, infos = self.eval_env.step(action)
                ep_reward += float(rewards[0])
                ep_len += 1
                done = bool(dones[0])
                if done:
                    final_info = infos[0]

            final_equity = final_info.get(
                "equity_mtm", final_info.get("capital", self.initial_capital)
            )
            pnl_usd = float(final_equity) - self.initial_capital
            trades = final_info.get("trades", []) or []
            win_rate_pct = (
                (
                    sum(1 for t in trades if float(t.get("profit_pct", 0.0)) > 0)
                    / len(trades)
                    * 100.0
                )
                if trades
                else 0.0
            )

            episode_rewards.append(ep_reward)
            episode_lengths.append(ep_len)
            episode_pnls_usd.append(pnl_usd)
            episode_win_rates_pct.append(win_rate_pct)
        return episode_rewards, episode_lengths, episode_pnls_usd, episode_win_rates_pct

    def _on_step(self) -> bool:
        if (
            self.eval_freq > 0
            and (self.num_timesteps - self._last_eval_timesteps) >= self.eval_freq
        ):
            self._last_eval_timesteps = int(self.num_timesteps)
            if self.model.get_vec_normalize_env() is not None:
                sync_envs_normalization(self.training_env, self.eval_env)

            episode_rewards, episode_lengths, episode_pnls_usd, episode_win_rates_pct = (
                self._evaluate_trading_policy()
            )

            if self.log_path is not None:
                self.evaluations_timesteps.append(self.num_timesteps)
                self.evaluations_results.append(episode_rewards)
                self.evaluations_length.append(episode_lengths)
                np.savez(
                    self.log_path,
                    timesteps=self.evaluations_timesteps,
                    results=self.evaluations_results,
                    ep_lengths=self.evaluations_length,
                    pnl_usd=episode_pnls_usd,
                    win_rate=episode_win_rates_pct,
                )

            self.last_mean_reward = float(np.mean(episode_rewards))
            self.last_mean_pnl_usd = float(np.mean(episode_pnls_usd))
            self.last_mean_win_rate = float(np.mean(episode_win_rates_pct))

            if self.verbose >= 1:
                print(
                    f"Eval num_timesteps={self.num_timesteps}, Reward: {self.last_mean_reward:.2f}, PnL: ${self.last_mean_pnl_usd:.2f}, WinRate: {self.last_mean_win_rate:.1f}%"
                )

            self.logger.record("eval/mean_reward", self.last_mean_reward)
            self.logger.record("eval/mean_pnl_usd", self.last_mean_pnl_usd)
            self.logger.record("eval/mean_win_rate", self.last_mean_win_rate)
            self.logger.dump(self.num_timesteps)

            if self.last_mean_reward > self.best_mean_reward:
                if self.best_model_save_path is not None:
                    self.model.save(os.path.join(self.best_model_save_path, "best_model"))
                self.best_mean_reward = self.last_mean_reward
        return True


class EntropyScheduleCallback(BaseCallback):
    """
    Linear decay of ent_coef over time (hours).
    """

    def __init__(
        self, max_hours: float, start_ent: float, end_ent: float, update_every: int = 1000
    ):
        super().__init__()
        self.max_seconds = max_hours * 3600
        self.start_ent = start_ent
        self.end_ent = end_ent
        self.update_every = update_every
        self.start_time = None

    def _on_training_start(self):
        self.start_time = datetime.now()
        if hasattr(self.model, "ent_coef"):
            self.model.ent_coef = self.start_ent

    def _on_step(self) -> bool:
        if self.n_calls % self.update_every == 0:
            elapsed = (datetime.now() - self.start_time).total_seconds()
            frac = min(elapsed / self.max_seconds, 1.0)
            ent = self.start_ent + (self.end_ent - self.start_ent) * frac
            if hasattr(self.model, "ent_coef"):
                self.model.ent_coef = ent
            self.logger.record("schedule/ent_coef", ent)
        return True


class TimeLimitCallback(BaseCallback):
    """
    Stops training after X hours.
    """

    def __init__(self, max_hours: float, verbose: int = 1):
        super().__init__(verbose)
        self.max_seconds = max_hours * 3600
        self.start_time = None

    def _on_training_start(self):
        self.start_time = datetime.now()

    def _on_step(self) -> bool:
        elapsed = (datetime.now() - self.start_time).total_seconds()
        if elapsed >= self.max_seconds:
            if self.verbose > 0:
                print(f"\n[TIME LIMIT] Stopping after {elapsed/3600:.1f}h")
            return False
        return True


class CheckpointCallback(BaseCallback):
    """
    Saves periodic checkpoints.
    """

    def __init__(self, hours: float = 2.0, path: str = "models", train_env=None):
        super().__init__()
        self.freq_seconds = hours * 3600
        self.path = path
        self.train_env = train_env
        self.last_save = None

    def _on_training_start(self):
        self.last_save = datetime.now()

    def _on_step(self) -> bool:
        if (datetime.now() - self.last_save).total_seconds() >= self.freq_seconds:
            self.model.save(f"{self.path}/checkpoint_{self.num_timesteps}.zip")
            if self.train_env and hasattr(self.train_env, "save"):
                self.train_env.save(f"{self.path}/checkpoint_{self.num_timesteps}_norm.pkl")
            self.last_save = datetime.now()
        return True
