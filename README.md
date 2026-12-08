# PPO + LSTM Trading Agent

[![CI](https://github.com/Plammos/ppo-lstm-trading-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Plammos/ppo-lstm-trading-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Personal reinforcement learning project on financial time series: a PPO agent with an LSTM feature extractor (stable-baselines3) that learns trading policies from BTC/USDT market data.

> **Research project. Not financial advice; not intended for live trading.**

## Architecture

```
market data (OHLCV, 1h)  ->  features  ->  Gym environment  ->  PPO + LSTM  ->  backtest
 BTC/USDT, SPY, calendar     src/data      src/core            src/models,     src/evaluation,
                                                                src/training    scripts/backtest.py
```

- **Data** (`scripts/utils/download_*.py`): BTC/USDT hourly candles, S&P 500 proxy (SPY) and a high-impact economic calendar. Data files are not included; download them with the scripts.
- **Features** (`src/data`): price action, EMA trend alignment, volume-profile distances, relative volume/ATR, daily/weekly seasonality, BTC vs. SPX returns and correlation, and news features. The list is defined in `config/strategy.py`.
- **Environment** (`src/core/trading_env.py`): a `gymnasium` environment with discrete actions (hold, open long/short, close long/short), fees, slippage, trailing stop and a catastrophic stop. Observations only use closed candles (see `docs/architecture/LOOK_AHEAD_FIX.md`).
- **Reward shaping** (`src/strategy`): pure functions for rewards and rules, configured in `config/strategy.py`.
- **Agent** (`src/models/lstm_policy.py`, `src/training`): PPO with a custom LSTM feature extractor, `VecNormalize`, entropy schedule and training callbacks.
- **Backtest** (`src/evaluation`, `scripts/backtest.py`): runs a trained model over a date range and reports trades and metrics.

### News guard

The environment reads two features derived from the economic calendar (`news_danger`, `minutes_to_news`). When `news_danger == 1` (around events such as FOMC, CPI, NFP), the environment force-closes any open position and rejects new entries until the window passes. It can be toggled with `ENABLE_NEWS_GUARD` in `config/strategy.py`. The calendar is built with `scripts/utils/download_economic_calendar.py`; `scripts/check_news_danger.py` and `scripts/analyze_news_guard.py` inspect it.

## Getting started

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# download data into data/raw/ (needs network)
python scripts/utils/download_extended_data.py
python scripts/utils/download_spy_data.py
python scripts/utils/download_economic_calendar.py

# train for a given number of hours
python scripts/train.py --hours 2 --start 2023-01-01 --end 2024-12-31

# backtest a trained model
python scripts/backtest.py --start 2025-01-01 --end 2025-06-30 --model models/trading_agent_ppo.zip
```

Copy `.env.example` to `.env` only if you use the optional testnet/alert settings in `config/live.py`; none are needed for training or backtesting. This project supports backtesting, paper trading and exchange testnet only: real-money (production) trading is not supported and no code path places live orders.

### TensorBoard

```bash
tensorboard --logdir logs/tensorboard
```

Logged metrics are described in `docs/guides/TENSORBOARD_METRICS_GUIDE.md`.

## Tests and CI

```bash
pip install pytest
pytest
```

Tests cover the environment, PnL accounting, features, config schema, callbacks and an integration path, using synthetic data (no network). GitHub Actions (`.github/workflows/ci.yml`) runs lint (black, isort, flake8), tests and a non-blocking mypy check.

## Structure

```
src/         core env, models, training, evaluation, strategy, data, callbacks, utils
config/      hyperparameters, strategy/reward parameters, paths, trading costs
scripts/     train, backtest, walk-forward training, data downloaders, analysis
tests/       unit and integration tests
docs/        architecture note, TensorBoard guide, contributing
```

## Results

No performance figures are published here. Results depend on the data window and on training randomness, and this repository is a study of the method, not a validated strategy.

## License

MIT. See `LICENSE`.
