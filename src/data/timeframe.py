"""
Helpers to infer the dataset's real timeframe from the timestamp column.

Goal:
  - Avoid inconsistency between config.TIMEFRAME and the dataset actually loaded.
  - Produce the correct annualization_factor for Sharpe (24/7 crypto -> 365 days/year).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def infer_step_seconds(df: pd.DataFrame, timestamp_col: str = "timestamp") -> float:
    """
    Infers the delta (in seconds) between candles using the MODE of the timestamp deltas.

    Returns:
      step_seconds (> 0)
    """
    if timestamp_col not in df.columns:
        raise ValueError(f"Column '{timestamp_col}' not found in DataFrame")

    ts = df[timestamp_col]
    t = pd.to_datetime(ts, utc=True, errors="coerce")
    if t.isna().all():
        raise ValueError("Could not parse any timestamp (all NaN)")

    sec = t.sort_values().diff().dt.total_seconds().dropna()
    sec = sec[sec > 0]
    if len(sec) == 0:
        raise ValueError("Could not infer step_seconds (empty deltas)")

    # mode (rounded) is more robust to occasional gaps in the history
    mode_sec = float(sec.round().mode().iloc[0])
    if not np.isfinite(mode_sec) or mode_sec <= 0:
        raise ValueError(f"invalid inferred step_seconds: {mode_sec}")

    return mode_sec


def annualization_factor_from_step_seconds(
    step_seconds: float, *, days_per_year: float = 365.0
) -> float:
    """
    annualization_factor = sqrt(steps_per_year), for annualized Sharpe.

    For crypto, assumes 24/7 -> 365 days/year.
    """
    if not np.isfinite(step_seconds) or step_seconds <= 0:
        raise ValueError(f"invalid step_seconds: {step_seconds}")

    seconds_per_year = days_per_year * 24.0 * 3600.0
    steps_per_year = seconds_per_year / float(step_seconds)
    return float(np.sqrt(steps_per_year))


def infer_annualization_factor(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    *,
    days_per_year: float = 365.0,
) -> float:
    """
    Shortcut: infers step_seconds from df and returns annualization_factor.
    """
    step_seconds = infer_step_seconds(df, timestamp_col=timestamp_col)
    return annualization_factor_from_step_seconds(step_seconds, days_per_year=days_per_year)
