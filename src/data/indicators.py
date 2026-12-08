"""
Technical Indicators - Pure Functions
All functions take Series/DataFrame and return Series/DataFrame
No dependency on state or classes (pure functions)
"""

import numpy as np
import pandas as pd
import ta

# ==============================================================================
# RETURNS
# ==============================================================================


def calculate_returns(close: pd.Series, period: int = 1) -> pd.Series:
    """Computes percentage returns (pct_change)"""
    return close.pct_change(periods=period, fill_method=None)


# ==============================================================================
# VOLATILITY
# ==============================================================================


def calculate_atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    """Computes ATR (Average True Range)"""
    atr_indicator = ta.volatility.AverageTrueRange(high, low, close, window=window)
    return atr_indicator.average_true_range()


def calculate_atr_pct(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14
) -> pd.Series:
    """Computes ATR as a percentage of price (normalized)"""
    atr = calculate_atr(high, low, close, window)
    return (atr / close) * 100


# ==============================================================================
# VOLUME
# ==============================================================================


def calculate_volume_ratio(
    volume: pd.Series, window: int = 20, transform: str = "log"
) -> pd.Series:
    """Computes the ratio of current volume to its moving average"""
    volume_ma = volume.rolling(window).mean()
    volume_ratio_raw = volume / (volume_ma + 1e-10)

    if transform == "log":
        return np.log1p(volume_ratio_raw)
    elif transform == "sqrt":
        return np.sqrt(volume_ratio_raw)
    else:
        return volume_ratio_raw


# ==============================================================================
# TREND & DYNAMICS (V11.3)
# ==============================================================================


def calculate_ema(close: pd.Series, window: int = 20) -> pd.Series:
    """Computes EMA (Exponential Moving Average)"""
    return close.ewm(span=window, adjust=False).mean()


def calculate_slope(series: pd.Series, window: int = 3) -> pd.Series:
    """Computes the slope (% change) of a series over the last N periods"""
    return series.pct_change(periods=window, fill_method=None) * 100


def calculate_distance(s1: pd.Series, s2: pd.Series, normalize_by: pd.Series = None) -> pd.Series:
    """Computes the percentage distance between two series"""
    dist = (s1 / (s2 + 1e-10)) - 1
    if normalize_by is not None:
        return dist / (normalize_by + 1e-10)
    return dist


# ==============================================================================
# VOLUME PROFILE & VALUE AREA (V11.3)
# ==============================================================================


def calculate_volume_profile(
    df: pd.DataFrame, window: int = 200, n_bins: int = 50, va_pct: float = 0.70
):
    """
    Computes POC, VAH (Value Area High) and VAL (Value Area Low) using a Rolling Window.
    Identifies the price with the highest volume and the area containing va_pct (default 70%) of the volume.
    """
    poc_series = []
    vah_series = []
    val_series = []

    closes = df["close"].values
    volumes = df["volume"].values

    for i in range(len(df)):
        if i < window:
            poc_series.append(np.nan)
            vah_series.append(np.nan)
            val_series.append(np.nan)
            continue

        w_close = closes[i - window : i]
        w_vol = volumes[i - window : i]

        try:
            # Group volume by price bins
            counts, bins = np.histogram(w_close, bins=n_bins, weights=w_vol)
            max_bin_idx = np.argmax(counts)
            poc = (bins[max_bin_idx] + bins[max_bin_idx + 1]) / 2

            # Value Area (VA) calculation - 70% of total volume
            total_vol = counts.sum()
            target_vol = total_vol * va_pct

            current_vol = counts[max_bin_idx]
            low_idx = max_bin_idx
            high_idx = max_bin_idx

            # Expand above and below the POC until target_vol is reached
            while current_vol < target_vol:
                if low_idx > 0 and high_idx < n_bins - 1:
                    vol_below = counts[low_idx - 1]
                    vol_above = counts[high_idx + 1]
                    if vol_above >= vol_below:
                        high_idx += 1
                        current_vol += vol_above
                    else:
                        low_idx -= 1
                        current_vol += vol_below
                elif low_idx > 0:
                    low_idx -= 1
                    current_vol += counts[low_idx]
                elif high_idx < n_bins - 1:
                    high_idx += 1
                    current_vol += counts[high_idx]
                else:
                    break

            val = bins[low_idx]
            vah = bins[high_idx + 1]

            poc_series.append(poc)
            vah_series.append(vah)
            val_series.append(val)
        except:  # noqa: E722
            poc_series.append(np.nan)
            vah_series.append(np.nan)
            val_series.append(np.nan)

    return pd.DataFrame({"poc": poc_series, "vah": vah_series, "val": val_series}, index=df.index)


# ==============================================================================
# SEASONALITY (V11.3 - Seasonality)
# ==============================================================================


def calculate_time_features(timestamps: pd.Series):
    """
    Encodes time periodicity as Sine/Cosine components.
    Ensures that 23h and 00h are mathematically close.
    """
    ts = pd.to_datetime(timestamps)

    # Hour of Day (0-23)
    hour = ts.dt.hour
    hour_sin = np.sin(2 * np.pi * hour / 24.0)
    hour_cos = np.cos(2 * np.pi * hour / 24.0)

    # Day of Week (0-6, where 0=Monday)
    day = ts.dt.dayofweek
    day_sin = np.sin(2 * np.pi * day / 7.0)
    day_cos = np.cos(2 * np.pi * day / 7.0)

    return pd.DataFrame(
        {"hour_sin": hour_sin, "hour_cos": hour_cos, "day_sin": day_sin, "day_cos": day_cos},
        index=timestamps.index,
    )
