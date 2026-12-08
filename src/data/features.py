"""
Feature Engineering - Orchestration (V12 NEWS GUARD)
Builds all 22 technical features from raw OHLCV.
Includes a News Guard pipeline to protect against high-impact events.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from config import strategy

from . import indicators

# ==============================================================================
# MAPPING: Feature Name → Calculation Function
# ==============================================================================

FEATURE_CALCULATORS = {
    # 1. Price Action (3 candles)
    "returns_1": lambda df: indicators.calculate_returns(df["close"], period=1),
    "returns_2": lambda df: indicators.calculate_returns(df["close"], period=2),
    "returns_3": lambda df: indicators.calculate_returns(df["close"], period=3),
    # 2. Trend Dynamics (EMA 7, 20, 200)
    "slope_ema7": lambda df: indicators.calculate_slope(
        indicators.calculate_ema(df["close"], 7), 3
    ),
    "dist_ema7_20": lambda df: indicators.calculate_distance(
        indicators.calculate_ema(df["close"], 7), indicators.calculate_ema(df["close"], 20)
    ),
    "dist_ema20_200": lambda df: indicators.calculate_distance(
        indicators.calculate_ema(df["close"], 20), indicators.calculate_ema(df["close"], 200)
    ),
    # 3. Macro Filter (4H Equivalent EMA 200 on 1H data is EMA 800)
    "dist_ema200h4": lambda df: indicators.calculate_distance(
        df["close"], indicators.calculate_ema(df["close"], 800)
    ),
    # 4. Volume Profile & Value Area (Window 200)
    "dist_p_poc": lambda df: indicators.calculate_distance(
        df["close"], indicators.calculate_volume_profile(df)["poc"]
    ),
    "dist_p_vah": lambda df: indicators.calculate_distance(
        df["close"], indicators.calculate_volume_profile(df)["vah"]
    ),
    "dist_p_val": lambda df: indicators.calculate_distance(
        df["close"], indicators.calculate_volume_profile(df)["val"]
    ),
    # 5. Energy (ATR & Volume Relativo)
    "vol_rel": lambda df: indicators.calculate_volume_ratio(
        df["volume"], window=20, transform="log"
    ),
    "atr_rel": lambda df: indicators.calculate_atr_pct(
        df["high"], df["low"], df["close"], window=14
    ),
    # 6. Seasonality (Sine/Cosine)
    "hour_sin": lambda df: indicators.calculate_time_features(df["timestamp"])["hour_sin"],
    "hour_cos": lambda df: indicators.calculate_time_features(df["timestamp"])["hour_cos"],
    "day_sin": lambda df: indicators.calculate_time_features(df["timestamp"])["day_sin"],
    "day_cos": lambda df: indicators.calculate_time_features(df["timestamp"])["day_cos"],
    # 7. Macro Sentiment (S&P 500)
    "spx_returns_1": lambda df: indicators.calculate_returns(df["spx_close"], period=1),
    "spx_returns_4": lambda df: indicators.calculate_returns(df["spx_close"], period=4),
    "spx_dist_ema200": lambda df: indicators.calculate_distance(
        df["spx_close"], indicators.calculate_ema(df["spx_close"], 200)
    ),
    "btc_spx_corr": lambda df: df["returns_1"].rolling(window=24).corr(df["spx_returns_1"]),
    # 8. News Features (V12)
    "news_danger": lambda df: df["news_danger"],
    "minutes_to_news": lambda df: df["minutes_to_news"],
}


# ==============================================================================
# MAIN FUNCTION: Build Features
# ==============================================================================


def build_features(
    df: pd.DataFrame, feature_list: list = None, drop_na: bool = True
) -> pd.DataFrame:
    """Builds all technical features from raw OHLCV"""
    if df is None or len(df) == 0:
        raise ValueError("Empty DataFrame or None received")

    df = df.copy()

    # Use the feature list from config if not specified
    if feature_list is None:
        feature_list = strategy.FEATURES

    # OPTIMIZATION: Pre-compute indicators that return DataFrames to avoid reprocessing
    # For Volume Profile
    vp_needed = any(f in feature_list for f in ["dist_p_poc", "dist_p_vah", "dist_p_val"])
    if vp_needed:
        vp_df = indicators.calculate_volume_profile(df)
        df["poc"] = vp_df["poc"]
        df["vah"] = vp_df["vah"]
        df["val"] = vp_df["val"]

    # For Seasonality
    time_needed = any(f in feature_list for f in ["hour_sin", "hour_cos", "day_sin", "day_cos"])
    if time_needed:
        time_df = indicators.calculate_time_features(df["timestamp"])
        df = pd.concat([df, time_df], axis=1)

    # For S&P 500 (V11.3)
    spx_needed = any(f.startswith("spx_") or f == "btc_spx_corr" for f in feature_list)
    if spx_needed:
        try:
            from config import paths

            spx_path = Path(paths.RAW_DATA_DIR) / "spx_ohlcv_1h.csv"
            if spx_path.exists():
                spx_df = pd.read_csv(spx_path)
                spx_df["timestamp"] = pd.to_datetime(spx_df["timestamp"])
                spx_df = spx_df[["timestamp", "close"]].rename(columns={"close": "spx_close"})

                # Merge with BTC data
                df["timestamp"] = pd.to_datetime(df["timestamp"])
                df = pd.merge(df, spx_df, on="timestamp", how="left")

                # Fill any gaps (S&P 500 occasionally closes, BTC does not)
                df["spx_close"] = df["spx_close"].ffill()
            else:
                print(f"[WARNING] File {spx_path} not found. SPX features will be ignored.")
        except Exception as e:
            print(f"[ERROR] Failed to load SPX data: {e}")

    # For News Features (V12)
    news_needed = any(f in feature_list for f in ["news_danger", "minutes_to_news"])
    if news_needed:
        df = add_news_features(df)

    # Re-map the lambdas to use pre-computed columns if they exist
    current_calculators = FEATURE_CALCULATORS.copy()
    if vp_needed:
        current_calculators["dist_p_poc"] = lambda d: indicators.calculate_distance(
            d["close"], d["poc"]
        )
        current_calculators["dist_p_vah"] = lambda d: indicators.calculate_distance(
            d["close"], d["vah"]
        )
        current_calculators["dist_p_val"] = lambda d: indicators.calculate_distance(
            d["close"], d["val"]
        )
    if time_needed:
        current_calculators["hour_sin"] = lambda d: d["hour_sin"]
        current_calculators["hour_cos"] = lambda d: d["hour_cos"]
        current_calculators["day_sin"] = lambda d: d["day_sin"]
        current_calculators["day_cos"] = lambda d: d["day_cos"]

    # Compute each feature
    for feature_name in feature_list:
        if feature_name not in current_calculators:
            raise ValueError(f"Feature '{feature_name}' not found.")
        df[feature_name] = current_calculators[feature_name](df)

    # V11.3 HANDLING: Ensures macro features do not cause weekend rows to be dropped
    # On weekends, the correlation and SPX returns are constant/NaN. ffill resolves it.
    macro_cols = [f for f in feature_list if f.startswith("spx_") or f == "btc_spx_corr"]
    if macro_cols:
        # Fill NaNs (mainly in btc_spx_corr during zero volatility)
        df[macro_cols] = df[macro_cols].ffill().fillna(0)

    # Clean up auxiliary columns
    for col in ["poc", "vah", "val", "spx_close"]:
        if col in df.columns and col not in feature_list:
            df = df.drop(columns=[col])

    # Remove NaN (due to rolling windows)
    if drop_na:
        df = df.dropna().reset_index(drop=True)

    return df


def add_news_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds features related to the economic calendar (V12)"""
    from config import paths

    calendar_path = Path(paths.DATA_DIR) / "processed" / "economic_calendar.csv"

    if not calendar_path.exists():
        print(
            f"[WARNING] Economic calendar not found at {calendar_path}. News features will be zero."
        )
        df["news_danger"] = 0.0
        df["minutes_to_news"] = 1440.0  # 1 day as default
        return df

    df_news = pd.read_csv(calendar_path)
    df_news["dt"] = pd.to_datetime(df_news["dt"])
    news_times = df_news["dt"].sort_values().values

    # Prepare columns
    df["dt"] = pd.to_datetime(df["timestamp"])

    # Vectorize the distance calculation to the next news event
    candle_times = df["dt"].values

    # searchsorted finds the index where the news times would be inserted
    indices = np.searchsorted(news_times, candle_times)

    # Clip the index to the size of the news array
    indices = np.clip(indices, 0, len(news_times) - 1)
    next_news = news_times[indices]

    # Difference in minutes
    time_diff = (next_news - candle_times).astype("timedelta64[m]").astype(float)

    # minutes_to_news: minutes until the NEXT news event
    df["minutes_to_news"] = time_diff

    # news_danger: 1.0 if the news event happens WITHIN this candle or less than 10 min after its end
    # For 1H candles, "10 min before the news" means that if the news occurs at T+70m,
    # the current candle T (which lasts 60m) must already be blocked/closed.
    df["news_danger"] = np.where((time_diff >= 0) & (time_diff <= 70), 1.0, 0.0)

    # Handling for news events that have just passed (10 min after)
    prev_indices = np.clip(indices - 1, 0, len(news_times) - 1)
    prev_news = news_times[prev_indices]
    time_since_prev = (candle_times - prev_news).astype("timedelta64[m]").astype(float)

    # If the news event passed less than 10 min before the START of this candle, it is still dangerous
    df.loc[(time_since_prev >= 0) & (time_since_prev <= 10), "news_danger"] = 1.0

    return df


def add_features_inplace(df: pd.DataFrame, feature_list: list = None) -> None:
    """Modifies the original DataFrame by adding the features (without dropna)"""
    new_df = build_features(df, feature_list, drop_na=False)
    for col in new_df.columns:
        if col not in df.columns:
            df[col] = new_df[col]


def validate_features(df: pd.DataFrame, feature_list: list = None) -> bool:
    """Checks that all required features are present and free of NaNs"""
    if feature_list is None:
        feature_list = strategy.FEATURES

    for f in feature_list:
        if f not in df.columns:
            return False
        if df[f].isna().any():
            return False
    return True


def list_available_features() -> list:
    """Lists all features implemented in FEATURE_CALCULATORS"""
    return list(FEATURE_CALCULATORS.keys())


# ==============================================================================
# FEATURE INFORMATION (V11.3 Metadata)
# ==============================================================================


def get_feature_info(feature_name: str) -> dict:
    """Returns information about a specific feature (V11.3)"""
    feature_metadata = {
        "returns_1": {"category": "price_action", "description": "1-period return"},
        "returns_2": {"category": "price_action", "description": "2-period return"},
        "returns_3": {"category": "price_action", "description": "3-period return"},
        "slope_ema7": {"category": "momentum", "description": "EMA 7h slope"},
        "dist_ema7_20": {"category": "trend", "description": "Short alignment (EMA 7 vs 20)"},
        "dist_ema20_200": {"category": "trend", "description": "Medium alignment (EMA 20 vs 200)"},
        "dist_ema200h4": {"category": "trend", "description": "Macro alignment (4H EMA 200)"},
        "dist_p_poc": {"category": "value", "description": "Distance to POC (Volume Profile)"},
        "dist_p_vah": {"category": "value", "description": "Distance to VAH (Value Area High)"},
        "dist_p_val": {"category": "value", "description": "Distance to VAL (Value Area Low)"},
        "vol_rel": {"category": "energy", "description": "Relative volume (log)"},
        "atr_rel": {"category": "energy", "description": "Relative volatility (ATR %)"},
        "hour_sin": {"category": "seasonality", "description": "Hour of day (Sine)"},
        "hour_cos": {"category": "seasonality", "description": "Hour of day (Cosine)"},
        "day_sin": {"category": "seasonality", "description": "Day of week (Sine)"},
        "day_cos": {"category": "seasonality", "description": "Day of week (Cosine)"},
        "spx_returns_1": {"category": "macro", "description": "S&P 500 1h return"},
        "spx_returns_4": {"category": "macro", "description": "S&P 500 4h return"},
        "spx_dist_ema200": {"category": "macro", "description": "SPX distance vs EMA 200"},
        "btc_spx_corr": {"category": "macro", "description": "BTC vs S&P 500 correlation (24h)"},
        "news_danger": {"category": "events", "description": "High-impact news alert"},
        "minutes_to_news": {
            "category": "events",
            "description": "Minutes remaining until next news event",
        },
    }

    if feature_name not in feature_metadata:
        return {"name": feature_name, "category": "unknown", "description": "N/A"}

    info = feature_metadata[feature_name].copy()
    info["name"] = feature_name
    return info
