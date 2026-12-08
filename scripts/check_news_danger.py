"""
Checks the actual news_danger values in the dataset and compares them with the calendar
"""
import pandas as pd
import numpy as np
import sys
sys.path.insert(0, '.')
from config import paths, strategy
from src.data import build_features

# Load data
df = pd.read_csv(paths.DATA_PATH)
df['ts'] = pd.to_datetime(df['timestamp'])

# Filter H1 2025
df_h1 = df[(df['ts'] >= '2025-01-01') & (df['ts'] <= '2025-06-30')].copy().reset_index(drop=True)
print(f"Dataset H1 2025: {len(df_h1)} candles")

# Add features including news_danger
df_h1 = build_features(df_h1, feature_list=strategy.FEATURES, drop_na=True)
print(f"After features: {len(df_h1)} candles")

# How many candles have news_danger = 1?
news_danger_candles = df_h1[df_h1['news_danger'] == 1.0]
print(f"\nCandles with news_danger=1.0: {len(news_danger_candles)}")

# Show the first 10
print("\nFirst 10 candles with news_danger=1:")
print("-" * 60)
for idx, (_, row) in enumerate(news_danger_candles.head(10).iterrows()):
    print(f"{row['timestamp']} | news_danger={row['news_danger']}")

# Load the calendar for comparison
ec = pd.read_csv('data/processed/economic_calendar.csv')
ec['dt'] = pd.to_datetime(ec['dt'])
ec_h1 = ec[(ec['dt'] >= '2025-01-01') & (ec['dt'] <= '2025-06-30')]

print(f"\nEvents in the H1 2025 calendar: {len(ec_h1)}")
print("\nFirst 10 events:")
print("-" * 60)
for _, ev in ec_h1.head(10).iterrows():
    print(f"{ev['dt']} | {ev['event'][:40]}")

# Check the match for the first news_danger candle
if len(news_danger_candles) > 0:
    first_nd = pd.to_datetime(news_danger_candles.iloc[0]['timestamp'])
    print(f"\n\nChecking first news_danger candle: {first_nd}")
    
    # Search for events within +/-2 hours
    window_start = first_nd - pd.Timedelta(hours=2)
    window_end = first_nd + pd.Timedelta(hours=2)
    
    nearby = ec_h1[(ec_h1['dt'] >= window_start) & (ec_h1['dt'] <= window_end)]
    print(f"Events within ±2h of this candle:")
    for _, ev in nearby.iterrows():
        print(f"  {ev['dt']} | {ev['event'][:50]}")
