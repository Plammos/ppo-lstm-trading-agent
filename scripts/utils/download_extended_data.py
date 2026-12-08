"""
Script to download extended historical data (Dec 2023 - Dec 2025)
Uses the public Binance API (no key required)
"""
import sys
from pathlib import Path
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import requests
from datetime import datetime, timedelta
import time

print("="*80)
print("EXTENDED DATA DOWNLOAD - BTC/USDT 15min")
print("="*80)

# Configuration
SYMBOL = "BTCUSDT"
INTERVAL = "15m"
START_DATE = "2023-12-01"  # ~2 years of data (15min generates many candles)
END_DATE = "2025-12-31"

# Convert dates to timestamp
start_ts = int(datetime.strptime(START_DATE, "%Y-%m-%d").timestamp() * 1000)
end_ts = int(datetime.strptime(END_DATE, "%Y-%m-%d").timestamp() * 1000)

print(f"\nPeriod: {START_DATE} to {END_DATE}")
print(f"Symbol: {SYMBOL}")
print(f"Intervalo: {INTERVAL}")

# Function to download in chunks (Binance API limits to 1000 candles per request)
def download_klines(symbol, interval, start_time, end_time):
    """
    Downloads OHLCV data from Binance
    Public API: https://api.binance.com/api/v3/klines
    """
    url = "https://api.binance.com/api/v3/klines"

    all_candles = []
    current_start = start_time

    while current_start < end_time:
        params = {
            'symbol': symbol,
            'interval': interval,
            'startTime': current_start,
            'endTime': end_time,
            'limit': 1000  # Max per request
        }

        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()

            data = response.json()

            if not data:
                break

            all_candles.extend(data)

            # Next chunk starts after the last candle received
            current_start = data[-1][0] + 1

            # Progress
            current_date = datetime.fromtimestamp(current_start / 1000)
            print(f"  Downloading... {current_date.strftime('%Y-%m-%d')} ({len(all_candles)} candles)")

            # Rate limiting (respect the Binance API)
            time.sleep(0.5)

        except Exception as e:
            print(f"  ERROR: {e}")
            print(f"  Tentando novamente em 5s...")
            time.sleep(5)
            continue

    return all_candles

# Download data
print("\nIniciando download...")
klines = download_klines(SYMBOL, INTERVAL, start_ts, end_ts)

print(f"\nTotal baixado: {len(klines)} candles")

# Convert to DataFrame
df = pd.DataFrame(klines, columns=[
    'timestamp', 'open', 'high', 'low', 'close', 'volume',
    'close_time', 'quote_volume', 'trades', 'taker_buy_base',
    'taker_buy_quote', 'ignore'
])

# Process data
df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
df['open'] = df['open'].astype(float)
df['high'] = df['high'].astype(float)
df['low'] = df['low'].astype(float)
df['close'] = df['close'].astype(float)
df['volume'] = df['volume'].astype(float)

# Select only the necessary columns
df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]

# Remove duplicates
df = df.drop_duplicates(subset=['timestamp'])
df = df.sort_values('timestamp')
df = df.reset_index(drop=True)

# Statistics
print("\n" + "="*80)
print("DATASET STATISTICS")
print("="*80)
print(f"Primeiro candle: {df.iloc[0]['timestamp']}")
print(f"Last candle:      {df.iloc[-1]['timestamp']}")
print(f"Total candles: {len(df):,}")
print(f"Period:          {(df.iloc[-1]['timestamp'] - df.iloc[0]['timestamp']).days} days")

# Check for gaps
df['time_diff'] = df['timestamp'].diff()
gaps = df[df['time_diff'] > pd.Timedelta(hours=1)]
if len(gaps) > 0:
    print(f"\n[WARNING] Found {len(gaps)} gaps in the data")
    print(gaps[['timestamp', 'time_diff']].head())
else:
    print("\n[OK] No gaps in the data")

# Save
output_path = "data/btc_ohlcv_1825days.csv"  # ~5 anos
df.to_csv(output_path, index=False)
print(f"\nDados salvos em: {output_path}")

# Comparison with old dataset
try:
    old_df = pd.read_csv("data/btc_ohlcv_730days.csv")
    print("\n" + "="*80)
    print("COMPARISON WITH OLD DATASET")
    print("="*80)
    print(f"Old:    {len(old_df):,} candles ({(pd.to_datetime(old_df.iloc[-1]['timestamp']) - pd.to_datetime(old_df.iloc[0]['timestamp'])).days} days)")
    print(f"New:    {len(df):,} candles ({(df.iloc[-1]['timestamp'] - df.iloc[0]['timestamp']).days} days)")
    print(f"Aumento: {len(df) - len(old_df):,} candles ({((len(df) / len(old_df)) - 1) * 100:.1f}%)")
except:
    pass

print("\n" + "="*80)
print("[OK] Download completo!")
print("="*80)
