"""
Script to download historical S&P 500 (SPXUSDT) data from Binance Futures
Uses the public API: https://fapi.binance.com/fapi/v1/klines
"""
import sys
from pathlib import Path
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import requests
from datetime import datetime
import time

print("="*80)
print("S&P 500 DATA DOWNLOAD (SPXUSDT) - BINANCE FUTURES")
print("="*80)

# Configuration
SYMBOL = "SPXUSDT"
INTERVAL = "1h"
START_DATE = "2023-12-01" 
END_DATE = "2025-12-31"

# Convert dates to timestamp
start_ts = int(datetime.strptime(START_DATE, "%Y-%m-%d").timestamp() * 1000)
end_ts = int(datetime.strptime(END_DATE, "%Y-%m-%d").timestamp() * 1000)

def download_fklines(symbol, interval, start_time, end_time):
    url = "https://fapi.binance.com/fapi/v1/klines"
    all_candles = []
    current_start = start_time

    while current_start < end_time:
        params = {
            'symbol': symbol,
            'interval': interval,
            'startTime': current_start,
            'endTime': end_time,
            'limit': 1500  # Futures API allows up to 1500
        }

        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            if not data:
                break

            all_candles.extend(data)
            current_start = data[-1][0] + 1
            current_date = datetime.fromtimestamp(current_start / 1000)
            print(f"  Downloading... {current_date.strftime('%Y-%m-%d')} ({len(all_candles)} candles)")
            time.sleep(0.5)

        except Exception as e:
            print(f"  ERROR: {e}")
            time.sleep(5)
            continue

    return all_candles

print(f"\nStarting download of {SYMBOL}...")
klines = download_fklines(SYMBOL, INTERVAL, start_ts, end_ts)

if klines:
    df = pd.DataFrame(klines, columns=[
        'timestamp', 'open', 'high', 'low', 'close', 'volume',
        'close_time', 'quote_volume', 'trades', 'taker_buy_base',
        'taker_buy_quote', 'ignore'
    ])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
    df[df.columns[1:]] = df[df.columns[1:]].astype(float)
    
    output_path = "data/raw/spx_ohlcv_1h.csv"
    df.to_csv(output_path, index=False)
    print(f"\n[OK] Saved to: {output_path}")
    print(f"Total: {len(df)} candles")
else:
    print("\n[ERROR] No data downloaded.")
