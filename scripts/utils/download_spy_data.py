import yfinance as yf
import pandas as pd
from pathlib import Path
import os

# Configuration
SYMBOL = 'SPY'
START_DATE = '2024-01-01'  # 730 days limit for hourly data
END_DATE = '2025-12-31'
OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'raw', 'spx_ohlcv_1h.csv')

def main():
    print(f"Downloading data for {SYMBOL} ({START_DATE} to {END_DATE})...")
    
    # Download using yfinance (1h interval supports up to 730 days)
    data = yf.download(SYMBOL, start=START_DATE, end=END_DATE, interval='1h')
    
    if data.empty:
        print("ERROR: No data downloaded. Check the connection or the period.")
        return

    # Reset index to have timestamp as a column
    df = data.reset_index()
    
    # Standardize column names (yfinance returns MultiIndex if there are multiple tickers, or specific names)
    # Let's ensure consistent capitalization and names
    df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
    
    # Rename columns to the standard expected by our build_features
    # O script anterior esperava 'timestamp', 'open', 'high', 'low', 'close', 'volume'
    # yfinance returns 'Datetime' as the index, which we reset to 'Datetime' or 'Date'
    df = df.rename(columns={
        'Datetime': 'timestamp',
        'Date': 'timestamp',
        'Open': 'open',
        'High': 'high',
        'Low': 'low',
        'Close': 'close',
        'Volume': 'volume'
    })

    # Ensure timestamp is datetime and WITHOUT timezone (to match btc data)
    # Floor to 'H' ensures it matches BTC's round 1h candles (e.g., 14:30 -> 14:00)
    df['timestamp'] = pd.to_datetime(df['timestamp']).dt.tz_localize(None).dt.floor('h')

    # Select only the necessary columns
    df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
    
    # Salvar
    os.makedirs(Path(OUTPUT_PATH).parent, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    
    print(f"[OK] Data saved to {OUTPUT_PATH}")
    print(f"Total candles: {len(df)}")

if __name__ == "__main__":
    main()
