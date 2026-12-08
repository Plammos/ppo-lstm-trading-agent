"""
Script to download the high-impact economic calendar (V12 News Guard)
Uses investpy (Investing.com scraping) - 100% free

Critical events for BTC:
- FOMC (Federal Open Market Committee)
- Interest Rate Decision
- CPI (Consumer Price Index)
- NFP (Non-Farm Payrolls)
- GDP
- PCE (Personal Consumption Expenditures)
"""
import sys
from pathlib import Path
ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
from datetime import datetime, timedelta
import time

print("="*80)
print("ECONOMIC CALENDAR DOWNLOAD - NEWS GUARD V12")
print("="*80)

# CRITICAL HIGH-IMPACT events that affect BTC
# Removidos: initial jobless claims (semanal, menor impacto), housing, trade balance
CRITICAL_KEYWORDS = [
    # FOMC / Fed (MAXIMUM IMPACT)
    "fomc", "interest rate", "federal reserve",
    "fed chair powell", "fed monetary",
    
    # Inflation (HIGH IMPACT)
    "cpi", "consumer price index", "inflation",
    "pce", "personal consumption",
    "ppi", "producer price",
    
    # Employment (HIGH IMPACT) - Monthly only, not weekly
    "nonfarm payroll", "non-farm payroll",
    "unemployment rate",
    "adp nonfarm",  # ADP is monthly
    
    # Crescimento (ALTO IMPACTO)
    "gdp", "gross domestic",
    
    # Consumption (MEDIUM-HIGH)
    "retail sales",
    "consumer confidence",
    "durable goods",
    
    # ISM (MEDIUM-HIGH)
    "ism manufacturing pmi", "ism services pmi",
]

# Eventos a EXCLUIR (muito frequentes, menor impacto no BTC)
EXCLUDED_EVENTS = [
    "initial jobless",      # Semanal - muito frequente
    "continuing jobless",   # Semanal - muito frequente
    "building permits",     # Menor impacto
    "housing starts",       # Menor impacto
    "trade balance",        # Menor impacto
]

# Highest-impact countries for crypto
IMPORTANT_CURRENCIES = ["USD"]  # EUA tem maior impacto global


def download_with_investpy(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Downloads the economic calendar via investpy (Investing.com scraping)
    """
    try:
        import investpy
        
        print("\n[INFO] Using investpy to download the calendar...")
        
        # investpy uses DD/MM/YYYY format
        start_fmt = datetime.strptime(start_date, "%Y-%m-%d").strftime("%d/%m/%Y")
        end_fmt = datetime.strptime(end_date, "%Y-%m-%d").strftime("%d/%m/%Y")
        
        df = investpy.economic_calendar(
            time_zone="GMT",
            time_filter='time_only',
            countries=['united states'],
            from_date=start_fmt,
            to_date=end_fmt
        )
        
        return df
        
    except ImportError:
        print("[ERROR] investpy not installed. Run: pip install investpy")
        return None
    except Exception as e:
        print(f"[ERROR] investpy failed: {e}")
        return None


def download_with_fmp(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Backup: uses the Financial Modeling Prep API (250 req/day free)
    Requires registration at https://financialmodelingprep.com for an API key
    """
    try:
        import requests
        
        print("\n[INFO] Tentando Financial Modeling Prep como backup...")
        
        # Free API key (register at financialmodelingprep.com if necessary)
        api_key = "demo"  # demo works for testing
        
        url = f"https://financialmodelingprep.com/api/v3/economic_calendar?from={start_date}&to={end_date}&apikey={api_key}"
        
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        
        if not data:
            print("[WARNING] FMP returned empty")
            return None
            
        df = pd.DataFrame(data)
        return df
        
    except Exception as e:
        print(f"[ERROR] FMP failed: {e}")
        return None


def filter_high_impact_events(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """
    Filters only HIGH-IMPACT events relevant to BTC
    """
    if df is None or len(df) == 0:
        return pd.DataFrame()
    
    # Normaliza colunas baseado na fonte
    if source == "investpy":
        # investpy: id, date, time, zone, currency, event, importance
        df = df.rename(columns={
            'date': 'date_str',
            'time': 'time_str',
            'currency': 'country',
            'importance': 'impact'
        })
        
        # Filter by importance (high = 3 stars on Investing.com)
        if 'impact' in df.columns:
            df = df[df['impact'].str.lower().str.contains('high', na=False)]
        
        # Converte data/hora
        df['dt'] = pd.to_datetime(df['date_str'] + ' ' + df['time_str'], errors='coerce')
        
    elif source == "fmp":
        # FMP: date, country, event, actual, previous, estimate, impact
        df = df.rename(columns={'date': 'dt'})
        df['dt'] = pd.to_datetime(df['dt'], errors='coerce')
        
        # Filter by high impact
        if 'impact' in df.columns:
            df = df[df['impact'].str.lower() == 'high']
    
    # Filter by critical event keywords
    if 'event' in df.columns:
        pattern = '|'.join(CRITICAL_KEYWORDS)
        df = df[df['event'].str.lower().str.contains(pattern, regex=True, na=False)]
        
        # Remove excluded events (very frequent, lower impact)
        exclude_pattern = '|'.join(EXCLUDED_EVENTS)
        df = df[~df['event'].str.lower().str.contains(exclude_pattern, regex=True, na=False)]
    
    # Remove NaN in dt
    df = df.dropna(subset=['dt'])
    
    # Seleciona colunas finais
    output_cols = ['dt', 'event']
    if 'impact' in df.columns:
        output_cols.append('impact')
    
    df = df[output_cols]
    df = df.drop_duplicates(subset=['dt', 'event'])
    df = df.sort_values('dt')
    
    return df


def main():
    # Period: 2 past years + 1 future year
    end_date = (datetime.now() + timedelta(days=365)).strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=730)).strftime("%Y-%m-%d")
    
    print(f"\nPeriod: {start_date} to {end_date}")
    
    # Tenta investpy primeiro
    df_raw = download_with_investpy(start_date, end_date)
    source = "investpy"
    
    # Se falhar, tenta FMP
    if df_raw is None or len(df_raw) == 0:
        df_raw = download_with_fmp(start_date, end_date)
        source = "fmp"
    
    if df_raw is None or len(df_raw) == 0:
        print("\n[ERROR] No data source worked!")
        print("Please register at https://financialmodelingprep.com for a free API key")
        return
    
    print(f"\n[OK] Baixados {len(df_raw)} eventos brutos via {source}")
    
    # Filter high-impact events
    df_filtered = filter_high_impact_events(df_raw, source)
    
    print(f"[OK] Filtered {len(df_filtered)} HIGH-IMPACT events")
    
    # Save
    from config import paths
    output_path = Path(paths.DATA_DIR) / "processed" / "economic_calendar.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    df_filtered.to_csv(output_path, index=False)
    
    print(f"\n[OK] Calendar saved to: {output_path}")
    
    # Show sample
    if len(df_filtered) > 0:
        print("\n" + "="*80)
        print("SAMPLE OF UPCOMING EVENTS")
        print("="*80)
        
        future_events = df_filtered[df_filtered['dt'] > datetime.now()]
        print(future_events.head(15).to_string(index=False))
        
        print(f"\nTotal future events: {len(future_events)}")
    
    print("\n" + "="*80)
    print("[OK] Download completo!")
    print("="*80)


if __name__ == "__main__":
    main()
