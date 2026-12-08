"""
Analyzes the match between NEWS_GUARD trades and economic calendar events
"""
import pandas as pd
import sys
sys.path.insert(0, '.')

# Load economic calendar
ec = pd.read_csv('data/processed/economic_calendar.csv')
ec['dt_parsed'] = pd.to_datetime(ec['dt'])

# Filter H1 2025
ec_h1 = ec[(ec['dt_parsed'] >= '2025-01-01') & (ec['dt_parsed'] <= '2025-06-30')]

# Dates of the NEWS_GUARD trades (extracted from the backtest)
news_guard_dates = [
    '2025-02-06 05:00', '2025-03-19 04:00', '2025-03-20 04:00', '2025-03-24 05:00',
    '2025-04-16 04:00', '2025-04-21 05:00', '2025-04-22 04:00', '2025-04-23 05:00',
    '2025-04-24 04:00', '2025-04-29 09:00', '2025-05-07 04:00', '2025-05-22 04:00',
    '2025-05-25 05:00', '2025-05-29 04:00', '2025-06-04 04:00', '2025-06-19 04:00'
]

print("NEWS_GUARD vs ECONOMIC CALENDAR ANALYSIS")
print("=" * 90)
print()

matches_found = 0

for ng_date in news_guard_dates:
    ng_dt = pd.to_datetime(ng_date)
    # Search for events within -70 to +10 minutes of the candle
    window_start = ng_dt - pd.Timedelta(minutes=10)
    window_end = ng_dt + pd.Timedelta(minutes=70)
    
    matches = ec_h1[(ec_h1['dt_parsed'] >= window_start) & (ec_h1['dt_parsed'] <= window_end)]
    
    if len(matches) > 0:
        matches_found += 1
        for _, m in matches.iterrows():
            event_name = m['event'][:50]
            impact = m['impact']
            event_time = m['dt']
            print(f"[{ng_date}] -> {event_name:<50} | {impact.upper()}")
    else:
        print(f"[{ng_date}] -> NO EVENT FOUND (possible bug)")

print()
print("=" * 90)
print(f"SUMMARY: {matches_found}/{len(news_guard_dates)} NEWS_GUARD trades matched real events")
print()

# Check whether all events found are high impact
print("ALL H1/2025 EVENTS (first 20):")
print("-" * 60)
for i, (_, ev) in enumerate(ec_h1.head(20).iterrows()):
    print(f"{ev['dt']} | {ev['event'][:45]:<45} | {ev['impact']}")
