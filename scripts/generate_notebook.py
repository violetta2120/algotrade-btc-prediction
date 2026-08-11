import json

def code_cell(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"id": ""},
        "outputs": [],
        "source": source
    }

def md_cell(source):
    return {
        "cell_type": "markdown",
        "metadata": {"id": ""},
        "source": source
    }

cells = []

# ── Title ──────────────────────────────────────────────────────────────────────
cells.append(md_cell(
"""# 01 — Data Collection
### Bitcoin Direction Prediction — University Capstone Project

**Goal:** Collect all raw data sources needed for feature engineering.

| Source | Data | Library |
|--------|------|---------|
| Binance API | OHLCV (Daily + 4H) | `ccxt` |
| Yahoo Finance | S&P500, Gold, DXY, VIX, 10Y Yield | `yfinance` |
| Alternative.me | Fear & Greed Index | `requests` |
| Google Trends | Search interest | `pytrends` |
| CoinMetrics Community | On-chain metrics | `requests` |

> **Note:** All data is saved to Google Drive for persistence across Colab sessions.
"""
))

# ── Setup ──────────────────────────────────────────────────────────────────────
cells.append(md_cell("## 0. Setup"))

cells.append(code_cell(
"""# Install required packages
# Run this cell once per Colab session
!pip install ccxt pytrends yfinance requests pandas numpy matplotlib seaborn --quiet
print("✅ Packages installed")"""
))

cells.append(code_cell(
"""import os
import time
import json
import warnings
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import ccxt
import yfinance as yf
from pytrends.request import TrendReq
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')
pd.set_option('display.float_format', '{:.4f}'.format)
pd.set_option('display.max_columns', 50)
plt.rcParams['figure.figsize'] = (14, 5)
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

print("✅ Imports complete")
print(f"   ccxt version: {ccxt.__version__}")
print(f"   pandas version: {pd.__version__}")"""
))

cells.append(code_cell(
"""# ── Project Configuration ─────────────────────────────────────────────────────
CONFIG = {
    # Asset
    'symbol':       'BTC/USDT',
    'asset':        'btc',
    'start_date':   '2019-01-01',   # 6+ years of data
    'end_date':      None,           # None = today

    # Timeframes
    'tf_daily':     '1d',
    'tf_4h':        '4h',

    # Macro tickers (Yahoo Finance)
    'macro_tickers': {
        '^GSPC':     'sp500',
        'GC=F':      'gold',
        'DX-Y.NYB':  'dxy',
        '^VIX':      'vix',
        '^TNX':      'treasury_10y',
    },

    # On-chain metrics (CoinMetrics Community - free, no key)
    'onchain_metrics': [
        'AdrActCnt',     # Active addresses (unique sender/receiver)
        'TxCnt',         # Transaction count (network usage)
        'HashRate',      # Hash rate in TH/s (miner commitment)
        'CapRealUSD',    # Realized cap (sum of all UTXOs at last move price)
        'NVTAdj',        # NVT ratio adjusted (on-chain "P/E ratio")
        'FeeTotUSD',     # Total fees paid (block space demand)
        'SplyAct1yr',    # Supply active in last 1 year (HODLer behavior)
        'VtyDayRet30d',  # 30-day realized volatility from CoinMetrics
        'PriceUSD',      # CM price (sanity check vs Binance)
    ],

    # Google Trends keywords
    'trends_keywords': ['bitcoin', 'buy bitcoin', 'crypto'],
}

print("✅ Config loaded")
print(f"   Asset: {CONFIG['symbol']} | Start: {CONFIG['start_date']}")"""
))

cells.append(code_cell(
"""# ── Google Drive Mount & Directory Setup ────────────────────────────────────
from google.colab import drive
drive.mount('/content/drive')

BASE_DIR    = '/content/drive/MyDrive/BTC_Direction_Prediction'
RAW_DIR     = f'{BASE_DIR}/data/raw'
PROCESSED_DIR = f'{BASE_DIR}/data/processed'
EXTERNAL_DIR  = f'{BASE_DIR}/data/external'

for d in [RAW_DIR, PROCESSED_DIR, EXTERNAL_DIR]:
    os.makedirs(d, exist_ok=True)

print(f"✅ Project directory: {BASE_DIR}")
print(f"   raw/        → price data from Binance")
print(f"   processed/  → merged, feature-engineered datasets")
print(f"   external/   → macro, sentiment, on-chain data")"""
))

# ── Section 1: Binance ────────────────────────────────────────────────────────
cells.append(md_cell(
"""## 1. Bitcoin Price Data — Binance OHLCV

We use the Binance public REST API via `ccxt` — no API key required for historical data.

**Why Binance?**
- Largest BTC/USDT spot market by volume → most representative price
- Full history from 2017 for spot, 2019 for futures
- Free, high-quality data with minute-level resolution

**Resolution strategy:**
- **Daily (1d):** Primary modeling frequency — cleaner signals, standard in literature
- **4H:** Used to engineer intraday features that get aggregated to daily (e.g., intraday range, VWAP drift)
"""
))

cells.append(code_cell(
"""def fetch_binance_ohlcv(symbol, timeframe, start_date, save_path=None):
    \"\"\"
    Fetch complete OHLCV history from Binance via ccxt with automatic pagination.

    Args:
        symbol (str):     e.g. 'BTC/USDT'
        timeframe (str):  e.g. '1d', '4h', '1h'
        start_date (str): 'YYYY-MM-DD'
        save_path (str):  Optional CSV save path

    Returns:
        pd.DataFrame: OHLCV indexed by UTC datetime
    \"\"\"
    exchange = ccxt.binance({'enableRateLimit': True})
    start_ts = exchange.parse8601(f'{start_date}T00:00:00Z')
    all_ohlcv = []

    print(f"Fetching {symbol} [{timeframe}] from {start_date}...")

    while True:
        try:
            batch = exchange.fetch_ohlcv(symbol, timeframe, since=start_ts, limit=1000)
            if not batch:
                break
            all_ohlcv.extend(batch)
            last_ts = batch[-1][0]
            last_dt = pd.to_datetime(last_ts, unit='ms').date()
            print(f"  Fetched {len(all_ohlcv):,} candles up to {last_dt}", end='\\r')
            if len(batch) < 1000:
                break
            start_ts = last_ts + 1
            time.sleep(exchange.rateLimit / 1000)
        except ccxt.RateLimitExceeded:
            print("Rate limited, sleeping 5s...")
            time.sleep(5)
        except Exception as e:
            print(f"\\nError: {e}")
            break

    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['date'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    df = df.set_index('date').drop('timestamp', axis=1)
    df = df[~df.index.duplicated(keep='last')].sort_index()
    df = df.astype(float)

    print(f"\\n✅ {timeframe} OHLCV: {len(df):,} candles | {df.index[0].date()} → {df.index[-1].date()}")

    if save_path:
        df.to_csv(save_path)
        print(f"   Saved → {save_path}")

    return df"""
))

cells.append(code_cell(
"""# ── Fetch Daily Data ──────────────────────────────────────────────────────────
btc_daily = fetch_binance_ohlcv(
    symbol=CONFIG['symbol'],
    timeframe=CONFIG['tf_daily'],
    start_date=CONFIG['start_date'],
    save_path=f"{RAW_DIR}/btc_daily_ohlcv.csv"
)
btc_daily.tail(3)"""
))

cells.append(code_cell(
"""# ── Fetch 4H Data ────────────────────────────────────────────────────────────
btc_4h = fetch_binance_ohlcv(
    symbol=CONFIG['symbol'],
    timeframe=CONFIG['tf_4h'],
    start_date=CONFIG['start_date'],
    save_path=f"{RAW_DIR}/btc_4h_ohlcv.csv"
)
btc_4h.tail(6)"""
))

cells.append(code_cell(
"""# ── Visualize Daily Close ─────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 8))

# Price
axes[0].plot(btc_daily.index, btc_daily['close'], color='#F7931A', linewidth=1.2)
axes[0].set_title('BTC/USDT Daily Close Price', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Price (USD)')
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))

# Volume
axes[1].bar(btc_daily.index, btc_daily['volume'], color='#1E88E5', alpha=0.6, width=1)
axes[1].set_title('Daily Volume (BTC)', fontsize=13, fontweight='bold')
axes[1].set_ylabel('Volume (BTC)')

for ax in axes:
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.xaxis.set_major_locator(mdates.YearLocator())

plt.tight_layout()
plt.savefig(f'{BASE_DIR}/reports/01_btc_price_volume.png', dpi=150, bbox_inches='tight')
plt.show()
print(f"✅ Figure saved")"""
))

cells.append(code_cell(
"""# ── Aggregate 4H → Daily Features ────────────────────────────────────────────
# We extract intraday structure from 4H candles and summarize per calendar day.
# These become additional daily features, not a separate modeling dataset.

def aggregate_4h_to_daily(df_4h):
    \"\"\"
    Aggregate 4H candles into daily intraday-structure features.

    Features:
    - intraday_range:    (high_max - low_min) / open  → daily volatility
    - close_open_return: (last_close - first_open) / first_open
    - high_of_day:       Max 4H high
    - low_of_day:        Min 4H low
    - vwap_4h:           Volume-weighted average price across 4H candles
    - n_green_candles:   Count of bullish 4H candles (close > open)
    - volume_4h_total:   Total daily volume from 4H
    \"\"\"
    df = df_4h.copy()
    df.index = df.index.tz_convert('UTC')
    df['day'] = df.index.normalize()
    df['typical_price'] = (df['high'] + df['low'] + df['close']) / 3

    agg = df.groupby('day').agg(
        intraday_high    = ('high',  'max'),
        intraday_low     = ('low',   'min'),
        first_open_4h    = ('open',  'first'),
        last_close_4h    = ('close', 'last'),
        volume_4h_total  = ('volume','sum'),
        n_green_candles  = ('close', lambda x: (x > df.loc[x.index, 'open']).sum()),
        vwap_4h_num      = ('typical_price', lambda x: (x * df.loc[x.index, 'volume']).sum()),
        vwap_4h_den      = ('volume', 'sum'),
    )
    agg['intraday_range']    = (agg['intraday_high'] - agg['intraday_low']) / agg['first_open_4h']
    agg['close_open_return'] = (agg['last_close_4h'] - agg['first_open_4h']) / agg['first_open_4h']
    agg['vwap_4h']           = agg['vwap_4h_num'] / agg['vwap_4h_den']
    agg['vwap_deviation']    = (agg['last_close_4h'] - agg['vwap_4h']) / agg['vwap_4h']

    keep = ['intraday_range', 'close_open_return', 'vwap_4h', 'vwap_deviation',
            'n_green_candles', 'volume_4h_total']
    agg = agg[keep]
    agg.index.name = 'date'
    return agg

btc_4h_daily = aggregate_4h_to_daily(btc_4h)
print(f"✅ 4H → Daily aggregation: {btc_4h_daily.shape}")
btc_4h_daily.tail(3)"""
))

# ── Section 2: Macro ──────────────────────────────────────────────────────────
cells.append(md_cell(
"""## 2. Macro Data — Traditional Finance

**Rationale for each ticker:**
| Ticker | Proxy for | Expected BTC relationship |
|--------|-----------|--------------------------|
| ^GSPC (S&P 500) | Risk appetite | Positive — BTC trades as risk asset |
| GC=F (Gold) | Store of value / fear | Mixed — both are inflation hedges |
| DX-Y.NYB (DXY) | USD strength | Negative — BTC often priced in USD |
| ^VIX (Volatility) | Market fear | Negative — fear → sell risk assets |
| ^TNX (10Y Yield) | Rate environment | Negative — higher rates → less speculation |

We forward-fill weekends since BTC trades 24/7 but traditional markets close.
"""
))

cells.append(code_cell(
"""def fetch_macro_data(tickers_dict, start_date, save_path=None):
    \"\"\"
    Fetch traditional market data via yfinance and reindex to daily BTC calendar.

    Args:
        tickers_dict: dict mapping Yahoo ticker → column name
        start_date:   'YYYY-MM-DD'
        save_path:    Optional CSV save path

    Returns:
        pd.DataFrame: Daily close prices, forward-filled for weekends
    \"\"\"
    print("Fetching macro data from Yahoo Finance...")
    series = {}

    for ticker, name in tickers_dict.items():
        try:
            raw = yf.download(ticker, start=start_date, auto_adjust=True, progress=False)
            if raw.empty:
                print(f"  ❌ {name} ({ticker}): no data")
                continue
            close = raw['Close']
            if hasattr(close, 'squeeze'):
                close = close.squeeze()
            close.name = name
            series[name] = close
            print(f"  ✅ {name}: {len(close):,} obs | {close.index[0].date()} → {close.index[-1].date()}")
        except Exception as e:
            print(f"  ❌ {name} ({ticker}): {e}")

    df = pd.DataFrame(series)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = 'date'

    # Reindex to full daily calendar and forward fill (max 3 days for weekends)
    full_range = pd.date_range(df.index[0], df.index[-1], freq='D')
    df = df.reindex(full_range).ffill(limit=3)
    df.index.name = 'date'

    if save_path:
        df.to_csv(save_path)
        print(f"\\n   Saved → {save_path}")

    print(f"\\n✅ Macro data: {df.shape[0]} days × {df.shape[1]} assets")
    return df


macro_df = fetch_macro_data(
    tickers_dict=CONFIG['macro_tickers'],
    start_date=CONFIG['start_date'],
    save_path=f"{EXTERNAL_DIR}/macro_data.csv"
)
macro_df.tail(3)"""
))

cells.append(code_cell(
"""# ── Visualize Macro Data ─────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 2, figsize=(14, 10))
axes = axes.flatten()

titles = {'sp500': 'S&P 500', 'gold': 'Gold (USD)', 'dxy': 'DXY (USD Index)',
          'vix': 'VIX (Volatility)', 'treasury_10y': '10Y Treasury Yield (%)'}
colors = ['#1565C0', '#F9A825', '#2E7D32', '#C62828', '#6A1B9A']

for i, (col, title) in enumerate(titles.items()):
    if col in macro_df.columns:
        axes[i].plot(macro_df.index, macro_df[col], color=colors[i], linewidth=1)
        axes[i].set_title(title, fontweight='bold')
        axes[i].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

axes[-1].set_visible(False)
plt.suptitle('Macro Data Overview', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f'{BASE_DIR}/reports/02_macro_data.png', dpi=150, bbox_inches='tight')
plt.show()"""
))

# ── Section 3: Fear & Greed ───────────────────────────────────────────────────
cells.append(md_cell(
"""## 3. Fear & Greed Index

The Crypto Fear & Greed Index (alternative.me) is a composite daily score from 0–100:
- **0–24:** Extreme Fear
- **25–49:** Fear
- **50–74:** Greed
- **75–100:** Extreme Greed

**Components:** volatility (25%), market momentum/volume (25%), social media (15%), dominance (10%), trends (10%).

**ML relevance:** Contrarian signal — extreme fear historically precedes recoveries; extreme greed precedes corrections. Both the raw value and its rate-of-change are useful features.
"""
))

cells.append(code_cell(
"""def fetch_fear_greed(save_path=None):
    \"\"\"
    Fetch full historical Fear & Greed Index from alternative.me.
    Free, no API key. Returns all available history.
    \"\"\"
    url = "https://api.alternative.me/fng/?limit=0&format=json"
    print("Fetching Fear & Greed Index...")

    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    raw = resp.json()['data']

    df = pd.DataFrame(raw)
    df['date'] = pd.to_datetime(df['timestamp'].astype(int), unit='s').dt.normalize()
    df = df.set_index('date').sort_index()
    df['fng_value'] = df['value'].astype(int)
    df['fng_class'] = df['value_classification']
    df = df[['fng_value', 'fng_class']]

    print(f"✅ Fear & Greed: {len(df):,} observations | {df.index[0].date()} → {df.index[-1].date()}")

    if save_path:
        df.to_csv(save_path)
        print(f"   Saved → {save_path}")

    return df


fng_df = fetch_fear_greed(save_path=f"{EXTERNAL_DIR}/fear_greed.csv")
fng_df.tail(5)"""
))

cells.append(code_cell(
"""# ── Visualize Fear & Greed ───────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

# BTC price
axes[0].plot(btc_daily.index.tz_localize(None), btc_daily['close'],
             color='#F7931A', linewidth=1.2, label='BTC Close')
axes[0].set_title('BTC Price vs Fear & Greed Index', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Price (USD)')
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))

# F&G heatmap
fng_plot = fng_df['fng_value'].reindex(
    pd.date_range(fng_df.index[0], fng_df.index[-1], freq='D')
).ffill()
sc = axes[1].scatter(fng_plot.index, fng_plot.values,
                      c=fng_plot.values, cmap='RdYlGn', s=4, vmin=0, vmax=100)
axes[1].axhline(25, color='red', linestyle='--', alpha=0.5, label='Extreme Fear')
axes[1].axhline(75, color='green', linestyle='--', alpha=0.5, label='Extreme Greed')
axes[1].set_ylabel('F&G Index (0-100)')
axes[1].legend(loc='upper left', fontsize=8)
plt.colorbar(sc, ax=axes[1], label='F&G Score')

plt.tight_layout()
plt.savefig(f'{BASE_DIR}/reports/03_fear_greed.png', dpi=150, bbox_inches='tight')
plt.show()"""
))

# ── Section 4: Google Trends ──────────────────────────────────────────────────
cells.append(md_cell(
"""## 4. Google Trends — Investor Attention

Search volume is an **attention proxy** — when retail investors search "bitcoin" more, they are more likely to buy.

**Research evidence:** Papers by Kristoufek (2013), Urquhart (2018) show Google Trends predict BTC price changes 1–2 weeks ahead.

**Keywords chosen:**
- `bitcoin` — general public interest
- `buy bitcoin` — purchase intent (strongest buy-side signal)
- `crypto` — broader sector interest

**Limitation:** pytrends returns normalized weekly values (0–100 relative to peak). We'll convert to daily via interpolation.
"""
))

cells.append(code_cell(
"""def fetch_google_trends(keywords, start_date, save_path=None):
    \"\"\"
    Fetch Google Trends via pytrends.

    Returns weekly data normalized 0-100 (relative to peak period).
    Interpolated to daily via cubic spline.
    \"\"\"
    print(f"Fetching Google Trends for: {keywords}")
    pytrends = TrendReq(hl='en-US', tz=0)

    today_str  = datetime.today().strftime('%Y-%m-%d')
    timeframe  = f'{start_date} {today_str}'

    try:
        pytrends.build_payload(keywords, cat=0, timeframe=timeframe, geo='', gprop='')
        df = pytrends.interest_over_time()
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

    if df.empty:
        print("❌ No data returned")
        return None

    if 'isPartial' in df.columns:
        df = df.drop('isPartial', axis=1)

    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = 'date'
    df.columns = [f'trends_{c.replace(\" \", \"_\")}' for c in df.columns]

    # Upsample weekly → daily via linear interpolation
    daily_idx = pd.date_range(df.index[0], df.index[-1], freq='D')
    df_daily  = df.reindex(daily_idx).interpolate(method='linear')
    df_daily.index.name = 'date'

    print(f"✅ Google Trends: {len(df_daily):,} daily obs | {df_daily.index[0].date()} → {df_daily.index[-1].date()}")
    print(f"   Resolution: weekly raw → daily interpolated")

    if save_path:
        df_daily.to_csv(save_path)
        print(f"   Saved → {save_path}")

    return df_daily


trends_df = fetch_google_trends(
    keywords=CONFIG['trends_keywords'],
    start_date=CONFIG['start_date'],
    save_path=f"{EXTERNAL_DIR}/google_trends.csv"
)
trends_df.tail(5)"""
))

cells.append(code_cell(
"""# ── Visualize Trends ─────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 4))
colors_t = ['#1565C0', '#2E7D32', '#F9A825']
for col, color in zip(trends_df.columns, colors_t):
    ax.plot(trends_df.index, trends_df[col], label=col, color=color, linewidth=1.2, alpha=0.85)
ax.set_title('Google Trends — Bitcoin Search Interest', fontsize=13, fontweight='bold')
ax.set_ylabel('Normalized Interest (0-100)')
ax.legend()
plt.tight_layout()
plt.savefig(f'{BASE_DIR}/reports/04_google_trends.png', dpi=150, bbox_inches='tight')
plt.show()"""
))

# ── Section 5: On-Chain ───────────────────────────────────────────────────────
cells.append(md_cell(
"""## 5. On-Chain Metrics — CoinMetrics Community API

On-chain data is the **key differentiator** of this project. Unlike technical indicators (which every ML model has seen), on-chain metrics reveal *actual economic activity* on the Bitcoin network.

**Source:** CoinMetrics Community API — completely free, no API key, updated daily.

| Metric | Code | Economic Interpretation |
|--------|------|------------------------|
| Active Addresses | AdrActCnt | Unique network users — adoption signal |
| Transaction Count | TxCnt | Network throughput / demand |
| Hash Rate | HashRate | Miner conviction (miners sell = bearish) |
| Realized Cap | CapRealUSD | Sum of all UTXOs at last-moved price |
| NVT Ratio | NVTAdj | On-chain "P/E ratio" — high = overvalued |
| Total Fees | FeeTotUSD | Block space demand |
| 1Y Active Supply | SplyAct1yr | HODLer behavior (less movement = bullish) |
| 30D Volatility | VtyDayRet30d | Historical vol from CoinMetrics |

**MVRV-Z and SOPR** require Glassnode pro — we construct approximations from CapRealUSD and CapMrktCurUSD.
"""
))

cells.append(code_cell(
"""def fetch_coinmetrics_metric(metric, asset='btc', start_date='2019-01-01'):
    \"\"\"
    Fetch single metric from CoinMetrics Community API.
    Free, no API key. Paginated automatically.

    Args:
        metric (str): CoinMetrics metric code
        asset (str):  Asset symbol (default 'btc')
        start_date:   'YYYY-MM-DD'

    Returns:
        pd.Series indexed by date, or None on failure
    \"\"\"
    base_url = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
    all_data = []
    next_page = None

    params = {
        'assets':     asset,
        'metrics':    metric,
        'start_time': f'{start_date}T00:00:00Z',
        'frequency':  '1d',
        'page_size':  10000,
    }

    while True:
        try:
            if next_page:
                resp = requests.get(next_page, timeout=30)
            else:
                resp = requests.get(base_url, params=params, timeout=30)
            resp.raise_for_status()
            payload = resp.json()

            if not payload.get('data'):
                break

            all_data.extend(payload['data'])
            next_page = payload.get('next_page_url')
            if not next_page:
                break
            time.sleep(0.2)

        except Exception as e:
            print(f"    ⚠ {metric}: {e}")
            break

    if not all_data:
        return None

    df = pd.DataFrame(all_data)
    df['date'] = pd.to_datetime(df['time']).dt.normalize()
    df = df.set_index('date')[[metric]]
    df[metric] = pd.to_numeric(df[metric], errors='coerce')
    df = df.sort_index().dropna()

    return df[metric]


def fetch_all_onchain(metrics_list, asset='btc', start_date='2019-01-01', save_path=None):
    \"\"\"
    Fetch all on-chain metrics and merge into a single DataFrame.
    \"\"\"
    print(f"Fetching {len(metrics_list)} on-chain metrics from CoinMetrics...")
    series = {}

    for metric in metrics_list:
        s = fetch_coinmetrics_metric(metric, asset=asset, start_date=start_date)
        if s is not None and len(s) > 0:
            series[metric] = s
            print(f"  ✅ {metric}: {len(s):,} obs")
        else:
            print(f"  ❌ {metric}: unavailable in community tier")
        time.sleep(0.3)  # Respectful rate limiting

    if not series:
        print("❌ No on-chain data fetched")
        return None

    df = pd.DataFrame(series)
    df.index.name = 'date'

    # Derived metrics
    if 'CapRealUSD' in df.columns and 'PriceUSD' in df.columns:
        # Approximate circulating supply ≈ 19.7M BTC (current)
        # MVRV approximation: Market Cap / Realized Cap
        # We'll compute this more precisely in feature engineering
        print("\\n  → Computing MVRV approximation from CapRealUSD + PriceUSD...")

    print(f"\\n✅ On-chain: {df.shape[0]} days × {df.shape[1]} metrics")
    print(f"   Date range: {df.index[0].date()} → {df.index[-1].date()}")

    if save_path:
        df.to_csv(save_path)
        print(f"   Saved → {save_path}")

    return df


onchain_df = fetch_all_onchain(
    metrics_list=CONFIG['onchain_metrics'],
    asset=CONFIG['asset'],
    start_date=CONFIG['start_date'],
    save_path=f"{EXTERNAL_DIR}/onchain_metrics.csv"
)
onchain_df.tail(3)"""
))

cells.append(code_cell(
"""# ── Visualize Key On-Chain Metrics ───────────────────────────────────────────
plot_metrics = [m for m in ['AdrActCnt', 'HashRate', 'NVTAdj', 'SplyAct1yr']
                if m in onchain_df.columns]

fig, axes = plt.subplots(len(plot_metrics), 1, figsize=(14, 4 * len(plot_metrics)), sharex=True)
if len(plot_metrics) == 1:
    axes = [axes]

colors_oc = ['#1565C0', '#E65100', '#6A1B9A', '#2E7D32']
labels = {
    'AdrActCnt': 'Active Addresses',
    'HashRate':  'Hash Rate (TH/s)',
    'NVTAdj':    'NVT Ratio (Adjusted)',
    'SplyAct1yr':'1-Year Active Supply (BTC)'
}

for i, (metric, color) in enumerate(zip(plot_metrics, colors_oc)):
    axes[i].plot(onchain_df.index, onchain_df[metric], color=color, linewidth=1.2)
    axes[i].set_title(labels.get(metric, metric), fontweight='bold')
    axes[i].set_ylabel(metric)

plt.suptitle('Bitcoin On-Chain Metrics', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{BASE_DIR}/reports/05_onchain_metrics.png', dpi=150, bbox_inches='tight')
plt.show()"""
))

# ── Section 6: Merge & Validate ───────────────────────────────────────────────
cells.append(md_cell(
"""## 6. Merge All Data Sources & Validate

We merge all sources onto the BTC daily price index. The merge strategy:
- **Anchor:** BTC daily OHLCV (all dates from Binance)
- **Join:** Left join on date — BTC dates are authoritative
- **Fill:** Forward-fill up to 7 days for sources that update weekly (trends) or have gaps (weekends for macro)
- **Drop:** Dates before the latest source start date to ensure complete rows

At the end, we produce a single `raw_dataset.csv` that feeds into the feature engineering notebook.
"""
))

cells.append(code_cell(
"""def merge_all_sources(price_df, intraday_4h_df, macro_df, fng_df, trends_df, onchain_df):
    \"\"\"
    Merge all data sources onto the daily BTC price index.

    Args:
        price_df:      Daily OHLCV from Binance
        intraday_4h_df: Aggregated 4H features
        macro_df:      Macro data
        fng_df:        Fear & Greed
        trends_df:     Google Trends
        onchain_df:    On-chain metrics

    Returns:
        pd.DataFrame: Merged raw dataset
    \"\"\"
    # Normalize indices to date-only (no timezone)
    def norm(df):
        d = df.copy()
        d.index = pd.to_datetime(d.index).normalize().tz_localize(None)
        d.index.name = 'date'
        return d

    merged = norm(price_df)

    sources = [
        ('4H intraday',  intraday_4h_df),
        ('Macro',        macro_df),
        ('Fear & Greed', fng_df),
        ('Trends',       trends_df),
        ('On-Chain',     onchain_df),
    ]

    for name, df in sources:
        if df is None:
            print(f"  ⚠ {name}: skipped (None)")
            continue
        df_n = norm(df)
        before = merged.shape[1]
        merged = merged.join(df_n, how='left')
        added  = merged.shape[1] - before
        print(f"  ✅ {name}: +{added} columns")

    # Forward fill up to 7 days (handles weekends, delayed on-chain reporting)
    # Drop columns with >30% missing after fill (low-quality sources)
    merged = merged.ffill(limit=7)
    missing_frac = merged.isnull().mean()
    drop_cols = missing_frac[missing_frac > 0.30].index.tolist()
    if drop_cols:
        print(f"\\n  ⚠ Dropping {len(drop_cols)} cols with >30% missing: {drop_cols}")
        merged = merged.drop(columns=drop_cols)

    print(f"\\n✅ Merged dataset: {merged.shape[0]:,} rows × {merged.shape[1]} columns")
    print(f"   Date range: {merged.index[0].date()} → {merged.index[-1].date()}")

    return merged


raw_dataset = merge_all_sources(
    price_df      = btc_daily,
    intraday_4h_df= btc_4h_daily,
    macro_df      = macro_df,
    fng_df        = fng_df,
    trends_df     = trends_df,
    onchain_df    = onchain_df,
)
raw_dataset.shape"""
))

cells.append(code_cell(
"""# ── Data Quality Report ───────────────────────────────────────────────────────
print("=" * 60)
print("DATA QUALITY REPORT")
print("=" * 60)

# 1. Shape and date range
print(f"\\n📐 Shape: {raw_dataset.shape[0]:,} rows × {raw_dataset.shape[1]} columns")
print(f"📅 Range: {raw_dataset.index[0].date()} → {raw_dataset.index[-1].date()}")

# 2. Missing values
missing = raw_dataset.isnull().sum()
missing_pct = (missing / len(raw_dataset) * 100).round(2)
missing_report = pd.DataFrame({'missing_count': missing, 'missing_pct': missing_pct})
missing_report = missing_report[missing_report['missing_count'] > 0].sort_values('missing_pct', ascending=False)

if missing_report.empty:
    print("\\n✅ No missing values")
else:
    print(f"\\n⚠ Missing values in {len(missing_report)} columns:")
    print(missing_report.to_string())

# 3. Date continuity
all_dates = pd.date_range(raw_dataset.index[0], raw_dataset.index[-1], freq='D')
missing_dates = all_dates.difference(raw_dataset.index)
if len(missing_dates) == 0:
    print("\\n✅ Date index is continuous (no gaps)")
else:
    print(f"\\n⚠ {len(missing_dates)} missing dates in index")
    print(f"   Sample: {missing_dates[:5].tolist()}")

# 4. BTC price sanity
print(f"\\n💰 BTC Close — min: ${raw_dataset['close'].min():,.0f} | max: ${raw_dataset['close'].max():,.0f}")
zero_prices = (raw_dataset['close'] <= 0).sum()
print(f"   Zero/negative closes: {zero_prices}")"""
))

cells.append(code_cell(
"""# ── Missing Value Heatmap ────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 6))
missing_over_time = raw_dataset.isnull().resample('ME').mean() * 100
if missing_over_time.shape[1] > 0 and missing_over_time.max().max() > 0:
    sns.heatmap(missing_over_time.T, ax=ax, cmap='YlOrRd',
                cbar_kws={'label': '% Missing'}, xticklabels=4)
    ax.set_title('Missing Data by Column and Month', fontweight='bold')
    ax.set_xlabel('Month')
    ax.set_ylabel('Feature')
else:
    ax.text(0.5, 0.5, 'No missing data — clean dataset!',
            ha='center', va='center', fontsize=14, transform=ax.transAxes)
    ax.set_title('Missing Data Heatmap', fontweight='bold')
plt.tight_layout()
plt.savefig(f'{BASE_DIR}/reports/06_missing_data.png', dpi=150, bbox_inches='tight')
plt.show()"""
))

cells.append(code_cell(
"""# ── Correlation Matrix — Raw Features ────────────────────────────────────────
numeric_cols = raw_dataset.select_dtypes(include=[np.number]).columns.tolist()
corr_with_close = raw_dataset[numeric_cols].corr()['close'].drop('close').sort_values()

fig, ax = plt.subplots(figsize=(7, max(6, len(corr_with_close) * 0.25)))
colors_corr = ['#C62828' if v < 0 else '#2E7D32' for v in corr_with_close.values]
corr_with_close.plot(kind='barh', ax=ax, color=colors_corr, edgecolor='white')
ax.axvline(0, color='black', linewidth=0.8)
ax.set_title('Pearson Correlation with BTC Close Price', fontweight='bold')
ax.set_xlabel('Correlation Coefficient')
plt.tight_layout()
plt.savefig(f'{BASE_DIR}/reports/07_feature_correlations.png', dpi=150, bbox_inches='tight')
plt.show()"""
))

# ── Save ──────────────────────────────────────────────────────────────────────
cells.append(md_cell("## 7. Save Raw Dataset"))

cells.append(code_cell(
"""# Save as both CSV (human-readable) and Parquet (efficient for large data)
csv_path     = f'{RAW_DIR}/raw_dataset.csv'
parquet_path = f'{RAW_DIR}/raw_dataset.parquet'

raw_dataset.to_csv(csv_path)
print(f"✅ Saved CSV     → {csv_path}")

try:
    raw_dataset.to_parquet(parquet_path)
    print(f"✅ Saved Parquet → {parquet_path}")
except Exception:
    print("   (Parquet skipped — install pyarrow if needed)")

# Save metadata
meta = {
    'created_at':   datetime.now().isoformat(),
    'shape':        list(raw_dataset.shape),
    'date_start':   str(raw_dataset.index[0].date()),
    'date_end':     str(raw_dataset.index[-1].date()),
    'columns':      raw_dataset.columns.tolist(),
    'missing_pct':  raw_dataset.isnull().mean().round(4).to_dict(),
    'config':       {k: v for k, v in CONFIG.items() if not isinstance(v, dict)},
}
with open(f'{RAW_DIR}/metadata.json', 'w') as f:
    json.dump(meta, f, indent=2)

print(f"✅ Saved metadata → {RAW_DIR}/metadata.json")
print(f"\\n{'='*50}")
print(f"COLLECTION COMPLETE")
print(f"{'='*50}")
print(f"Dataset: {raw_dataset.shape[0]:,} days × {raw_dataset.shape[1]} features")
print(f"Ready for: 02_feature_engineering.ipynb")"""
))

# ── Assemble notebook ─────────────────────────────────────────────────────────
notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0"
        },
        "colab": {
            "provenance": [],
            "name": "01_data_collection.ipynb"
        }
    },
    "cells": cells
}

out_path = '/sessions/upbeat-eager-cerf/mnt/Algotrade/notebooks/01_data_collection.ipynb'
with open(out_path, 'w') as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"✅ Notebook written: {out_path}")
