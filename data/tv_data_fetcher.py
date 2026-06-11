"""
TradingView Data Fetcher (Free Alternative)

Fetches historical data from TradingView via tvDatafeed.
Can get up to 5000+ candles of intraday data for FREE.

WARNING: This is against TradingView's TOS. Use at your own risk.
         For production, use official data providers like Kite.
"""

import os
import sys
from datetime import datetime, timedelta
from typing import Optional, Tuple
import pandas as pd

try:
    from tvDatafeed import TvDatafeed, Interval
    TV_AVAILABLE = True
except ImportError:
    try:
        from tvdatafeed import TvDatafeed, Interval
        TV_AVAILABLE = True
    except ImportError:
        TV_AVAILABLE = False


class TvDataFetcher:
    """
    Fetches historical data from TradingView.
    
    Can get 5000+ candles which translates to:
    - 5-minute: ~70 trading days (~3 months)
    - 15-minute: ~210 trading days (~10 months)
    - 1-hour: ~830 trading days (~3+ years)
    - Daily: 5000 days (~20 years)
    """
    
    INTERVALS = {
        "1m": Interval.in_1_minute,
        "3m": Interval.in_3_minute,
        "5m": Interval.in_5_minute,
        "15m": Interval.in_15_minute,
        "30m": Interval.in_30_minute,
        "1h": Interval.in_1_hour,
        "2h": Interval.in_2_hour,
        "4h": Interval.in_4_hour,
        "1d": Interval.in_daily,
        "1w": Interval.in_weekly,
        "1M": Interval.in_monthly,
    } if TV_AVAILABLE else {}
    
    # TradingView symbols for Indian indices
    SYMBOLS = {
        "NIFTY": ("NIFTY", "NSE"),
        "NIFTY50": ("NIFTY", "NSE"),
        "BANKNIFTY": ("BANKNIFTY", "NSE"),
        "FINNIFTY": ("FINNIFTY", "NSE"),
        "SENSEX": ("SENSEX", "BSE"),
        "INDIAVIX": ("INDIAVIX", "NSE"),
    }
    
    def __init__(self, username: str = None, password: str = None):
        """
        Initialize TradingView data fetcher.
        
        Args:
            username: TradingView username (optional, for more data)
            password: TradingView password (optional)
        """
        if not TV_AVAILABLE:
            raise ImportError(
                "tvDatafeed not installed. Run: pip install tvDatafeed"
            )
        
        # Login for more data, or use without login for limited data
        if username and password:
            self.tv = TvDatafeed(username=username, password=password)
            print("Logged in to TradingView")
        else:
            self.tv = TvDatafeed()
            print("Using TradingView without login (limited data)")
    
    def fetch_data(
        self,
        symbol: str = "NIFTY",
        interval: str = "5m",
        n_bars: int = 5000,
        exchange: str = None
    ) -> pd.DataFrame:
        """
        Fetch historical data from TradingView.
        
        Args:
            symbol: Trading symbol
            interval: Candle interval (1m, 5m, 15m, 1h, 1d, etc.)
            n_bars: Number of bars to fetch (max ~5000-10000)
            exchange: Exchange (auto-detected for common symbols)
            
        Returns:
            DataFrame with OHLCV data
        """
        # Get symbol and exchange
        if symbol.upper() in self.SYMBOLS:
            tv_symbol, tv_exchange = self.SYMBOLS[symbol.upper()]
        else:
            tv_symbol = symbol
            tv_exchange = exchange or "NSE"
        
        # Get interval
        if interval not in self.INTERVALS:
            raise ValueError(f"Invalid interval: {interval}. Valid: {list(self.INTERVALS.keys())}")
        
        tv_interval = self.INTERVALS[interval]
        
        print(f"Fetching {tv_symbol} from {tv_exchange} ({interval})...")
        print(f"Requesting {n_bars} bars...")
        
        try:
            df = self.tv.get_hist(
                symbol=tv_symbol,
                exchange=tv_exchange,
                interval=tv_interval,
                n_bars=n_bars
            )
            
            if df is None or df.empty:
                print("No data returned")
                return pd.DataFrame()
            
            # Reset index and rename
            df = df.reset_index()
            df = df.rename(columns={
                'datetime': 'datetime',
                'open': 'Open',
                'high': 'High',
                'low': 'Low',
                'close': 'Close',
                'volume': 'Volume'
            })
            
            # Calculate date range
            start_date = df['datetime'].min()
            end_date = df['datetime'].max()
            trading_days = df['datetime'].dt.date.nunique()
            
            print(f"Fetched {len(df)} candles")
            print(f"Period: {start_date} to {end_date}")
            print(f"Trading days: {trading_days}")
            
            return df
            
        except Exception as e:
            print(f"Error fetching data: {e}")
            return pd.DataFrame()
    
    def fetch_nifty_5min(self, n_bars: int = 5000) -> pd.DataFrame:
        """Convenience method to fetch NIFTY 5-minute data"""
        return self.fetch_data("NIFTY", "5m", n_bars)
    
    def fetch_vix(self, interval: str = "1d", n_bars: int = 365) -> pd.DataFrame:
        """Fetch India VIX data"""
        return self.fetch_data("INDIAVIX", interval, n_bars)


def fetch_free_yearly_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fetch approximately 1 year of data using TradingView (FREE).
    
    Strategy:
    - Use 15-minute data (can get ~10 months)
    - Supplement with daily data
    
    Returns:
        Tuple of (price_data, vix_data)
    """
    fetcher = TvDataFetcher()
    
    # For longer period, use 15-minute (can get ~10 months)
    # 5-minute only gets ~3 months
    print("\n" + "=" * 60)
    print("Fetching NIFTY 15-minute data (for longer history)...")
    print("=" * 60)
    
    price_data = fetcher.fetch_data("NIFTY", "15m", n_bars=5000)
    
    print("\n" + "=" * 60)
    print("Fetching India VIX daily data...")
    print("=" * 60)
    
    vix_data = fetcher.fetch_vix("1d", n_bars=365)
    
    return price_data, vix_data


if __name__ == "__main__":
    print("=" * 60)
    print("TRADINGVIEW DATA FETCHER TEST")
    print("=" * 60)
    
    try:
        fetcher = TvDataFetcher()
        
        # Test 5-minute data
        print("\n--- 5-Minute Data ---")
        df_5m = fetcher.fetch_data("NIFTY", "5m", n_bars=1000)
        if not df_5m.empty:
            print(f"\nSample:")
            print(df_5m.head())
        
        # Test 15-minute data (more history)
        print("\n--- 15-Minute Data (More History) ---")
        df_15m = fetcher.fetch_data("NIFTY", "15m", n_bars=5000)
        if not df_15m.empty:
            print(f"\nSample:")
            print(df_15m.head())
        
        # Test VIX
        print("\n--- India VIX ---")
        df_vix = fetcher.fetch_vix("1d", n_bars=365)
        if not df_vix.empty:
            print(f"\nSample:")
            print(df_vix.head())
            
    except ImportError as e:
        print(f"\nError: {e}")
        print("\nInstall tvDatafeed: pip install tvDatafeed")
