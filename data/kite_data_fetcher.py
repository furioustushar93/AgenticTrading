"""
Zerodha Kite Historical Data Fetcher

Fetches historical OHLCV data for NIFTY, BANKNIFTY, and F&O instruments.
Supports up to 2000 days of historical data (vs ~60 days from yfinance).
"""

import os
import sys
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import pandas as pd

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from kiteconnect import KiteConnect
    KITE_AVAILABLE = True
except ImportError:
    KITE_AVAILABLE = False
    print("Warning: kiteconnect not installed. Run: pip install kiteconnect")

from config.kite_config import kite_config


class KiteDataFetcher:
    """
    Fetches historical data from Zerodha Kite API.
    
    Features:
    - Up to 2000 days of historical data
    - Multiple timeframes: minute, 3minute, 5minute, 15minute, 30minute, 60minute, day
    - Options chain data with Greeks
    - Real-time tick data (for live trading)
    """
    
    VALID_INTERVALS = [
        "minute", "3minute", "5minute", "10minute", 
        "15minute", "30minute", "60minute", "day"
    ]
    
    # Maximum days per API call (Kite limits)
    MAX_DAYS_PER_CALL = {
        "minute": 60,
        "3minute": 100,
        "5minute": 100,
        "10minute": 100,
        "15minute": 200,
        "30minute": 200,
        "60minute": 400,
        "day": 2000,
    }
    
    def __init__(self, api_key: str = None, access_token: str = None):
        """
        Initialize Kite data fetcher.
        
        Args:
            api_key: Kite API key (uses config if not provided)
            access_token: Kite access token (uses config if not provided)
        """
        if not KITE_AVAILABLE:
            raise ImportError("kiteconnect not installed. Run: pip install kiteconnect")
        
        self.api_key = api_key or kite_config.api_key
        self.access_token = access_token or kite_config.access_token
        
        if self.api_key == "your_api_key_here":
            raise ValueError(
                "Kite API key not configured. "
                "Set KITE_API_KEY environment variable or edit config/kite_config.py"
            )
        
        if not self.access_token:
            raise ValueError(
                "Kite access token not set. "
                "Run 'python utils/kite_auth.py' to generate token."
            )
        
        self.kite = KiteConnect(api_key=self.api_key)
        self.kite.set_access_token(self.access_token)
        
        # Cache for instrument tokens
        self._instruments_cache = None
    
    def get_instruments(self, exchange: str = "NFO") -> pd.DataFrame:
        """
        Get all instruments for an exchange.
        
        Args:
            exchange: Exchange code (NSE, NFO, BSE, BFO, MCX, CDS)
            
        Returns:
            DataFrame with instrument details
        """
        if self._instruments_cache is None:
            instruments = self.kite.instruments(exchange)
            self._instruments_cache = pd.DataFrame(instruments)
        return self._instruments_cache
    
    def get_instrument_token(self, symbol: str, exchange: str = "NSE") -> int:
        """
        Get instrument token for a symbol.
        
        Args:
            symbol: Trading symbol (e.g., "NIFTY 50", "RELIANCE")
            exchange: Exchange code
            
        Returns:
            Instrument token
        """
        # Check predefined tokens first
        if symbol.upper() in kite_config.INSTRUMENT_TOKENS:
            return kite_config.INSTRUMENT_TOKENS[symbol.upper()]
        
        instruments = self.get_instruments(exchange)
        match = instruments[instruments['tradingsymbol'] == symbol]
        
        if match.empty:
            raise ValueError(f"Instrument not found: {symbol} on {exchange}")
        
        return match.iloc[0]['instrument_token']
    
    def fetch_historical_data(
        self,
        instrument: str = "NIFTY",
        start_date: str = None,
        end_date: str = None,
        interval: str = "5minute",
        exchange: str = "NSE"
    ) -> pd.DataFrame:
        """
        Fetch historical OHLCV data.
        
        Args:
            instrument: Instrument symbol or token
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            interval: Candle interval (minute, 5minute, 15minute, day, etc.)
            exchange: Exchange code
            
        Returns:
            DataFrame with OHLCV data
        """
        if interval not in self.VALID_INTERVALS:
            raise ValueError(f"Invalid interval: {interval}. Valid: {self.VALID_INTERVALS}")
        
        # Parse dates
        if end_date is None:
            end_dt = datetime.now()
        else:
            end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        
        if start_date is None:
            # Default to max days for interval
            max_days = self.MAX_DAYS_PER_CALL[interval]
            start_dt = end_dt - timedelta(days=max_days)
        else:
            start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        
        # Get instrument token
        if isinstance(instrument, int):
            token = instrument
        elif instrument.upper() == "NIFTY":
            token = kite_config.INSTRUMENT_TOKENS["NIFTY"]
        elif instrument.upper() == "BANKNIFTY":
            token = kite_config.INSTRUMENT_TOKENS["BANKNIFTY"]
        else:
            token = self.get_instrument_token(instrument, exchange)
        
        print(f"Fetching {instrument} data ({interval})...")
        print(f"Period: {start_dt.strftime('%Y-%m-%d')} to {end_dt.strftime('%Y-%m-%d')}")
        
        # Fetch data in chunks if needed
        max_days = self.MAX_DAYS_PER_CALL[interval]
        all_data = []
        
        current_end = end_dt
        while current_end > start_dt:
            current_start = max(start_dt, current_end - timedelta(days=max_days))
            
            try:
                data = self.kite.historical_data(
                    instrument_token=token,
                    from_date=current_start,
                    to_date=current_end,
                    interval=interval
                )
                all_data.extend(data)
                print(f"  Fetched {len(data)} candles ({current_start.date()} to {current_end.date()})")
                
            except Exception as e:
                print(f"  Error fetching data: {e}")
                break
            
            current_end = current_start - timedelta(days=1)
        
        if not all_data:
            return pd.DataFrame()
        
        # Convert to DataFrame
        df = pd.DataFrame(all_data)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        df = df.drop_duplicates(subset=['date'])
        
        # Rename columns to match expected format
        df = df.rename(columns={
            'date': 'datetime',
            'open': 'Open',
            'high': 'High',
            'low': 'Low',
            'close': 'Close',
            'volume': 'Volume'
        })
        
        print(f"Total candles: {len(df)}")
        return df
    
    def fetch_options_chain(
        self,
        underlying: str = "NIFTY",
        expiry: str = None
    ) -> pd.DataFrame:
        """
        Fetch options chain for an underlying.
        
        Args:
            underlying: Underlying index/stock
            expiry: Expiry date (YYYY-MM-DD), defaults to nearest
            
        Returns:
            DataFrame with options data
        """
        instruments = self.get_instruments("NFO")
        
        # Filter for options
        options = instruments[
            (instruments['name'] == underlying) &
            (instruments['instrument_type'].isin(['CE', 'PE']))
        ].copy()
        
        if expiry:
            expiry_dt = datetime.strptime(expiry, "%Y-%m-%d").date()
            options = options[options['expiry'] == expiry_dt]
        else:
            # Get nearest expiry
            options['expiry'] = pd.to_datetime(options['expiry'])
            nearest_expiry = options['expiry'].min()
            options = options[options['expiry'] == nearest_expiry]
        
        return options.sort_values(['strike', 'instrument_type'])
    
    def fetch_vix(
        self,
        start_date: str = None,
        end_date: str = None,
        interval: str = "day"
    ) -> pd.DataFrame:
        """
        Fetch India VIX data.
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            interval: Candle interval
            
        Returns:
            DataFrame with VIX data
        """
        return self.fetch_historical_data(
            instrument=kite_config.INSTRUMENT_TOKENS["INDIA_VIX"],
            start_date=start_date,
            end_date=end_date,
            interval=interval
        )
    
    def get_ltp(self, instruments: List[str]) -> Dict[str, float]:
        """
        Get last traded price for instruments.
        
        Args:
            instruments: List of instrument identifiers (exchange:symbol)
            
        Returns:
            Dict mapping instrument to LTP
        """
        quotes = self.kite.ltp(instruments)
        return {k: v['last_price'] for k, v in quotes.items()}


def fetch_yearly_data(
    instrument: str = "NIFTY",
    interval: str = "5minute"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convenience function to fetch 1 year of data.
    
    Returns:
        Tuple of (price_data, vix_data)
    """
    fetcher = KiteDataFetcher()
    
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
    
    # Fetch price data
    price_data = fetcher.fetch_historical_data(
        instrument=instrument,
        start_date=start_date,
        end_date=end_date,
        interval=interval
    )
    
    # Fetch VIX data
    vix_data = fetcher.fetch_vix(
        start_date=start_date,
        end_date=end_date,
        interval="day"
    )
    
    return price_data, vix_data


if __name__ == "__main__":
    # Test the fetcher
    print("=" * 60)
    print("KITE DATA FETCHER TEST")
    print("=" * 60)
    
    try:
        fetcher = KiteDataFetcher()
        
        # Fetch sample data
        df = fetcher.fetch_historical_data(
            instrument="NIFTY",
            interval="5minute"
        )
        
        print(f"\nSample data:")
        print(df.head())
        print(f"\nTotal rows: {len(df)}")
        
    except Exception as e:
        print(f"\nError: {e}")
        print("\nTo use Kite data fetcher:")
        print("1. Set KITE_API_KEY and KITE_API_SECRET")
        print("2. Run: python utils/kite_auth.py")
        print("3. Then run this script again")
