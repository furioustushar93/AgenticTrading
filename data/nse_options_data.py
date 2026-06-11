"""
NSE Options Historical Data Fetcher

Fetches real options data from NSE Bhavcopy archives.
Options available:
1. NSE Website (limited to 90 days)
2. GitHub archive (5 years of data)
3. Direct Bhavcopy downloads

This provides REAL options premiums, OI, volume for accurate backtesting.
"""

import os
import sys
import requests
import zipfile
import io
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import pandas as pd
from pathlib import Path

# Data directory
DATA_DIR = Path(__file__).parent.parent / "data" / "options_cache"
DATA_DIR.mkdir(parents=True, exist_ok=True)


class NSEOptionsDataFetcher:
    """
    Fetches historical options data from NSE.
    
    Data includes:
    - Strike-wise premiums (Open, High, Low, Close)
    - Open Interest
    - Volume
    - Contracts traded
    """
    
    NSE_HEADERS = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5',
        'Accept-Encoding': 'gzip, deflate',
        'Connection': 'keep-alive',
    }
    
    # NSE Bhavcopy URL patterns
    BHAVCOPY_URL = "https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{year}/{month}/fo{date}bhav.csv.zip"
    
    def __init__(self, cache_dir: str = None):
        """Initialize with optional cache directory"""
        self.cache_dir = Path(cache_dir) if cache_dir else DATA_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update(self.NSE_HEADERS)
        
    def _get_bhavcopy_url(self, date: datetime) -> str:
        """Get Bhavcopy URL for a specific date"""
        year = date.strftime("%Y")
        month = date.strftime("%b").upper()
        date_str = date.strftime("%d%b%Y").upper()
        return self.BHAVCOPY_URL.format(year=year, month=month, date=date_str)
    
    def download_bhavcopy(self, date: datetime) -> Optional[pd.DataFrame]:
        """
        Download F&O Bhavcopy for a specific date.
        
        Returns DataFrame with columns:
        - INSTRUMENT, SYMBOL, EXPIRY_DT, STRIKE_PR, OPTION_TYP
        - OPEN, HIGH, LOW, CLOSE, SETTLE_PR
        - CONTRACTS, VAL_INLAKH, OPEN_INT, CHG_IN_OI
        """
        date_str = date.strftime("%Y-%m-%d")
        cache_file = self.cache_dir / f"bhavcopy_{date_str}.csv"
        
        # Check cache
        if cache_file.exists():
            return pd.read_csv(cache_file)
        
        url = self._get_bhavcopy_url(date)
        print(f"Downloading Bhavcopy for {date_str}...")
        
        try:
            # NSE requires cookies, get them first
            self.session.get("https://www.nseindia.com", timeout=10)
            
            response = self.session.get(url, timeout=30)
            
            if response.status_code != 200:
                print(f"  Failed: HTTP {response.status_code}")
                return None
            
            # Extract ZIP
            with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                csv_name = z.namelist()[0]
                with z.open(csv_name) as f:
                    df = pd.read_csv(f)
            
            # Cache it
            df.to_csv(cache_file, index=False)
            print(f"  Downloaded {len(df)} records")
            return df
            
        except Exception as e:
            print(f"  Error: {e}")
            return None
    
    def get_nifty_options(
        self, 
        date: datetime,
        expiry: str = None,
        option_type: str = None,
        strike_range: Tuple[float, float] = None
    ) -> pd.DataFrame:
        """
        Get NIFTY options data for a specific date.
        
        Args:
            date: Trading date
            expiry: Specific expiry date (YYYY-MM-DD) or None for all
            option_type: 'CE' or 'PE' or None for both
            strike_range: (min_strike, max_strike) or None for all
            
        Returns:
            DataFrame with options data
        """
        df = self.download_bhavcopy(date)
        
        if df is None or df.empty:
            return pd.DataFrame()
        
        # Filter for NIFTY options
        mask = (df['SYMBOL'] == 'NIFTY') & (df['INSTRUMENT'] == 'OPTIDX')
        df = df[mask].copy()
        
        if df.empty:
            return df
        
        # Parse expiry date
        df['EXPIRY_DT'] = pd.to_datetime(df['EXPIRY_DT'], format='%d-%b-%Y')
        
        # Apply filters
        if expiry:
            expiry_dt = pd.to_datetime(expiry)
            df = df[df['EXPIRY_DT'] == expiry_dt]
            
        if option_type:
            df = df[df['OPTION_TYP'] == option_type]
            
        if strike_range:
            df = df[(df['STRIKE_PR'] >= strike_range[0]) & 
                    (df['STRIKE_PR'] <= strike_range[1])]
        
        return df.sort_values(['EXPIRY_DT', 'STRIKE_PR', 'OPTION_TYP'])
    
    def get_atm_option_price(
        self,
        date: datetime,
        spot_price: float,
        option_type: str,
        expiry: str = None
    ) -> Optional[Dict]:
        """
        Get ATM option price for a given spot price.
        
        Returns dict with:
        - strike, premium (close), oi, volume
        """
        # Get nearest strike (NIFTY strikes are in 50s)
        atm_strike = round(spot_price / 50) * 50
        
        df = self.get_nifty_options(
            date=date,
            option_type=option_type,
            strike_range=(atm_strike - 100, atm_strike + 100)
        )
        
        if df.empty:
            return None
        
        # Get nearest expiry if not specified
        if expiry is None:
            nearest_expiry = df['EXPIRY_DT'].min()
            df = df[df['EXPIRY_DT'] == nearest_expiry]
        
        # Find exact ATM or nearest
        df['strike_diff'] = abs(df['STRIKE_PR'] - spot_price)
        nearest = df.loc[df['strike_diff'].idxmin()]
        
        return {
            'strike': nearest['STRIKE_PR'],
            'expiry': nearest['EXPIRY_DT'],
            'option_type': nearest['OPTION_TYP'],
            'open': nearest['OPEN'],
            'high': nearest['HIGH'],
            'low': nearest['LOW'],
            'close': nearest['CLOSE'],
            'settle': nearest['SETTLE_PR'],
            'oi': nearest['OPEN_INT'],
            'volume': nearest['CONTRACTS'],
        }
    
    def download_date_range(
        self, 
        start_date: datetime, 
        end_date: datetime
    ) -> Dict[str, pd.DataFrame]:
        """Download Bhavcopy for a date range"""
        data = {}
        current = start_date
        
        while current <= end_date:
            # Skip weekends
            if current.weekday() < 5:
                df = self.download_bhavcopy(current)
                if df is not None:
                    data[current.strftime("%Y-%m-%d")] = df
            current += timedelta(days=1)
        
        return data


def download_sample_options_data():
    """Download sample options data for testing"""
    fetcher = NSEOptionsDataFetcher()
    
    print("=" * 60)
    print("NSE OPTIONS DATA DOWNLOADER")
    print("=" * 60)
    
    # Try to download recent data
    today = datetime.now()
    
    # Go back to find a trading day
    for i in range(10):
        test_date = today - timedelta(days=i+1)
        if test_date.weekday() < 5:  # Weekday
            print(f"\nTrying {test_date.strftime('%Y-%m-%d')}...")
            df = fetcher.get_nifty_options(test_date)
            
            if not df.empty:
                print(f"\nNIFTY Options for {test_date.strftime('%Y-%m-%d')}:")
                print(f"Total records: {len(df)}")
                print(f"Expiries: {df['EXPIRY_DT'].dt.strftime('%Y-%m-%d').unique()[:5]}")
                print(f"Strike range: {df['STRIKE_PR'].min()} - {df['STRIKE_PR'].max()}")
                
                # Show ATM options
                print("\nSample ATM Options:")
                atm_ce = fetcher.get_atm_option_price(test_date, 23200, 'CE')
                atm_pe = fetcher.get_atm_option_price(test_date, 23200, 'PE')
                
                if atm_ce:
                    print(f"  CE {atm_ce['strike']}: ₹{atm_ce['close']:.2f} (OI: {atm_ce['oi']:,})")
                if atm_pe:
                    print(f"  PE {atm_pe['strike']}: ₹{atm_pe['close']:.2f} (OI: {atm_pe['oi']:,})")
                
                return df
    
    print("\nCould not download data. NSE may be blocking requests.")
    print("Alternative: Use the GitHub archive for historical data.")
    return None


if __name__ == "__main__":
    download_sample_options_data()
