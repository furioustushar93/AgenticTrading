"""
Real Options Data Integration

Uses the 5-year NSE options archive for accurate backtesting with real premiums.
Data source: NSE Bhavcopy (2020-2025)
"""

import os
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import pandas as pd
import glob

# Path to extracted bhavcopy data
BHAVCOPY_DIR = Path(__file__).parent / "nse_options_archive" / "bhavcopy" / "extracted"


class RealOptionsData:
    """
    Provides real historical options data from NSE Bhavcopy.
    
    Data includes:
    - Strike-wise premiums (Open, High, Low, Close, Settle)
    - Open Interest
    - Volume (Contracts)
    - Change in OI
    """
    
    def __init__(self, cache_enabled: bool = True):
        """Initialize with optional caching"""
        self.cache_enabled = cache_enabled
        self._date_file_map: Dict[str, str] = {}
        self._data_cache: Dict[str, pd.DataFrame] = {}
        self._build_date_map()
        
    def _build_date_map(self):
        """Build mapping of dates to file paths"""
        if not BHAVCOPY_DIR.exists():
            print(f"Warning: Bhavcopy directory not found: {BHAVCOPY_DIR}")
            print("Run: cd data && git clone https://github.com/sajal101agrawal/nse-options-last-5-years.git nse_options_archive")
            return
            
        # Pattern: fo01APR2025bhav.csv -> 2025-04-01
        for filepath in BHAVCOPY_DIR.glob("fo*.csv"):
            filename = filepath.name
            # Extract date parts: fo01APR2025bhav.csv
            try:
                day = filename[2:4]
                month_str = filename[4:7]
                year = filename[7:11]
                
                # Convert month
                months = {
                    'JAN': '01', 'FEB': '02', 'MAR': '03', 'APR': '04',
                    'MAY': '05', 'JUN': '06', 'JUL': '07', 'AUG': '08',
                    'SEP': '09', 'OCT': '10', 'NOV': '11', 'DEC': '12'
                }
                month = months.get(month_str)
                
                if month:
                    date_str = f"{year}-{month}-{day}"
                    self._date_file_map[date_str] = str(filepath)
            except:
                continue
                
        print(f"Loaded {len(self._date_file_map)} days of options data")
        if self._date_file_map:
            dates = sorted(self._date_file_map.keys())
            print(f"Date range: {dates[0]} to {dates[-1]}")
    
    def get_available_dates(self) -> List[str]:
        """Get list of available trading dates"""
        return sorted(self._date_file_map.keys())
    
    def load_day_data(self, date: str) -> pd.DataFrame:
        """
        Load all options data for a specific date.
        
        Args:
            date: Date string in YYYY-MM-DD format
            
        Returns:
            DataFrame with all F&O data for that day
        """
        if date in self._data_cache and self.cache_enabled:
            return self._data_cache[date].copy()
            
        filepath = self._date_file_map.get(date)
        if not filepath:
            return pd.DataFrame()
        
        try:
            df = pd.read_csv(filepath)
            
            # Verify required columns exist
            required_cols = ['SYMBOL', 'INSTRUMENT', 'STRIKE_PR', 'OPTION_TYP', 'CLOSE']
            if not all(col in df.columns for col in required_cols):
                print(f"Warning: Missing columns in {filepath}")
                return pd.DataFrame()
            
            if self.cache_enabled:
                self._data_cache[date] = df
                
            return df.copy()
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return pd.DataFrame()
    
    def get_nifty_options(
        self,
        date: str,
        expiry: str = None,
        option_type: str = None,
        strike_range: Tuple[float, float] = None
    ) -> pd.DataFrame:
        """
        Get NIFTY options for a specific date.
        
        Args:
            date: Trading date (YYYY-MM-DD)
            expiry: Expiry date (YYYY-MM-DD) or None for nearest
            option_type: 'CE' or 'PE' or None for both
            strike_range: (min_strike, max_strike) or None for all
            
        Returns:
            DataFrame with filtered options data
        """
        df = self.load_day_data(date)
        
        if df.empty:
            return df
            
        # Filter for NIFTY index options
        mask = (df['SYMBOL'] == 'NIFTY') & (df['INSTRUMENT'] == 'OPTIDX')
        df = df[mask].copy()
        
        if df.empty:
            return df
            
        # Parse expiry
        df['EXPIRY_DATE'] = pd.to_datetime(df['EXPIRY_DT'], format='%d-%b-%Y')
        
        # Apply filters
        if expiry:
            expiry_dt = pd.to_datetime(expiry)
            df = df[df['EXPIRY_DATE'] == expiry_dt]
        
        if option_type:
            df = df[df['OPTION_TYP'] == option_type]
            
        if strike_range:
            df = df[(df['STRIKE_PR'] >= strike_range[0]) & 
                    (df['STRIKE_PR'] <= strike_range[1])]
        
        return df.sort_values(['EXPIRY_DATE', 'STRIKE_PR', 'OPTION_TYP'])
    
    def get_nearest_expiry(self, date: str) -> Optional[str]:
        """Get nearest expiry date for a trading date"""
        df = self.get_nifty_options(date)
        if df.empty:
            return None
        return df['EXPIRY_DATE'].min().strftime('%Y-%m-%d')
    
    def get_atm_option(
        self,
        date: str,
        spot_price: float,
        option_type: str,
        expiry: str = None
    ) -> Optional[Dict]:
        """
        Get ATM option data for a given spot price.
        
        Args:
            date: Trading date
            spot_price: Current NIFTY spot price
            option_type: 'CE' or 'PE'
            expiry: Specific expiry or None for nearest
            
        Returns:
            Dict with option details including real premium
        """
        # Get nearest strike (NIFTY strikes in 50s)
        atm_strike = round(spot_price / 50) * 50
        
        # Get options around ATM
        df = self.get_nifty_options(
            date=date,
            option_type=option_type,
            strike_range=(atm_strike - 200, atm_strike + 200)
        )
        
        if df.empty:
            return None
            
        # Filter to nearest expiry if not specified
        if expiry is None:
            nearest_expiry = df['EXPIRY_DATE'].min()
            df = df[df['EXPIRY_DATE'] == nearest_expiry]
        else:
            expiry_dt = pd.to_datetime(expiry)
            df = df[df['EXPIRY_DATE'] == expiry_dt]
            
        if df.empty:
            return None
            
        # Find nearest strike to spot
        df['strike_diff'] = abs(df['STRIKE_PR'] - spot_price)
        nearest = df.loc[df['strike_diff'].idxmin()]
        
        return {
            'date': date,
            'strike': int(nearest['STRIKE_PR']),
            'expiry': nearest['EXPIRY_DATE'].strftime('%Y-%m-%d'),
            'option_type': nearest['OPTION_TYP'],
            'open': float(nearest['OPEN']),
            'high': float(nearest['HIGH']),
            'low': float(nearest['LOW']),
            'close': float(nearest['CLOSE']),
            'settle': float(nearest['SETTLE_PR']),
            'oi': int(nearest['OPEN_INT']),
            'volume': int(nearest['CONTRACTS']),
            'oi_change': int(nearest['CHG_IN_OI']),
        }
    
    def get_option_chain(
        self,
        date: str,
        spot_price: float,
        expiry: str = None,
        num_strikes: int = 10
    ) -> pd.DataFrame:
        """
        Get option chain around spot price.
        
        Args:
            date: Trading date
            spot_price: Current spot price
            expiry: Specific expiry or None for nearest
            num_strikes: Number of strikes above/below ATM
            
        Returns:
            DataFrame with CE and PE data for each strike
        """
        atm_strike = round(spot_price / 50) * 50
        strike_range = (atm_strike - num_strikes * 50, atm_strike + num_strikes * 50)
        
        df = self.get_nifty_options(date=date, strike_range=strike_range)
        
        if df.empty:
            return df
            
        # Filter to nearest expiry
        if expiry is None:
            nearest_expiry = df['EXPIRY_DATE'].min()
            df = df[df['EXPIRY_DATE'] == nearest_expiry]
        else:
            df = df[df['EXPIRY_DATE'] == pd.to_datetime(expiry)]
        
        # Pivot to get CE/PE side by side
        ce_df = df[df['OPTION_TYP'] == 'CE'][['STRIKE_PR', 'CLOSE', 'OPEN_INT', 'CHG_IN_OI', 'CONTRACTS']]
        ce_df = ce_df.rename(columns={
            'CLOSE': 'CE_Premium',
            'OPEN_INT': 'CE_OI',
            'CHG_IN_OI': 'CE_OI_Chg',
            'CONTRACTS': 'CE_Volume'
        })
        
        pe_df = df[df['OPTION_TYP'] == 'PE'][['STRIKE_PR', 'CLOSE', 'OPEN_INT', 'CHG_IN_OI', 'CONTRACTS']]
        pe_df = pe_df.rename(columns={
            'CLOSE': 'PE_Premium',
            'OPEN_INT': 'PE_OI',
            'CHG_IN_OI': 'PE_OI_Chg',
            'CONTRACTS': 'PE_Volume'
        })
        
        chain = ce_df.merge(pe_df, on='STRIKE_PR', how='outer')
        chain = chain.sort_values('STRIKE_PR')
        chain['ATM'] = chain['STRIKE_PR'] == atm_strike
        
        return chain


def test_real_options_data():
    """Test the real options data integration"""
    print("=" * 70)
    print("REAL OPTIONS DATA TEST")
    print("=" * 70)
    
    data = RealOptionsData()
    
    dates = data.get_available_dates()
    if not dates:
        print("No data available!")
        return
        
    print(f"\nAvailable dates: {len(dates)}")
    print(f"First date: {dates[0]}")
    print(f"Last date: {dates[-1]}")
    
    # Test with a recent date
    test_date = dates[-10] if len(dates) > 10 else dates[-1]
    print(f"\n--- Testing with date: {test_date} ---")
    
    # Get NIFTY options
    nifty_opts = data.get_nifty_options(test_date)
    print(f"NIFTY options records: {len(nifty_opts)}")
    
    if not nifty_opts.empty:
        # Get unique expiries
        expiries = nifty_opts['EXPIRY_DATE'].dt.strftime('%Y-%m-%d').unique()
        print(f"Expiries: {expiries[:3]}...")
        
        # Get strike range
        print(f"Strike range: {nifty_opts['STRIKE_PR'].min()} - {nifty_opts['STRIKE_PR'].max()}")
        
        # Test ATM option lookup
        spot = 23200  # Approximate NIFTY level
        
        atm_ce = data.get_atm_option(test_date, spot, 'CE')
        atm_pe = data.get_atm_option(test_date, spot, 'PE')
        
        print(f"\n--- ATM Options (Spot ~{spot}) ---")
        if atm_ce:
            print(f"CE {atm_ce['strike']}: ₹{atm_ce['close']:.2f}")
            print(f"   OI: {atm_ce['oi']:,} | Volume: {atm_ce['volume']:,}")
        if atm_pe:
            print(f"PE {atm_pe['strike']}: ₹{atm_pe['close']:.2f}")
            print(f"   OI: {atm_pe['oi']:,} | Volume: {atm_pe['volume']:,}")
        
        # Show option chain
        print(f"\n--- Option Chain ---")
        chain = data.get_option_chain(test_date, spot, num_strikes=5)
        if not chain.empty:
            print(chain[['STRIKE_PR', 'CE_Premium', 'CE_OI', 'PE_Premium', 'PE_OI', 'ATM']].to_string(index=False))


if __name__ == "__main__":
    test_real_options_data()
