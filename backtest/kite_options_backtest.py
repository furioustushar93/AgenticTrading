"""
Real 5-Minute Options Backtest using Zerodha Kite Data

Uses ACTUAL options prices from Kite Historical Data API.
"""

import os
import sys
from datetime import datetime, timedelta, time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import pandas as pd
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from kiteconnect import KiteConnect

# Load credentials
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / '.env')


class KiteOptionsBacktest:
    """
    Backtest using real Kite historical options data.
    """
    
    # Instrument tokens
    NIFTY_TOKEN = 256265
    BANKNIFTY_TOKEN = 260105
    
    def __init__(self):
        self.api_key = os.getenv('KITE_API_KEY')
        self.access_token = os.getenv('KITE_ACCESS_TOKEN')
        
        if not self.api_key or not self.access_token:
            raise ValueError("Kite credentials not found in .env")
        
        self.kite = KiteConnect(api_key=self.api_key)
        self.kite.set_access_token(self.access_token)
        
        # Cache for instruments
        self._instruments = None
        
    def get_instruments(self, exchange: str = "NFO") -> pd.DataFrame:
        """Get all F&O instruments"""
        if self._instruments is None:
            instruments = self.kite.instruments(exchange)
            self._instruments = pd.DataFrame(instruments)
        return self._instruments
    
    def get_nifty_options(self, expiry_date: str = None) -> pd.DataFrame:
        """Get NIFTY options instruments"""
        instruments = self.get_instruments("NFO")
        
        # Filter for NIFTY options
        nifty_opts = instruments[
            (instruments['name'] == 'NIFTY') & 
            (instruments['instrument_type'].isin(['CE', 'PE']))
        ].copy()
        
        if expiry_date:
            nifty_opts = nifty_opts[nifty_opts['expiry'] == expiry_date]
        
        return nifty_opts.sort_values(['expiry', 'strike', 'instrument_type'])
    
    def get_nearest_expiry(self) -> str:
        """Get nearest Thursday expiry"""
        opts = self.get_nifty_options()
        expiries = opts['expiry'].unique()
        expiries = sorted([e for e in expiries if e >= datetime.now().date()])
        return expiries[0] if expiries else None
    
    def fetch_option_history(
        self,
        strike: float,
        option_type: str,
        expiry: str,
        start_date: datetime,
        end_date: datetime,
        interval: str = "5minute"
    ) -> pd.DataFrame:
        """
        Fetch historical data for a specific option.
        
        Args:
            strike: Strike price
            option_type: 'CE' or 'PE'
            expiry: Expiry date
            start_date: Start datetime
            end_date: End datetime
            interval: Candle interval
        """
        # Find instrument token
        opts = self.get_nifty_options()
        
        if isinstance(expiry, str):
            expiry = datetime.strptime(expiry, "%Y-%m-%d").date()
        
        match = opts[
            (opts['strike'] == strike) & 
            (opts['instrument_type'] == option_type) &
            (opts['expiry'] == expiry)
        ]
        
        if match.empty:
            print(f"Option not found: NIFTY {strike} {option_type} {expiry}")
            return pd.DataFrame()
        
        token = match.iloc[0]['instrument_token']
        
        # Fetch historical data
        try:
            data = self.kite.historical_data(
                instrument_token=token,
                from_date=start_date,
                to_date=end_date,
                interval=interval
            )
            
            df = pd.DataFrame(data)
            if not df.empty:
                df['strike'] = strike
                df['option_type'] = option_type
                df['expiry'] = expiry
            return df
            
        except Exception as e:
            print(f"Error fetching {strike} {option_type}: {e}")
            return pd.DataFrame()
    
    def fetch_spot_history(
        self,
        start_date: datetime,
        end_date: datetime,
        interval: str = "5minute"
    ) -> pd.DataFrame:
        """Fetch NIFTY spot historical data"""
        try:
            data = self.kite.historical_data(
                instrument_token=self.NIFTY_TOKEN,
                from_date=start_date,
                to_date=end_date,
                interval=interval
            )
            return pd.DataFrame(data)
        except Exception as e:
            print(f"Error fetching spot data: {e}")
            return pd.DataFrame()
    
    def run_backtest(
        self,
        days_back: int = 30,
        initial_capital: float = 500000,
        risk_per_trade: float = 0.03,
        lot_size: int = 50,
    ) -> Dict:
        """
        Run backtest with real Kite options data.
        """
        print("=" * 70)
        print("KITE OPTIONS BACKTEST - REAL 5-MINUTE DATA")
        print("=" * 70)
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)
        
        print(f"Period: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
        print(f"Capital: ₹{initial_capital:,}")
        
        # Fetch spot data
        print("\nFetching NIFTY spot data...")
        spot_df = self.fetch_spot_history(start_date, end_date, "5minute")
        
        if spot_df.empty:
            print("Failed to fetch spot data")
            return {}
        
        print(f"Fetched {len(spot_df)} spot candles")
        
        # Get available options
        print("\nFetching options instruments...")
        options = self.get_nifty_options()
        print(f"Found {len(options)} NIFTY options")
        
        # Get expiries
        expiries = sorted(options['expiry'].unique())
        print(f"Expiries available: {expiries[:5]}...")
        
        # Backtest state
        trades = []
        daily_pnl = {}
        capital = initial_capital
        
        position = None
        entry_option = None
        entry_premium = 0
        entry_time = None
        lots = 0
        
        # Technical indicators
        ema_9 = None
        ema_20 = None
        price_history = []
        
        current_date = None
        daily_pnl_val = 0
        
        print("\n" + "-" * 70)
        print("Processing candles...")
        
        for idx in range(50, len(spot_df)):
            row = spot_df.iloc[idx]
            timestamp = row['date']
            close = row['close']
            
            candle_date = timestamp.date()
            candle_time = timestamp.time()
            
            # New day
            if current_date != candle_date:
                if current_date:
                    daily_pnl[str(current_date)] = daily_pnl_val
                    if daily_pnl_val != 0:
                        print(f"{current_date}: P&L ₹{daily_pnl_val:,.0f}")
                current_date = candle_date
                daily_pnl_val = 0
            
            # Skip non-market hours
            if candle_time < time(9, 20) or candle_time > time(15, 15):
                continue
            
            # Update indicators
            price_history.append(close)
            if len(price_history) > 100:
                price_history.pop(0)
            
            # EMA calculation
            if ema_9 is None:
                ema_9 = close
                ema_20 = close
            else:
                ema_9 = (close - ema_9) * (2/10) + ema_9
                ema_20 = (close - ema_20) * (2/21) + ema_20
            
            # Check existing position
            if position and entry_option:
                # Fetch current option price
                current_opt_df = self.fetch_option_history(
                    strike=entry_option['strike'],
                    option_type=entry_option['option_type'],
                    expiry=entry_option['expiry'],
                    start_date=timestamp - timedelta(minutes=5),
                    end_date=timestamp + timedelta(minutes=5),
                    interval="5minute"
                )
                
                if not current_opt_df.empty:
                    current_premium = current_opt_df.iloc[-1]['close']
                    pnl = (current_premium - entry_premium) * lot_size * lots
                    
                    # Exit conditions
                    risk_amount = initial_capital * risk_per_trade
                    if pnl >= risk_amount * 1.5 or pnl <= -risk_amount or candle_time >= time(15, 10):
                        trades.append({
                            'entry_time': entry_time,
                            'exit_time': timestamp,
                            'strike': entry_option['strike'],
                            'option_type': entry_option['option_type'],
                            'entry_premium': entry_premium,
                            'exit_premium': current_premium,
                            'lots': lots,
                            'pnl': pnl,
                        })
                        daily_pnl_val += pnl
                        capital += pnl
                        position = None
                        entry_option = None
            
            # Entry signals
            if position is None and candle_time < time(14, 30) and len(price_history) >= 3:
                signal = None
                
                # EMA crossover
                if ema_9 > ema_20 and price_history[-2] < ema_20:
                    signal = 'long'
                elif ema_9 < ema_20 and price_history[-2] > ema_20:
                    signal = 'short'
                
                # Momentum
                momentum = (close - price_history[-3]) / price_history[-3] * 100
                if momentum > 0.3 and ema_9 > ema_20:
                    signal = 'long'
                elif momentum < -0.3 and ema_9 < ema_20:
                    signal = 'short'
                
                if signal:
                    # Get ATM strike
                    atm_strike = round(close / 50) * 50
                    option_type = 'CE' if signal == 'long' else 'PE'
                    
                    # Find nearest expiry
                    future_expiries = [e for e in expiries if e >= candle_date]
                    if not future_expiries:
                        continue
                    expiry = future_expiries[0]
                    
                    # Fetch option data
                    opt_df = self.fetch_option_history(
                        strike=atm_strike,
                        option_type=option_type,
                        expiry=expiry,
                        start_date=timestamp - timedelta(minutes=5),
                        end_date=timestamp + timedelta(minutes=5),
                        interval="5minute"
                    )
                    
                    if not opt_df.empty:
                        entry_premium = opt_df.iloc[-1]['close']
                        
                        # Position sizing
                        risk_amount = initial_capital * risk_per_trade
                        max_loss = entry_premium * lot_size * 0.5
                        lots = max(1, min(10, int(risk_amount / max_loss)))
                        
                        position = signal
                        entry_option = {
                            'strike': atm_strike,
                            'option_type': option_type,
                            'expiry': expiry,
                        }
                        entry_time = timestamp
        
        # Final day
        if current_date:
            daily_pnl[str(current_date)] = daily_pnl_val
        
        # Results
        print("\n" + "=" * 70)
        print("RESULTS")
        print("=" * 70)
        
        if not trades:
            print("No trades executed")
            return {}
        
        trades_df = pd.DataFrame(trades)
        total_pnl = trades_df['pnl'].sum()
        winning = len(trades_df[trades_df['pnl'] > 0])
        
        print(f"\nTotal Trades: {len(trades_df)}")
        print(f"Winning: {winning} ({winning/len(trades_df)*100:.1f}%)")
        print(f"Total P&L: ₹{total_pnl:,.0f}")
        print(f"Return: {total_pnl/initial_capital*100:+.2f}%")
        
        return {
            'trades': trades_df,
            'daily_pnl': daily_pnl,
            'total_pnl': total_pnl,
        }


def main():
    """Run Kite options backtest"""
    try:
        backtest = KiteOptionsBacktest()
        results = backtest.run_backtest(days_back=30)
        return results
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return {}


if __name__ == "__main__":
    main()
