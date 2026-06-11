"""
Real Market Data Fetcher for Indian F&O Market

Supports multiple data sources:
1. yfinance (free, but limited for Indian options)
2. NSE direct (requires scraping)
3. Zerodha Kite Historical Data API (requires subscription)
4. TVDatafeed (TradingView data)

For this implementation, we'll use yfinance for index data
and simulate option chains based on real spot prices.
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, time, date
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    print("yfinance not installed. Run: pip install yfinance")


@dataclass
class RealOHLCV:
    """Real OHLCV candle data"""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int


@dataclass 
class RealMarketSnapshot:
    """Real market snapshot with actual price data"""
    timestamp: datetime
    spot_price: float
    open: float
    high: float
    low: float
    prev_day_close: float
    vwap: float
    volume: int
    vix: float
    is_expiry_day: bool
    event_active: bool
    option_chain: List  # Simulated based on real spot
    
    # Additional real data
    day_high: float
    day_low: float
    candle_range: float  # High - Low of current candle


class RealDataFetcher:
    """Fetches real historical data from market sources"""
    
    # NSE symbols
    NIFTY_SYMBOL = "^NSEI"  # Nifty 50
    BANKNIFTY_SYMBOL = "^NSEBANK"  # Bank Nifty
    VIX_SYMBOL = "^INDIAVIX"  # India VIX
    
    def __init__(self, instrument: str = "NIFTY"):
        self.instrument = instrument
        self.symbol = self.NIFTY_SYMBOL if instrument == "NIFTY" else self.BANKNIFTY_SYMBOL
        
    def fetch_historical_data(
        self,
        start_date: str,
        end_date: str,
        interval: str = "5m",  # "5m", "15m", "1h", "1d"
    ) -> pd.DataFrame:
        """
        Fetch real historical OHLCV data.
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            interval: Candle interval - "5m", "15m", "1h", "1d"
            
        Returns:
            DataFrame with OHLCV data
        """
        if not YFINANCE_AVAILABLE:
            raise ImportError("yfinance not installed")
            
        print(f"Fetching {self.instrument} data from {start_date} to {end_date} ({interval})...")
        
        # yfinance has limits on intraday data (last 60 days for 5m)
        ticker = yf.Ticker(self.symbol)
        
        # For intraday, we need to fetch in chunks
        if interval in ["5m", "15m"]:
            # yfinance allows max 60 days for intraday
            df = self._fetch_intraday_chunks(start_date, end_date, interval)
        else:
            df = ticker.history(start=start_date, end=end_date, interval=interval)
            
        if df.empty:
            print(f"No data returned for {self.symbol}")
            return pd.DataFrame()
            
        # Clean up the dataframe
        df = df.reset_index()
        df.columns = [c.lower() for c in df.columns]
        
        # Rename datetime column
        if 'datetime' in df.columns:
            df = df.rename(columns={'datetime': 'timestamp'})
        elif 'date' in df.columns:
            df = df.rename(columns={'date': 'timestamp'})
            
        print(f"Fetched {len(df)} candles")
        return df
        
    def _fetch_intraday_chunks(
        self,
        start_date: str,
        end_date: str,
        interval: str,
    ) -> pd.DataFrame:
        """Fetch intraday data in chunks due to yfinance limits"""
        ticker = yf.Ticker(self.symbol)
        
        start = datetime.strptime(start_date, "%Y-%m-%d")
        end = datetime.strptime(end_date, "%Y-%m-%d")
        
        # yfinance max is 60 days for intraday
        max_days = 59
        
        all_data = []
        current_start = start
        
        while current_start < end:
            current_end = min(current_start + timedelta(days=max_days), end)
            
            try:
                df = ticker.history(
                    start=current_start.strftime("%Y-%m-%d"),
                    end=current_end.strftime("%Y-%m-%d"),
                    interval=interval
                )
                
                if not df.empty:
                    all_data.append(df)
                    print(f"  Fetched {len(df)} candles from {current_start.date()} to {current_end.date()}")
                    
            except Exception as e:
                print(f"  Error fetching {current_start.date()} to {current_end.date()}: {e}")
                
            current_start = current_end + timedelta(days=1)
            
        if all_data:
            return pd.concat(all_data).drop_duplicates()
        return pd.DataFrame()
        
    def fetch_vix_data(
        self,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """Fetch India VIX data"""
        if not YFINANCE_AVAILABLE:
            return pd.DataFrame()
            
        ticker = yf.Ticker(self.VIX_SYMBOL)
        df = ticker.history(start=start_date, end=end_date)
        
        if not df.empty:
            df = df.reset_index()
            df.columns = [c.lower() for c in df.columns]
            
        return df


class RealDataBacktestEngine:
    """
    Backtest engine that uses real historical data.
    
    Processes actual OHLCV candles and generates signals based on
    real price movements.
    """
    
    def __init__(
        self,
        instrument: str = "NIFTY",
        timeframe: str = "5m",  # "5m" or "15m"
    ):
        self.instrument = instrument
        self.timeframe = timeframe
        self.fetcher = RealDataFetcher(instrument)
        
        # EMA state
        self.ema_9: Optional[float] = None
        self.ema_20: Optional[float] = None
        self.ema_9_prev: Optional[float] = None
        self.ema_20_prev: Optional[float] = None
        
        # Trading state
        self.position: Optional[str] = None  # "long", "short", None
        self.entry_price: float = 0
        self.entry_time: Optional[datetime] = None
        self.stop_loss: float = 0
        self.take_profit: float = 0
        
        # Results
        self.trades: List[Dict] = []
        self.daily_pnl: Dict[date, float] = {}
        
    def calculate_ema(self, prices: List[float], period: int) -> float:
        """Calculate EMA"""
        if len(prices) < period:
            return sum(prices) / len(prices)
            
        multiplier = 2 / (period + 1)
        ema = sum(prices[:period]) / period
        
        for price in prices[period:]:
            ema = (price - ema) * multiplier + ema
            
        return ema
        
    def update_ema(self, close: float) -> Tuple[float, float, Optional[str]]:
        """
        Update 9 and 20 EMA with new close price.
        Returns: (ema_9, ema_20, crossover_signal)
        """
        # Store previous values
        self.ema_9_prev = self.ema_9
        self.ema_20_prev = self.ema_20
        
        # Calculate new EMAs
        mult_9 = 2 / (9 + 1)
        mult_20 = 2 / (20 + 1)
        
        if self.ema_9 is None:
            self.ema_9 = close
            self.ema_20 = close
        else:
            self.ema_9 = (close - self.ema_9) * mult_9 + self.ema_9
            self.ema_20 = (close - self.ema_20) * mult_20 + self.ema_20
            
        # Detect crossover
        crossover = None
        if self.ema_9_prev is not None and self.ema_20_prev is not None:
            # Bullish crossover
            if self.ema_9_prev <= self.ema_20_prev and self.ema_9 > self.ema_20:
                crossover = "bullish"
            # Bearish crossover
            elif self.ema_9_prev >= self.ema_20_prev and self.ema_9 < self.ema_20:
                crossover = "bearish"
                
        return self.ema_9, self.ema_20, crossover
        
    def run_backtest(
        self,
        start_date: str,
        end_date: str,
        initial_capital: float = 500000,
        risk_per_trade_pct: float = 0.02,
        daily_target_pct: float = 0.03,  # 3% daily target
        daily_loss_cap_pct: float = 0.05,  # 5% daily loss cap
    ) -> Dict:
        """
        Run backtest on real data.
        
        Returns comprehensive results.
        """
        # Fetch real data
        df = self.fetcher.fetch_historical_data(start_date, end_date, self.timeframe)
        
        if df.empty:
            print("No data available for backtest")
            return {"error": "No data"}
            
        # Also fetch VIX
        vix_df = self.fetcher.fetch_vix_data(start_date, end_date)
        
        print(f"\nRunning backtest on {len(df)} real {self.timeframe} candles...")
        print(f"Capital: ₹{initial_capital:,.0f}, Risk/Trade: {risk_per_trade_pct*100}%")
        print(f"Daily Target: {daily_target_pct*100}%, Daily Loss Cap: {daily_loss_cap_pct*100}%")
        print("-" * 60)
        
        # Initialize
        capital = initial_capital
        active_capital = capital * 0.6  # 60% active
        current_date = None
        daily_pnl = 0
        daily_target_hit = False
        daily_loss_hit = False
        
        # Process each candle
        for idx, row in df.iterrows():
            timestamp = row['timestamp']
            if isinstance(timestamp, str):
                timestamp = pd.to_datetime(timestamp)
                
            # Localize if needed
            if timestamp.tzinfo is not None:
                timestamp = timestamp.tz_localize(None)
                
            candle_date = timestamp.date()
            candle_time = timestamp.time()
            
            # Get VIX for the day
            vix = 15.0  # Default
            if not vix_df.empty:
                vix_day = vix_df[vix_df['date'].dt.date == candle_date]
                if not vix_day.empty:
                    vix = vix_day['close'].iloc[0]
                    
            # New day - reset daily state
            if current_date != candle_date:
                if current_date is not None:
                    # Store previous day results
                    self.daily_pnl[current_date] = daily_pnl
                    pnl_pct = daily_pnl / active_capital * 100
                    target_marker = " 🎯" if daily_target_hit else ""
                    print(f"{current_date}: P&L ₹{daily_pnl:,.0f} ({pnl_pct:+.1f}%){target_marker}")
                    
                current_date = candle_date
                daily_pnl = 0
                daily_target_hit = False
                daily_loss_hit = False
                
            # Skip if daily target/loss hit
            if daily_target_hit or daily_loss_hit:
                continue
                
            # Skip pre-market and post-market
            if candle_time < time(9, 15) or candle_time > time(15, 30):
                continue
                
            # Extract OHLCV
            open_price = row['open']
            high = row['high']
            low = row['low']
            close = row['close']
            volume = row.get('volume', 0)
            
            # Update EMAs
            ema_9, ema_20, crossover = self.update_ema(close)
            
            # Check existing position
            if self.position:
                pnl = self._check_exit(close, high, low, timestamp, vix)
                if pnl is not None:
                    daily_pnl += pnl
                    capital += pnl
                    
                    # Check daily target
                    if daily_pnl >= active_capital * daily_target_pct:
                        daily_target_hit = True
                        
                    # Check daily loss cap
                    if daily_pnl <= -active_capital * daily_loss_cap_pct:
                        daily_loss_hit = True
                        
            # Look for new entry (if no position and not near EOD)
            if not self.position and candle_time < time(15, 0):
                signal = self._check_entry(
                    close, ema_9, ema_20, crossover, vix, candle_time
                )
                
                if signal:
                    # Calculate position size
                    risk_amount = active_capital * risk_per_trade_pct
                    
                    self.position = signal
                    self.entry_price = close
                    self.entry_time = timestamp
                    
                    # Set SL/TP based on ATR-like logic (using candle range)
                    candle_range = high - low
                    atr_estimate = candle_range * 2  # Rough ATR
                    
                    if signal == "long":
                        self.stop_loss = close - atr_estimate
                        self.take_profit = close + (atr_estimate * 1.5)  # 1.5:1 R:R
                    else:  # short
                        self.stop_loss = close + atr_estimate
                        self.take_profit = close - (atr_estimate * 1.5)
                        
        # Close any open position at end
        if self.position and df.iloc[-1] is not None:
            final_close = df.iloc[-1]['close']
            self._force_close(final_close, df.iloc[-1]['timestamp'])
            
        # Store final day
        if current_date:
            self.daily_pnl[current_date] = daily_pnl
            
        # Compile results
        return self._compile_results(initial_capital, capital)
        
    def _check_entry(
        self,
        close: float,
        ema_9: float,
        ema_20: float,
        crossover: Optional[str],
        vix: float,
        candle_time: time,
    ) -> Optional[str]:
        """Check for entry signal"""
        
        # VIX guard
        if vix > 25:
            return None
            
        # EMA crossover entry
        if crossover == "bullish":
            return "long"
        elif crossover == "bearish":
            return "short"
            
        # Trend continuation (if 9 EMA > 20 EMA, look for pullback)
        if ema_9 and ema_20:
            # Strong uptrend - buy on pullback to 9 EMA
            if ema_9 > ema_20 * 1.002:  # 0.2% above
                if close <= ema_9 * 1.001:  # Near 9 EMA
                    return "long"
                    
            # Strong downtrend - sell on pullback to 9 EMA
            if ema_9 < ema_20 * 0.998:  # 0.2% below
                if close >= ema_9 * 0.999:  # Near 9 EMA
                    return "short"
                    
        return None
        
    def _check_exit(
        self,
        close: float,
        high: float,
        low: float,
        timestamp: datetime,
        vix: float,
    ) -> Optional[float]:
        """Check for exit and return P&L if exit triggered"""
        
        if not self.position:
            return None
            
        pnl = None
        exit_reason = ""
        
        if self.position == "long":
            # Check stop loss (using low of candle)
            if low <= self.stop_loss:
                pnl = (self.stop_loss - self.entry_price) / self.entry_price
                exit_reason = "Stop Loss"
                
            # Check take profit (using high of candle)
            elif high >= self.take_profit:
                pnl = (self.take_profit - self.entry_price) / self.entry_price
                exit_reason = "Take Profit"
                
            # Smart exit - decent profit
            elif close > self.entry_price * 1.005:  # 0.5% profit
                if timestamp.time() >= time(14, 30):  # Near EOD
                    pnl = (close - self.entry_price) / self.entry_price
                    exit_reason = "EOD Profit Lock"
                    
        else:  # short
            # Check stop loss
            if high >= self.stop_loss:
                pnl = (self.entry_price - self.stop_loss) / self.entry_price
                exit_reason = "Stop Loss"
                
            # Check take profit
            elif low <= self.take_profit:
                pnl = (self.entry_price - self.take_profit) / self.entry_price
                exit_reason = "Take Profit"
                
            # Smart exit
            elif close < self.entry_price * 0.995:  # 0.5% profit
                if timestamp.time() >= time(14, 30):
                    pnl = (self.entry_price - close) / self.entry_price
                    exit_reason = "EOD Profit Lock"
                    
        # Time-based exit
        if pnl is None and timestamp.time() >= time(15, 20):
            if self.position == "long":
                pnl = (close - self.entry_price) / self.entry_price
            else:
                pnl = (self.entry_price - close) / self.entry_price
            exit_reason = "Time Exit"
            
        if pnl is not None:
            # Convert to rupees (assuming ~₹50 per point for Nifty lot)
            points = pnl * self.entry_price
            lot_value = 50 * 50  # 50 qty * ₹50 per point
            pnl_rupees = pnl * lot_value * 100  # Rough estimate
            
            self.trades.append({
                "entry_time": self.entry_time,
                "exit_time": timestamp,
                "direction": self.position,
                "entry_price": self.entry_price,
                "exit_price": close,
                "pnl_pct": pnl * 100,
                "pnl_rupees": pnl_rupees,
                "exit_reason": exit_reason,
            })
            
            # Reset position
            self.position = None
            self.entry_price = 0
            self.entry_time = None
            
            return pnl_rupees
            
        return None
        
    def _force_close(self, close: float, timestamp: datetime):
        """Force close position at end of backtest"""
        if self.position == "long":
            pnl = (close - self.entry_price) / self.entry_price
        else:
            pnl = (self.entry_price - close) / self.entry_price
            
        pnl_rupees = pnl * 50 * 50 * 100
        
        self.trades.append({
            "entry_time": self.entry_time,
            "exit_time": timestamp,
            "direction": self.position,
            "entry_price": self.entry_price,
            "exit_price": close,
            "pnl_pct": pnl * 100,
            "pnl_rupees": pnl_rupees,
            "exit_reason": "Backtest End",
        })
        
        self.position = None
        
    def _compile_results(self, initial_capital: float, final_capital: float) -> Dict:
        """Compile backtest results"""
        
        total_trades = len(self.trades)
        winners = [t for t in self.trades if t['pnl_rupees'] > 0]
        losers = [t for t in self.trades if t['pnl_rupees'] < 0]
        
        win_rate = len(winners) / total_trades * 100 if total_trades > 0 else 0
        
        total_pnl = sum(t['pnl_rupees'] for t in self.trades)
        avg_win = sum(t['pnl_rupees'] for t in winners) / len(winners) if winners else 0
        avg_loss = sum(t['pnl_rupees'] for t in losers) / len(losers) if losers else 0
        
        # Daily stats
        target_hit_days = sum(1 for pnl in self.daily_pnl.values() if pnl >= initial_capital * 0.6 * 0.03)
        profitable_days = sum(1 for pnl in self.daily_pnl.values() if pnl > 0)
        losing_days = sum(1 for pnl in self.daily_pnl.values() if pnl < 0)
        
        return {
            "summary": {
                "timeframe": self.timeframe,
                "total_trades": total_trades,
                "winning_trades": len(winners),
                "losing_trades": len(losers),
                "win_rate": round(win_rate, 2),
                "total_pnl": round(total_pnl, 2),
                "avg_win": round(avg_win, 2),
                "avg_loss": round(avg_loss, 2),
                "profit_factor": round(abs(sum(t['pnl_rupees'] for t in winners) / sum(t['pnl_rupees'] for t in losers)), 2) if losers else float('inf'),
                "return_pct": round(total_pnl / initial_capital * 100, 2),
            },
            "daily_stats": {
                "trading_days": len(self.daily_pnl),
                "target_hit_days": target_hit_days,
                "profitable_days": profitable_days,
                "losing_days": losing_days,
                "target_hit_pct": round(target_hit_days / len(self.daily_pnl) * 100, 2) if self.daily_pnl else 0,
            },
            "trades": self.trades,
            "daily_pnl": self.daily_pnl,
        }


def run_real_data_backtest():
    """Run backtest on real data for both 5m and 15m timeframes"""
    
    print("=" * 70)
    print("REAL DATA BACKTEST - 9/20 EMA STRATEGY")
    print("=" * 70)
    
    # Note: yfinance only provides last 60 days for intraday
    # For longer history, you'd need a paid data provider
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=55)).strftime("%Y-%m-%d")
    
    results = {}
    
    # Test 5-minute timeframe
    print("\n" + "=" * 70)
    print("5-MINUTE TIMEFRAME")
    print("=" * 70)
    
    engine_5m = RealDataBacktestEngine(instrument="NIFTY", timeframe="5m")
    results["5m"] = engine_5m.run_backtest(
        start_date=start_date,
        end_date=end_date,
        initial_capital=500000,
        risk_per_trade_pct=0.02,
        daily_target_pct=0.03,
        daily_loss_cap_pct=0.05,
    )
    
    # Test 15-minute timeframe
    print("\n" + "=" * 70)
    print("15-MINUTE TIMEFRAME")
    print("=" * 70)
    
    engine_15m = RealDataBacktestEngine(instrument="NIFTY", timeframe="15m")
    results["15m"] = engine_15m.run_backtest(
        start_date=start_date,
        end_date=end_date,
        initial_capital=500000,
        risk_per_trade_pct=0.02,
        daily_target_pct=0.03,
        daily_loss_cap_pct=0.05,
    )
    
    # Print comparison
    print("\n" + "=" * 70)
    print("COMPARISON: 5-MIN vs 15-MIN")
    print("=" * 70)
    
    print(f"\n{'Metric':<25} {'5-Min':>15} {'15-Min':>15}")
    print("-" * 55)
    
    for key in ["total_trades", "win_rate", "total_pnl", "profit_factor", "return_pct"]:
        val_5m = results["5m"]["summary"].get(key, 0)
        val_15m = results["15m"]["summary"].get(key, 0)
        
        if key == "total_pnl":
            print(f"{key:<25} {'₹' + str(int(val_5m)):>15} {'₹' + str(int(val_15m)):>15}")
        elif key in ["win_rate", "return_pct"]:
            print(f"{key:<25} {str(val_5m) + '%':>15} {str(val_15m) + '%':>15}")
        else:
            print(f"{key:<25} {val_5m:>15} {val_15m:>15}")
            
    print("\nDaily Target Performance:")
    print(f"{'Target Hit Days (5m)':<25} {results['5m']['daily_stats'].get('target_hit_days', 0)} ({results['5m']['daily_stats'].get('target_hit_pct', 0)}%)")
    print(f"{'Target Hit Days (15m)':<25} {results['15m']['daily_stats'].get('target_hit_days', 0)} ({results['15m']['daily_stats'].get('target_hit_pct', 0)}%)")
    
    return results


if __name__ == "__main__":
    run_real_data_backtest()
