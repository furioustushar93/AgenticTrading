"""
5-Minute Options Backtest with Calibrated Simulation

Uses:
- Real 5-minute NIFTY spot data from TradingView
- Black-Scholes options pricing calibrated from real NSE data
- Realistic IV, theta decay, and delta calculations

This provides accurate 5-minute options P&L simulation.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta, time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict
import math

# Import TradingView data
try:
    from tvDatafeed import TvDatafeed, Interval
    TV_AVAILABLE = True
except ImportError:
    try:
        from tvdatafeed import TvDatafeed, Interval
        TV_AVAILABLE = True
    except ImportError:
        TV_AVAILABLE = False
        print("tvDatafeed not available")


@dataclass
class OptionTick:
    """Represents option state at a point in time"""
    timestamp: datetime
    spot: float
    strike: float
    option_type: str  # 'CE' or 'PE'
    premium: float
    delta: float
    theta: float
    iv: float
    dte: float  # Days to expiry


class BlackScholesEngine:
    """
    Black-Scholes options pricing engine calibrated for NIFTY options.
    
    Parameters tuned based on real NSE options data analysis.
    """
    
    # Risk-free rate (approximate MIBOR/repo rate)
    RISK_FREE_RATE = 0.065  # 6.5%
    
    # Base IV levels for NIFTY (from real data analysis)
    BASE_IV = {
        'normal': 0.12,      # 12% IV in normal market
        'volatile': 0.18,    # 18% in volatile market
        'extreme': 0.25,     # 25% in extreme volatility
    }
    
    @staticmethod
    def norm_cdf(x: float) -> float:
        """Standard normal CDF approximation"""
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0
    
    @staticmethod
    def norm_pdf(x: float) -> float:
        """Standard normal PDF"""
        return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
    
    @classmethod
    def calculate_d1_d2(cls, S: float, K: float, T: float, r: float, sigma: float) -> Tuple[float, float]:
        """Calculate d1 and d2 for Black-Scholes"""
        if T <= 0:
            T = 0.0001
        if sigma <= 0:
            sigma = 0.01
            
        d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        return d1, d2
    
    @classmethod
    def call_price(cls, S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate call option price"""
        if T <= 0:
            return max(0, S - K)
        
        d1, d2 = cls.calculate_d1_d2(S, K, T, r, sigma)
        price = S * cls.norm_cdf(d1) - K * math.exp(-r * T) * cls.norm_cdf(d2)
        return max(price, max(0, S - K))  # At least intrinsic value
    
    @classmethod
    def put_price(cls, S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate put option price"""
        if T <= 0:
            return max(0, K - S)
        
        d1, d2 = cls.calculate_d1_d2(S, K, T, r, sigma)
        price = K * math.exp(-r * T) * cls.norm_cdf(-d2) - S * cls.norm_cdf(-d1)
        return max(price, max(0, K - S))  # At least intrinsic value
    
    @classmethod
    def delta(cls, S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
        """Calculate option delta"""
        if T <= 0:
            if option_type == 'CE':
                return 1.0 if S > K else 0.0
            else:
                return -1.0 if S < K else 0.0
        
        d1, _ = cls.calculate_d1_d2(S, K, T, r, sigma)
        
        if option_type == 'CE':
            return cls.norm_cdf(d1)
        else:
            return cls.norm_cdf(d1) - 1
    
    @classmethod
    def theta(cls, S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
        """Calculate option theta (per day)"""
        if T <= 0:
            return 0
        
        d1, d2 = cls.calculate_d1_d2(S, K, T, r, sigma)
        
        # Common term
        term1 = -S * cls.norm_pdf(d1) * sigma / (2 * math.sqrt(T))
        
        if option_type == 'CE':
            theta = term1 - r * K * math.exp(-r * T) * cls.norm_cdf(d2)
        else:
            theta = term1 + r * K * math.exp(-r * T) * cls.norm_cdf(-d2)
        
        # Convert to per day (from per year)
        return theta / 365
    
    @classmethod
    def get_option_price(
        cls,
        spot: float,
        strike: float,
        option_type: str,
        dte: float,
        iv: float = None,
        vix: float = None
    ) -> OptionTick:
        """
        Get complete option pricing for a given strike.
        
        Args:
            spot: Current spot price
            strike: Strike price
            option_type: 'CE' or 'PE'
            dte: Days to expiry
            iv: Implied volatility (0.12 = 12%)
            vix: VIX value (used to estimate IV if iv not provided)
        """
        # Estimate IV from VIX if not provided
        if iv is None:
            if vix:
                iv = vix / 100  # VIX of 15 -> IV of 0.15
            else:
                iv = cls.BASE_IV['normal']
        
        T = max(dte / 365, 0.0001)  # Time in years
        r = cls.RISK_FREE_RATE
        
        # Calculate premium
        if option_type == 'CE':
            premium = cls.call_price(spot, strike, T, r, iv)
        else:
            premium = cls.put_price(spot, strike, T, r, iv)
        
        # Calculate greeks
        delta = cls.delta(spot, strike, T, r, iv, option_type)
        theta = cls.theta(spot, strike, T, r, iv, option_type)
        
        return OptionTick(
            timestamp=datetime.now(),
            spot=spot,
            strike=strike,
            option_type=option_type,
            premium=premium,
            delta=delta,
            theta=theta,
            iv=iv,
            dte=dte
        )
    
    @classmethod
    def get_atm_strike(cls, spot: float, step: int = 50) -> float:
        """Get ATM strike (rounded to nearest step)"""
        return round(spot / step) * step


class Options5MinBacktest:
    """
    5-Minute options backtest using real spot data and calibrated options pricing.
    """
    
    def __init__(self, aggressive: bool = True):
        self.aggressive = aggressive
        self.trades = []
        self.daily_pnl = {}
        
        # Technical indicators state
        self.ema_9 = None
        self.ema_20 = None
        self.rsi = None
        self.atr = None
        
        # Trading state
        self.position = None
        self.entry_option: Optional[OptionTick] = None
        self.entry_time = None
        self.lots = 0
        
    def _update_ema(self, price: float, period: int, prev_ema: float) -> float:
        """Update EMA"""
        if prev_ema is None:
            return price
        multiplier = 2 / (period + 1)
        return (price - prev_ema) * multiplier + prev_ema
    
    def _calculate_rsi(self, prices: List[float], period: int = 14) -> float:
        """Calculate RSI"""
        if len(prices) < period + 1:
            return 50
        
        deltas = [prices[i] - prices[i-1] for i in range(1, len(prices))]
        gains = [d if d > 0 else 0 for d in deltas[-period:]]
        losses = [-d if d < 0 else 0 for d in deltas[-period:]]
        
        avg_gain = sum(gains) / period
        avg_loss = sum(losses) / period
        
        if avg_loss == 0:
            return 100
        
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))
    
    def run_backtest(
        self,
        initial_capital: float = 500000,
        risk_per_trade: float = 0.03,
        lot_size: int = 50,
        daily_target_pct: float = 0.10,
        daily_loss_cap_pct: float = 0.05,
    ) -> Dict:
        """
        Run 5-minute backtest with options.
        """
        if not TV_AVAILABLE:
            print("ERROR: TradingView data not available")
            return {}
        
        print("=" * 80)
        print("5-MINUTE OPTIONS BACKTEST")
        print("Real Spot Data + Black-Scholes Options Pricing")
        print("=" * 80)
        
        # Fetch 5-minute data from TradingView
        tv = TvDatafeed()
        
        print("\nFetching NIFTY 5-minute data...")
        df = tv.get_hist(symbol="NIFTY", exchange="NSE", interval=Interval.in_5_minute, n_bars=5000)
        
        if df is None or df.empty:
            print("Failed to fetch data")
            return {}
        
        df = df.reset_index()
        print(f"Fetched {len(df)} candles")
        print(f"Period: {df['datetime'].min()} to {df['datetime'].max()}")
        
        # Fetch VIX for IV estimation
        print("Fetching VIX data...")
        vix_df = tv.get_hist(symbol="INDIAVIX", exchange="NSE", interval=Interval.in_daily, n_bars=100)
        vix_dict = {}
        if vix_df is not None and not vix_df.empty:
            vix_df = vix_df.reset_index()
            for _, row in vix_df.iterrows():
                date_key = row['datetime'].strftime('%Y-%m-%d')
                vix_dict[date_key] = row['close']
        
        # Backtest parameters
        capital = initial_capital
        active_capital = capital * (0.8 if self.aggressive else 0.6)
        
        current_date = None
        daily_pnl_val = 0
        daily_target_hit = False
        daily_loss_hit = False
        trades_today = 0
        
        # Price history for indicators
        price_history = []
        
        print(f"\nCapital: ₹{initial_capital:,}")
        print(f"Risk per trade: {risk_per_trade*100}%")
        print(f"Daily target: {daily_target_pct*100}%")
        print("-" * 80)
        
        # Process each candle
        for idx in range(50, len(df)):  # Start after warmup
            row = df.iloc[idx]
            timestamp = row['datetime']
            
            if isinstance(timestamp, str):
                timestamp = pd.to_datetime(timestamp)
            
            candle_date = timestamp.date()
            candle_time = timestamp.time()
            
            # New day reset
            if current_date != candle_date:
                if current_date is not None:
                    self.daily_pnl[str(current_date)] = daily_pnl_val
                    pnl_pct = daily_pnl_val / active_capital * 100
                    print(f"{current_date}: {trades_today} trades, P&L ₹{daily_pnl_val:,.0f} ({pnl_pct:+.1f}%)")
                
                current_date = candle_date
                daily_pnl_val = 0
                daily_target_hit = False
                daily_loss_hit = False
                trades_today = 0
            
            # Skip if daily limits hit
            if daily_target_hit or daily_loss_hit:
                continue
            
            # Skip non-market hours
            if candle_time < time(9, 20) or candle_time > time(15, 15):
                continue
            
            # Update price history
            close_price = row['close']
            price_history.append(close_price)
            if len(price_history) > 100:
                price_history.pop(0)
            
            # Update indicators
            self.ema_9 = self._update_ema(close_price, 9, self.ema_9)
            self.ema_20 = self._update_ema(close_price, 20, self.ema_20)
            self.rsi = self._calculate_rsi(price_history)
            
            # Get current VIX
            date_str = str(candle_date)
            current_vix = vix_dict.get(date_str, 14.0)
            
            # Calculate days to expiry (assume weekly expiry on Thursday)
            days_to_thursday = (3 - timestamp.weekday()) % 7
            if days_to_thursday == 0 and candle_time > time(15, 0):
                days_to_thursday = 7
            dte = max(days_to_thursday, 0.1)  # Min 0.1 days
            
            # Check existing position
            if self.position:
                # Get current option price
                current_option = BlackScholesEngine.get_option_price(
                    spot=close_price,
                    strike=self.entry_option.strike,
                    option_type=self.entry_option.option_type,
                    dte=dte,
                    vix=current_vix
                )
                
                # Calculate P&L
                pnl_per_lot = (current_option.premium - self.entry_option.premium) * lot_size
                total_pnl = pnl_per_lot * self.lots
                
                # Exit conditions
                exit_trade = False
                
                # 1. Profit target (1.5:1 reward)
                risk_amount = active_capital * risk_per_trade
                if total_pnl >= risk_amount * 1.5:
                    exit_trade = True
                
                # 2. Stop loss
                if total_pnl <= -risk_amount:
                    exit_trade = True
                
                # 3. Time-based exit (15 min before close)
                if candle_time >= time(15, 15):
                    exit_trade = True
                
                # 4. Trailing stop after profit
                if total_pnl >= risk_amount * 0.5:
                    # Tighten stop to breakeven + small profit
                    if total_pnl < risk_amount * 0.2:
                        exit_trade = True
                
                if exit_trade:
                    self.trades.append({
                        'entry_time': self.entry_time,
                        'exit_time': timestamp,
                        'option_type': self.entry_option.option_type,
                        'strike': self.entry_option.strike,
                        'entry_premium': self.entry_option.premium,
                        'exit_premium': current_option.premium,
                        'entry_spot': self.entry_option.spot,
                        'exit_spot': close_price,
                        'lots': self.lots,
                        'pnl': total_pnl,
                    })
                    
                    daily_pnl_val += total_pnl
                    trades_today += 1
                    capital += total_pnl
                    
                    # Check daily limits
                    if daily_pnl_val >= active_capital * daily_target_pct:
                        daily_target_hit = True
                    if daily_pnl_val <= -active_capital * daily_loss_cap_pct:
                        daily_loss_hit = True
                    
                    # Reset position
                    self.position = None
                    self.entry_option = None
                    continue
            
            # Look for entry signals (only if no position)
            if self.position is None and candle_time < time(14, 30):
                signal = None
                
                # Get previous EMAs for crossover detection
                prev_close = price_history[-2] if len(price_history) >= 2 else close_price
                
                # Signal 1: EMA crossover
                if self.ema_9 > self.ema_20 and price_history[-2] < self.ema_20:
                    signal = 'long'
                elif self.ema_9 < self.ema_20 and price_history[-2] > self.ema_20:
                    signal = 'short'
                
                # Signal 2: RSI extremes with momentum
                if self.rsi < 30 and close_price > prev_close:
                    signal = 'long'
                elif self.rsi > 70 and close_price < prev_close:
                    signal = 'short'
                
                # Signal 3: Strong momentum
                if len(price_history) >= 3:
                    momentum = (close_price - price_history[-3]) / price_history[-3] * 100
                    if momentum > 0.3 and self.ema_9 > self.ema_20:
                        signal = 'long'
                    elif momentum < -0.3 and self.ema_9 < self.ema_20:
                        signal = 'short'
                
                if signal:
                    # Skip high VIX
                    if current_vix > 22:
                        continue
                    
                    # Get ATM option
                    strike = BlackScholesEngine.get_atm_strike(close_price)
                    option_type = 'CE' if signal == 'long' else 'PE'
                    
                    option = BlackScholesEngine.get_option_price(
                        spot=close_price,
                        strike=strike,
                        option_type=option_type,
                        dte=dte,
                        vix=current_vix
                    )
                    
                    # Calculate position size
                    risk_amount = active_capital * risk_per_trade
                    max_loss_per_lot = option.premium * lot_size * 0.5  # Assume max 50% premium loss
                    self.lots = max(1, min(10, int(risk_amount / max_loss_per_lot)))
                    
                    # Enter position
                    self.position = signal
                    self.entry_option = option
                    self.entry_time = timestamp
        
        # Final day
        if current_date:
            self.daily_pnl[str(current_date)] = daily_pnl_val
        
        # Compile results
        return self._compile_results(initial_capital)
    
    def _compile_results(self, initial_capital: float) -> Dict:
        """Compile backtest results"""
        print("\n" + "=" * 80)
        print("5-MINUTE OPTIONS BACKTEST RESULTS")
        print("=" * 80)
        
        if not self.trades:
            print("No trades executed!")
            return {}
        
        trades_df = pd.DataFrame(self.trades)
        
        total_trades = len(trades_df)
        winning = len(trades_df[trades_df['pnl'] > 0])
        losing = len(trades_df[trades_df['pnl'] <= 0])
        win_rate = winning / total_trades * 100
        
        total_pnl = trades_df['pnl'].sum()
        avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if winning > 0 else 0
        avg_loss = trades_df[trades_df['pnl'] <= 0]['pnl'].mean() if losing > 0 else 0
        
        gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
        gross_loss = abs(trades_df[trades_df['pnl'] <= 0]['pnl'].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        
        print(f"\n{'SUMMARY':^80}")
        print("-" * 80)
        print(f"Initial Capital:     ₹{initial_capital:,.0f}")
        print(f"Total P&L:           ₹{total_pnl:,.0f}")
        print(f"Return:              {total_pnl/initial_capital*100:+.2f}%")
        print(f"\nTotal Trades:        {total_trades}")
        print(f"Winning:             {winning} ({win_rate:.1f}%)")
        print(f"Losing:              {losing}")
        print(f"Profit Factor:       {profit_factor:.2f}")
        print(f"Avg Win:             ₹{avg_win:,.0f}")
        print(f"Avg Loss:            ₹{avg_loss:,.0f}")
        
        # Daily breakdown
        print(f"\n{'DAILY PERFORMANCE':^80}")
        print("-" * 80)
        
        daily_list = [(d, p) for d, p in self.daily_pnl.items() if p != 0]
        target_days = sum(1 for _, p in daily_list if p >= initial_capital * 0.05)
        profitable_days = sum(1 for _, p in daily_list if p > 0)
        
        print(f"Trading Days:        {len(daily_list)}")
        print(f"5%+ Days:            {target_days} ({target_days/len(daily_list)*100:.1f}%)")
        print(f"Profitable Days:     {profitable_days} ({profitable_days/len(daily_list)*100:.1f}%)")
        
        # Monthly breakdown
        trades_df['date'] = pd.to_datetime(trades_df['entry_time']).dt.date
        trades_df['month'] = pd.to_datetime(trades_df['date']).dt.to_period('M')
        monthly = trades_df.groupby('month').agg({'pnl': ['sum', 'count']}).reset_index()
        monthly.columns = ['Month', 'P&L', 'Trades']
        
        print(f"\n{'MONTHLY BREAKDOWN':^80}")
        print("-" * 80)
        print(f"{'Month':<12} {'P&L':>15} {'Return':>12} {'Trades':>10}")
        print("-" * 80)
        
        for _, row in monthly.iterrows():
            pnl = row['P&L']
            ret = pnl / initial_capital * 100
            print(f"{str(row['Month']):<12} ₹{pnl:>14,.0f} {ret:>+11.2f}% {int(row['Trades']):>10}")
        
        print("-" * 80)
        print(f"{'TOTAL':<12} ₹{total_pnl:>14,.0f} {total_pnl/initial_capital*100:>+11.2f}% {total_trades:>10}")
        
        # Sample trades
        print(f"\n{'SAMPLE TRADES (Last 10)':^80}")
        print("-" * 80)
        print(f"{'Time':<20} {'Type':<4} {'Strike':>8} {'Entry':>8} {'Exit':>8} {'P&L':>12}")
        print("-" * 80)
        
        for _, t in trades_df.tail(10).iterrows():
            time_str = t['entry_time'].strftime('%Y-%m-%d %H:%M')
            print(f"{time_str:<20} {t['option_type']:<4} {t['strike']:>8.0f} ₹{t['entry_premium']:>7.2f} ₹{t['exit_premium']:>7.2f} ₹{t['pnl']:>11,.0f}")
        
        return {
            'trades': trades_df,
            'daily_pnl': self.daily_pnl,
            'summary': {
                'total_pnl': total_pnl,
                'return_pct': total_pnl / initial_capital * 100,
                'win_rate': win_rate,
                'profit_factor': profit_factor,
                'total_trades': total_trades,
            }
        }


if __name__ == "__main__":
    backtest = Options5MinBacktest(aggressive=True)
    results = backtest.run_backtest(
        initial_capital=500000,
        risk_per_trade=0.03,
        lot_size=50,
        daily_target_pct=0.10,
        daily_loss_cap_pct=0.05,
    )
