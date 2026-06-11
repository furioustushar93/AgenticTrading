"""
Historical Data Generator for Backtesting

Generates realistic synthetic market data including:
- OHLCV candles for indices (NIFTY, BANKNIFTY)
- Option chain data with OI and Greeks
- India VIX simulation
- Event calendar integration
"""
import math
import random
from dataclasses import dataclass, field
from datetime import datetime, date, time, timedelta
from typing import Dict, List, Optional, Tuple
import numpy as np
from enum import Enum


class MarketCondition(Enum):
    """Market condition types for realistic simulation"""
    TRENDING_UP = "trending_up"
    TRENDING_DOWN = "trending_down"
    RANGE_BOUND = "range_bound"
    VOLATILE = "volatile"
    EXPIRY_DAY = "expiry_day"


@dataclass
class Candle:
    """OHLCV candle"""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int


@dataclass
class OptionData:
    """Option contract data"""
    strike: int
    option_type: str  # CE or PE
    ltp: float
    bid: float
    ask: float
    oi: int
    volume: int
    iv: float
    delta: float
    theta: float
    vega: float
    gamma: float


@dataclass
class MarketSnapshot:
    """Complete market snapshot at a point in time"""
    timestamp: datetime
    spot_price: float
    vix: float
    candle: Candle
    option_chain: List[OptionData]
    prev_day_high: float
    prev_day_low: float
    prev_day_close: float
    is_expiry_day: bool
    event_active: Optional[str] = None


@dataclass
class TradingDay:
    """Complete trading day data"""
    date: date
    is_expiry_day: bool
    expiry_instrument: Optional[str]
    event: Optional[str]
    condition: MarketCondition
    snapshots: List[MarketSnapshot] = field(default_factory=list)


class HistoricalDataGenerator:
    """
    Generates realistic historical market data for backtesting.
    
    Features:
    - Intraday price movements with realistic patterns
    - Option chain with Greeks calculation
    - VIX correlation with market movements
    - Event day simulation
    - Expiry day patterns
    """
    
    def __init__(
        self,
        instrument: str = "NIFTY",
        base_price: float = 24000,
        base_vix: float = 14.0,
        seed: int = 42,
    ):
        self.instrument = instrument
        self.base_price = base_price
        self.base_vix = base_vix
        self.seed = seed
        
        random.seed(seed)
        np.random.seed(seed)
        
        # Instrument configurations
        self.config = {
            "NIFTY": {
                "lot_size": 50,
                "strike_interval": 50,
                "daily_range_pct": 0.012,  # ~1.2% daily range
                "expiry_day": 0,  # Monday (0=Monday, 6=Sunday)
            },
            "BANKNIFTY": {
                "lot_size": 15,
                "strike_interval": 100,
                "daily_range_pct": 0.018,  # ~1.8% daily range
                "expiry_day": 2,  # Wednesday
            },
            "FINNIFTY": {
                "lot_size": 40,
                "strike_interval": 50,
                "daily_range_pct": 0.014,
                "expiry_day": 1,  # Tuesday
            },
        }
        
        # Event calendar (sample)
        self.events = {
            date(2025, 6, 6): "RBI_MPC",
            date(2025, 8, 8): "RBI_MPC",
            date(2026, 2, 1): "BUDGET",
        }
        
    def generate_trading_days(
        self,
        start_date: date,
        end_date: date,
    ) -> List[TradingDay]:
        """Generate multiple trading days"""
        trading_days = []
        current_date = start_date
        prev_close = self.base_price
        
        while current_date <= end_date:
            # Skip weekends
            if current_date.weekday() >= 5:
                current_date += timedelta(days=1)
                continue
                
            # Check if expiry day
            config = self.config.get(self.instrument, self.config["NIFTY"])
            is_expiry = current_date.weekday() == config["expiry_day"]
            
            # Check for events
            event = self.events.get(current_date)
            
            # Determine market condition
            condition = self._determine_condition(current_date, is_expiry, event)
            
            # Generate the trading day
            trading_day = self._generate_trading_day(
                current_date,
                prev_close,
                is_expiry,
                event,
                condition,
            )
            
            trading_days.append(trading_day)
            
            # Update prev_close for next day
            if trading_day.snapshots:
                prev_close = trading_day.snapshots[-1].spot_price
                
            current_date += timedelta(days=1)
            
        return trading_days
        
    def _determine_condition(
        self,
        trading_date: date,
        is_expiry: bool,
        event: Optional[str],
    ) -> MarketCondition:
        """Determine market condition for the day"""
        if event:
            return MarketCondition.VOLATILE
        if is_expiry:
            return MarketCondition.EXPIRY_DAY
            
        # Random condition based on probability
        r = random.random()
        if r < 0.25:
            return MarketCondition.TRENDING_UP
        elif r < 0.50:
            return MarketCondition.TRENDING_DOWN
        elif r < 0.85:
            return MarketCondition.RANGE_BOUND
        else:
            return MarketCondition.VOLATILE
            
    def _generate_trading_day(
        self,
        trading_date: date,
        prev_close: float,
        is_expiry: bool,
        event: Optional[str],
        condition: MarketCondition,
    ) -> TradingDay:
        """Generate complete trading day data"""
        config = self.config.get(self.instrument, self.config["NIFTY"])
        
        # Generate previous day OHLC (for CPR calculation)
        prev_day_range = prev_close * config["daily_range_pct"]
        prev_high = prev_close + prev_day_range * random.uniform(0.3, 0.7)
        prev_low = prev_close - prev_day_range * random.uniform(0.3, 0.7)
        
        # Generate gap open based on condition
        gap = self._generate_gap(prev_close, condition)
        open_price = prev_close + gap
        
        # Generate intraday snapshots (every 5 minutes from 9:15 to 15:30)
        snapshots = []
        current_price = open_price
        current_vix = self._generate_opening_vix(condition)
        
        # Market hours: 9:15 AM to 3:30 PM IST
        market_open = datetime.combine(trading_date, time(9, 15))
        market_close = datetime.combine(trading_date, time(15, 30))
        
        current_time = market_open
        candle_open = current_price
        candle_high = current_price
        candle_low = current_price
        
        while current_time <= market_close:
            # Generate price movement
            price_change = self._generate_price_movement(
                current_price,
                current_time,
                condition,
                is_expiry,
            )
            current_price += price_change
            
            # Update candle
            candle_high = max(candle_high, current_price)
            candle_low = min(candle_low, current_price)
            
            # Generate VIX movement
            vix_change = self._generate_vix_movement(
                current_vix,
                price_change,
                current_price,
                condition,
            )
            current_vix = max(8, min(35, current_vix + vix_change))
            
            # Create candle
            candle = Candle(
                timestamp=current_time,
                open=round(candle_open, 2),
                high=round(candle_high, 2),
                low=round(candle_low, 2),
                close=round(current_price, 2),
                volume=random.randint(100000, 500000),
            )
            
            # Generate option chain
            option_chain = self._generate_option_chain(
                current_price,
                current_vix,
                current_time,
                is_expiry,
            )
            
            # Create snapshot
            snapshot = MarketSnapshot(
                timestamp=current_time,
                spot_price=round(current_price, 2),
                vix=round(current_vix, 2),
                candle=candle,
                option_chain=option_chain,
                prev_day_high=round(prev_high, 2),
                prev_day_low=round(prev_low, 2),
                prev_day_close=round(prev_close, 2),
                is_expiry_day=is_expiry,
                event_active=event,
            )
            
            snapshots.append(snapshot)
            
            # Move to next 5-minute interval
            current_time += timedelta(minutes=5)
            
            # Reset candle for next interval
            candle_open = current_price
            candle_high = current_price
            candle_low = current_price
            
        return TradingDay(
            date=trading_date,
            is_expiry_day=is_expiry,
            expiry_instrument=self.instrument if is_expiry else None,
            event=event,
            condition=condition,
            snapshots=snapshots,
        )
        
    def _generate_gap(
        self,
        prev_close: float,
        condition: MarketCondition,
    ) -> float:
        """Generate opening gap"""
        base_gap_pct = 0.002  # 0.2% base gap
        
        if condition == MarketCondition.TRENDING_UP:
            return prev_close * base_gap_pct * random.uniform(0.5, 2.0)
        elif condition == MarketCondition.TRENDING_DOWN:
            return -prev_close * base_gap_pct * random.uniform(0.5, 2.0)
        elif condition == MarketCondition.VOLATILE:
            return prev_close * base_gap_pct * random.uniform(-3.0, 3.0)
        else:
            return prev_close * base_gap_pct * random.uniform(-1.0, 1.0)
            
    def _generate_opening_vix(self, condition: MarketCondition) -> float:
        """Generate opening VIX based on condition"""
        if condition == MarketCondition.VOLATILE:
            return self.base_vix + random.uniform(4, 8)
        elif condition == MarketCondition.EXPIRY_DAY:
            return self.base_vix + random.uniform(1, 3)
        elif condition == MarketCondition.RANGE_BOUND:
            return self.base_vix + random.uniform(-2, 1)
        else:
            return self.base_vix + random.uniform(-1, 2)
            
    def _generate_price_movement(
        self,
        current_price: float,
        current_time: datetime,
        condition: MarketCondition,
        is_expiry: bool,
    ) -> float:
        """Generate price movement for 5-minute interval"""
        hour = current_time.hour
        minute = current_time.minute
        
        # Base volatility (per 5-min)
        base_vol = current_price * 0.001  # 0.1%
        
        # Time-based adjustments
        if hour == 9 and minute < 30:
            # High volatility at open
            base_vol *= 2.0
        elif hour == 15 and minute >= 15:
            # High volatility near close
            base_vol *= 1.5
        elif hour >= 12 and hour < 14:
            # Lower volatility mid-day
            base_vol *= 0.7
            
        # Condition-based drift
        drift = 0
        if condition == MarketCondition.TRENDING_UP:
            drift = base_vol * 0.3
        elif condition == MarketCondition.TRENDING_DOWN:
            drift = -base_vol * 0.3
        elif condition == MarketCondition.VOLATILE:
            base_vol *= 1.5
            
        # Expiry day: more range-bound behavior
        if is_expiry and hour >= 14:
            base_vol *= 0.8
            drift *= 0.5
            
        # 3 PM short covering pattern
        if hour == 15 and minute >= 0 and minute < 15:
            if random.random() > 0.6:
                drift += base_vol * random.choice([-1, 1]) * 0.5
                
        # Generate movement with normal distribution
        movement = np.random.normal(drift, base_vol)
        
        return movement
        
    def _generate_vix_movement(
        self,
        current_vix: float,
        price_change: float,
        spot_price: float,
        condition: MarketCondition,
    ) -> float:
        """Generate VIX movement correlated with price"""
        # VIX typically moves inversely to price
        price_change_pct = price_change / spot_price
        
        # Base VIX change (inverse correlation)
        vix_change = -price_change_pct * 50  # Rough correlation
        
        # Add noise
        vix_change += np.random.normal(0, 0.1)
        
        # Mean reversion towards base
        reversion = (self.base_vix - current_vix) * 0.02
        vix_change += reversion
        
        return vix_change
        
    def _generate_option_chain(
        self,
        spot_price: float,
        vix: float,
        current_time: datetime,
        is_expiry: bool,
    ) -> List[OptionData]:
        """Generate option chain with Greeks"""
        config = self.config.get(self.instrument, self.config["NIFTY"])
        strike_interval = config["strike_interval"]
        
        # Round to nearest strike
        atm_strike = round(spot_price / strike_interval) * strike_interval
        
        # Generate strikes around ATM
        option_chain = []
        
        for i in range(-10, 11):
            strike = atm_strike + (i * strike_interval)
            
            # Calculate time to expiry
            if is_expiry:
                # Hours left in trading day
                market_close = datetime.combine(current_time.date(), time(15, 30))
                time_to_expiry = max(0.001, (market_close - current_time).total_seconds() / (365 * 24 * 3600))
            else:
                # Days to next expiry (simplified)
                days_to_expiry = (7 - current_time.weekday() + config["expiry_day"]) % 7
                if days_to_expiry == 0:
                    days_to_expiry = 7
                time_to_expiry = days_to_expiry / 365
                
            # Generate CE option
            ce_data = self._calculate_option_data(
                strike, "CE", spot_price, vix / 100, time_to_expiry
            )
            option_chain.append(ce_data)
            
            # Generate PE option
            pe_data = self._calculate_option_data(
                strike, "PE", spot_price, vix / 100, time_to_expiry
            )
            option_chain.append(pe_data)
            
        return option_chain
        
    def _calculate_option_data(
        self,
        strike: int,
        option_type: str,
        spot: float,
        sigma: float,
        T: float,
    ) -> OptionData:
        """Calculate option price and Greeks using Black-Scholes"""
        from scipy.stats import norm
        
        r = 0.07  # Risk-free rate
        
        if T <= 0:
            T = 0.001
            
        # Black-Scholes calculations
        d1 = (math.log(spot / strike) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        
        if option_type == "CE":
            price = spot * norm.cdf(d1) - strike * math.exp(-r * T) * norm.cdf(d2)
            delta = norm.cdf(d1)
        else:
            price = strike * math.exp(-r * T) * norm.cdf(-d2) - spot * norm.cdf(-d1)
            delta = norm.cdf(d1) - 1
            
        gamma = norm.pdf(d1) / (spot * sigma * math.sqrt(T))
        theta = (-(spot * norm.pdf(d1) * sigma) / (2 * math.sqrt(T)) - 
                 r * strike * math.exp(-r * T) * norm.cdf(d2 if option_type == "CE" else -d2)) / 365
        vega = spot * math.sqrt(T) * norm.pdf(d1) * 0.01
        
        # Add bid-ask spread
        spread = max(0.5, price * 0.02)
        bid = max(0.05, price - spread / 2)
        ask = price + spread / 2
        
        # Generate OI (higher for ATM)
        moneyness = abs(spot - strike) / spot
        base_oi = 500000 * math.exp(-10 * moneyness)
        oi = int(base_oi * random.uniform(0.7, 1.3))
        
        return OptionData(
            strike=strike,
            option_type=option_type,
            ltp=round(price, 2),
            bid=round(bid, 2),
            ask=round(ask, 2),
            oi=oi,
            volume=int(oi * random.uniform(0.05, 0.15)),
            iv=round(sigma * 100, 2),
            delta=round(delta, 4),
            theta=round(theta, 2),
            vega=round(vega, 2),
            gamma=round(gamma, 6),
        )


def generate_sample_data(
    start_date: date = None,
    end_date: date = None,
    instrument: str = "NIFTY",
) -> List[TradingDay]:
    """Convenience function to generate sample data"""
    if start_date is None:
        start_date = date(2025, 1, 1)
    if end_date is None:
        end_date = date(2025, 6, 30)
        
    generator = HistoricalDataGenerator(instrument=instrument)
    return generator.generate_trading_days(start_date, end_date)
