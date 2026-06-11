"""
INDIAN TRADER STRATEGIES - AGENTIC FRAMEWORK
=============================================

Implements strategies from top Indian trading educators:
1. Subhashish Pani (Power of Stocks) - 5 EMA Reversal
2. Stock Burner (Dinesh Kirola) - Big Bar + 9/20 EMA 
3. Anish Singh Thakur (Booming Bulls) - 10 AM Breakout + Bull/Bear Traps

Based on: india_trader_strategy_deepdive.html
"""

from dataclasses import dataclass, field
from datetime import datetime, date, time, timedelta
from typing import Dict, List, Optional, Tuple, Literal
from enum import Enum
from abc import ABC, abstractmethod
import math


# ==================== DATA STRUCTURES ====================

class SignalStrength(Enum):
    VERY_STRONG = 5
    STRONG = 4
    MODERATE = 3
    WEAK = 2
    NO_SIGNAL = 0


class OptionType(Enum):
    CALL = "CE"
    PUT = "PE"


@dataclass
class MarketData:
    """Market data with all required indicators"""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int
    
    # EMAs
    ema_5: Optional[float] = None
    ema_9: Optional[float] = None
    ema_20: Optional[float] = None
    ema_50: Optional[float] = None
    
    # Other indicators
    rsi: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    atr: Optional[float] = None
    vwap: Optional[float] = None
    adx: Optional[float] = None
    volume_ratio: Optional[float] = None
    
    prev_day_high: Optional[float] = None
    prev_day_low: Optional[float] = None
    prev_day_close: Optional[float] = None


@dataclass
class TradeSignal:
    """Trading signal from a strategy"""
    strategy_name: str
    timestamp: datetime
    option_type: OptionType
    entry_price: float
    stop_loss: float
    target: float
    confidence: float
    reasoning: str
    risk_reward: float = 0.0
    metadata: Dict = field(default_factory=dict)


@dataclass
class TradeResult:
    """Result of a completed trade"""
    strategy: str
    entry_time: datetime
    exit_time: datetime
    option_type: OptionType
    entry_price: float
    exit_price: float
    stop_loss: float
    target: float
    lots: int
    pnl_points: float
    pnl_rupees: float
    exit_reason: str


# ==================== CONFIGURATION ====================

@dataclass
class IndianTraderConfig:
    """Configuration for Indian trader strategies"""
    
    initial_capital: float = 500000
    lot_size: int = 50
    max_lots: int = 3
    min_lots: int = 1
    max_risk_per_trade_pct: float = 0.02
    
    # Timing
    market_open: time = time(9, 15)
    trading_start: time = time(9, 35)  # Skip first 20 min
    orb_time: time = time(10, 0)       # Opening Range Breakout time
    trading_end: time = time(14, 30)
    force_exit: time = time(15, 10)
    
    # Strategy weights
    enable_5ema_reversal: bool = True      # Subhashish Pani
    enable_big_bar: bool = True            # Stock Burner
    enable_ema_crossover: bool = True      # Stock Burner
    enable_orb: bool = True                # Anish Singh Thakur
    enable_bull_bear_trap: bool = True     # Anish Singh Thakur
    
    # Risk management
    max_daily_loss_pct: float = 0.04
    max_daily_profit_pct: float = 0.08
    max_trades_per_day: int = 4
    cooldown_candles: int = 2


# ==================== STRATEGY 1: SUBHASHISH PANI - 5 EMA REVERSAL ====================

class FiveEMAReversal:
    """
    Subhashish Pani's 5 EMA Reversal Strategy
    
    SELL Setup (5 min):
    1. Wait for candle that closes COMPLETELY ABOVE 5 EMA (no touch) = Alert Candle
    2. If next candle also above EMA without breaking Alert low, shift Alert Candle
    3. When candle breaks Alert Candle's LOW → Short (Buy PUT)
    4. SL = Alert Candle's HIGH
    5. Target = 1:3 R:R minimum
    
    BUY Setup (mirror for longs):
    1. Candle closes COMPLETELY BELOW 5 EMA = Alert Candle
    2. When candle breaks Alert Candle's HIGH → Long (Buy CALL)
    3. SL = Alert Candle's LOW
    
    Claimed Win Rate: 60%+
    """
    
    def __init__(self):
        self.name = "5EMA_Reversal_Subhashish"
        self.alert_candle_sell: Optional[Dict] = None
        self.alert_candle_buy: Optional[Dict] = None
        self.history: List[MarketData] = []
        self.cooldown = 0
        
    def update(self, data: MarketData) -> Optional[TradeSignal]:
        if not data.ema_5:
            return None
            
        self.history.append(data)
        if len(self.history) > 50:
            self.history.pop(0)
            
        if self.cooldown > 0:
            self.cooldown -= 1
            return None
            
        # Check for SELL alert candle (completely ABOVE 5 EMA)
        candle_completely_above = data.low > data.ema_5
        
        # Check for BUY alert candle (completely BELOW 5 EMA)
        candle_completely_below = data.high < data.ema_5
        
        # Update or set SELL alert candle
        if candle_completely_above:
            if self.alert_candle_sell is None:
                self.alert_candle_sell = {
                    'high': data.high,
                    'low': data.low,
                    'time': data.timestamp
                }
            else:
                # Shift alert candle if new candle doesn't break previous low
                if data.low >= self.alert_candle_sell['low']:
                    self.alert_candle_sell = {
                        'high': data.high,
                        'low': data.low,
                        'time': data.timestamp
                    }
        
        # Update or set BUY alert candle
        if candle_completely_below:
            if self.alert_candle_buy is None:
                self.alert_candle_buy = {
                    'high': data.high,
                    'low': data.low,
                    'time': data.timestamp
                }
            else:
                # Shift alert candle if new candle doesn't break previous high
                if data.high <= self.alert_candle_buy['high']:
                    self.alert_candle_buy = {
                        'high': data.high,
                        'low': data.low,
                        'time': data.timestamp
                    }
        
        # Check for SELL signal (break of alert candle low)
        if self.alert_candle_sell and not candle_completely_above:
            if data.close < self.alert_candle_sell['low']:
                sl = self.alert_candle_sell['high'] + 5
                entry = data.close
                risk = sl - entry
                target = entry - (risk * 3)  # 1:3 R:R
                
                signal = TradeSignal(
                    strategy_name=self.name,
                    timestamp=data.timestamp,
                    option_type=OptionType.PUT,
                    entry_price=entry,
                    stop_loss=sl,
                    target=target,
                    confidence=0.85,
                    reasoning=f"5 EMA Sell: Alert candle low {self.alert_candle_sell['low']:.2f} broken",
                    risk_reward=3.0,
                    metadata={'alert_high': self.alert_candle_sell['high'], 'alert_low': self.alert_candle_sell['low']}
                )
                
                self.alert_candle_sell = None
                self.cooldown = 5
                return signal
        
        # Check for BUY signal (break of alert candle high)
        if self.alert_candle_buy and not candle_completely_below:
            if data.close > self.alert_candle_buy['high']:
                sl = self.alert_candle_buy['low'] - 5
                entry = data.close
                risk = entry - sl
                target = entry + (risk * 3)  # 1:3 R:R
                
                signal = TradeSignal(
                    strategy_name=self.name,
                    timestamp=data.timestamp,
                    option_type=OptionType.CALL,
                    entry_price=entry,
                    stop_loss=sl,
                    target=target,
                    confidence=0.80,
                    reasoning=f"5 EMA Buy: Alert candle high {self.alert_candle_buy['high']:.2f} broken",
                    risk_reward=3.0,
                    metadata={'alert_high': self.alert_candle_buy['high'], 'alert_low': self.alert_candle_buy['low']}
                )
                
                self.alert_candle_buy = None
                self.cooldown = 5
                return signal
                
        return None
    
    def reset_daily(self):
        self.alert_candle_sell = None
        self.alert_candle_buy = None
        self.cooldown = 0


# ==================== STRATEGY 2: STOCK BURNER - BIG BAR ====================

class BigBarStrategy:
    """
    Stock Burner's Big Bar Scalping Strategy
    
    Rules:
    1. Identify Big Bar = candle with body significantly larger than average
    2. Do NOT enter on Big Bar itself
    3. Wait for retest of Big Bar's edge (high for bullish, low for bearish)
    4. Enter when price bounces off Big Bar edge with confirming candle
    5. SL = 10% of option premium
    6. Target = 10-15% profit on premium
    
    Philosophy: Strict discipline, no greed, exit at target
    """
    
    def __init__(self):
        self.name = "BigBar_StockBurner"
        self.history: List[MarketData] = []
        self.big_bar: Optional[Dict] = None
        self.big_bar_direction: Optional[str] = None
        self.waiting_for_retest: bool = False
        self.cooldown = 0
        
    def _calculate_avg_body(self) -> float:
        if len(self.history) < 10:
            return 0
        bodies = [abs(h.close - h.open) for h in self.history[-20:]]
        return sum(bodies) / len(bodies)
        
    def update(self, data: MarketData) -> Optional[TradeSignal]:
        self.history.append(data)
        if len(self.history) > 50:
            self.history.pop(0)
            
        if self.cooldown > 0:
            self.cooldown -= 1
            return None
            
        if len(self.history) < 10:
            return None
            
        avg_body = self._calculate_avg_body()
        current_body = abs(data.close - data.open)
        
        # Identify Big Bar (body > 2x average)
        is_big_bar = current_body > avg_body * 2
        
        if is_big_bar and not self.waiting_for_retest:
            self.big_bar = {
                'high': data.high,
                'low': data.low,
                'open': data.open,
                'close': data.close,
                'body': current_body,
                'time': data.timestamp
            }
            self.big_bar_direction = "bullish" if data.close > data.open else "bearish"
            self.waiting_for_retest = True
            return None
            
        # Check for retest and entry
        if self.waiting_for_retest and self.big_bar:
            if self.big_bar_direction == "bullish":
                # Wait for retest of Big Bar high, then bounce
                if data.low <= self.big_bar['high'] <= data.high:
                    # Retest happened, check for bounce (close above Big Bar high)
                    if data.close > self.big_bar['high'] and data.close > data.open:
                        entry = data.close
                        risk = entry * 0.10 / 50  # 10% of premium approximation
                        sl = entry - risk
                        target = entry + (risk * 1.5)  # 10-15% profit
                        
                        signal = TradeSignal(
                            strategy_name=self.name,
                            timestamp=data.timestamp,
                            option_type=OptionType.CALL,
                            entry_price=entry,
                            stop_loss=sl,
                            target=target,
                            confidence=0.75,
                            reasoning=f"Big Bar bullish retest at {self.big_bar['high']:.2f}",
                            risk_reward=1.5,
                            metadata={'big_bar_high': self.big_bar['high'], 'big_bar_low': self.big_bar['low']}
                        )
                        
                        self.waiting_for_retest = False
                        self.big_bar = None
                        self.cooldown = 3
                        return signal
                        
            elif self.big_bar_direction == "bearish":
                # Wait for retest of Big Bar low, then rejection
                if data.low <= self.big_bar['low'] <= data.high:
                    # Retest happened, check for rejection (close below Big Bar low)
                    if data.close < self.big_bar['low'] and data.close < data.open:
                        entry = data.close
                        risk = entry * 0.10 / 50
                        sl = entry + risk
                        target = entry - (risk * 1.5)
                        
                        signal = TradeSignal(
                            strategy_name=self.name,
                            timestamp=data.timestamp,
                            option_type=OptionType.PUT,
                            entry_price=entry,
                            stop_loss=sl,
                            target=target,
                            confidence=0.78,
                            reasoning=f"Big Bar bearish retest at {self.big_bar['low']:.2f}",
                            risk_reward=1.5,
                            metadata={'big_bar_high': self.big_bar['high'], 'big_bar_low': self.big_bar['low']}
                        )
                        
                        self.waiting_for_retest = False
                        self.big_bar = None
                        self.cooldown = 3
                        return signal
            
            # Invalidate Big Bar after 5 candles without retest
            if len(self.history) > 0:
                time_since_big_bar = (data.timestamp - self.big_bar['time']).total_seconds() / 300  # 5-min candles
                if time_since_big_bar > 5:
                    self.waiting_for_retest = False
                    self.big_bar = None
                    
        return None
    
    def reset_daily(self):
        self.big_bar = None
        self.waiting_for_retest = False
        self.cooldown = 0


# ==================== STRATEGY 3: STOCK BURNER - 9/20 EMA CROSSOVER ====================

class EMACrossover920:
    """
    Stock Burner's 9/20 EMA Crossover Strategy
    
    Rules:
    1. Plot 9 EMA and 20 EMA on 5-min chart
    2. Bullish: 9 EMA crosses above 20 EMA + price above both → Buy CE
    3. Bearish: 9 EMA crosses below 20 EMA + price below both → Buy PE
    4. Price action must support crossover (not mechanical)
    5. SL = Below crossover candle low (longs) / Above high (shorts)
    6. Target = 1:2 R:R minimum
    """
    
    def __init__(self):
        self.name = "EMA_920_StockBurner"
        self.prev_ema_9: Optional[float] = None
        self.prev_ema_20: Optional[float] = None
        self.cooldown = 0
        
    def update(self, data: MarketData) -> Optional[TradeSignal]:
        if not all([data.ema_9, data.ema_20]):
            return None
            
        if self.prev_ema_9 is None:
            self.prev_ema_9 = data.ema_9
            self.prev_ema_20 = data.ema_20
            return None
            
        if self.cooldown > 0:
            self.cooldown -= 1
            self.prev_ema_9 = data.ema_9
            self.prev_ema_20 = data.ema_20
            return None
            
        # Detect crossovers
        bullish_cross = self.prev_ema_9 <= self.prev_ema_20 and data.ema_9 > data.ema_20
        bearish_cross = self.prev_ema_9 >= self.prev_ema_20 and data.ema_9 < data.ema_20
        
        # Price confirmation
        price_above_both = data.close > data.ema_9 and data.close > data.ema_20
        price_below_both = data.close < data.ema_9 and data.close < data.ema_20
        
        # Candle confirmation
        green_candle = data.close > data.open
        red_candle = data.close < data.open
        
        self.prev_ema_9 = data.ema_9
        self.prev_ema_20 = data.ema_20
        
        # Bullish signal
        if bullish_cross and price_above_both and green_candle:
            sl = data.low - 10
            entry = data.close
            risk = entry - sl
            target = entry + (risk * 2)  # 1:2 R:R
            
            signal = TradeSignal(
                strategy_name=self.name,
                timestamp=data.timestamp,
                option_type=OptionType.CALL,
                entry_price=entry,
                stop_loss=sl,
                target=target,
                confidence=0.75,
                reasoning=f"9/20 EMA bullish cross, price above both EMAs",
                risk_reward=2.0,
                metadata={'ema_9': data.ema_9, 'ema_20': data.ema_20}
            )
            
            self.cooldown = 5
            return signal
            
        # Bearish signal
        if bearish_cross and price_below_both and red_candle:
            sl = data.high + 10
            entry = data.close
            risk = sl - entry
            target = entry - (risk * 2)  # 1:2 R:R
            
            signal = TradeSignal(
                strategy_name=self.name,
                timestamp=data.timestamp,
                option_type=OptionType.PUT,
                entry_price=entry,
                stop_loss=sl,
                target=target,
                confidence=0.80,
                reasoning=f"9/20 EMA bearish cross, price below both EMAs",
                risk_reward=2.0,
                metadata={'ema_9': data.ema_9, 'ema_20': data.ema_20}
            )
            
            self.cooldown = 5
            return signal
            
        return None
    
    def reset_daily(self):
        self.cooldown = 0


# ==================== STRATEGY 4: ANISH SINGH THAKUR - 10 AM ORB ====================

class OpeningRangeBreakout:
    """
    Anish Singh Thakur's 10 AM Opening Range Breakout Strategy
    
    Rules:
    1. Wait until 10:00 AM for volatility to settle
    2. Identify high and low of first 30-45 minutes (9:15 - 10:00)
    3. Breakout above ORB high → Buy CE
    4. Breakout below ORB low → Buy PE  
    5. Volume confirmation required on breakout
    6. SL = Below breakout candle low (CE) / Above high (PE) OR 50% of premium
    7. Target = 1:2 to 1:3 R:R, scale out 50% at 1:2, trail rest
    """
    
    def __init__(self):
        self.name = "ORB_AnishThakur"
        self.orb_high: Optional[float] = None
        self.orb_low: Optional[float] = None
        self.orb_set: bool = False
        self.breakout_done: bool = False
        self.current_date: Optional[date] = None
        self.morning_candles: List[MarketData] = []
        self.cooldown = 0
        
    def update(self, data: MarketData) -> Optional[TradeSignal]:
        current_date = data.timestamp.date()
        current_time = data.timestamp.time()
        
        # Reset for new day
        if self.current_date != current_date:
            self.current_date = current_date
            self.orb_high = None
            self.orb_low = None
            self.orb_set = False
            self.breakout_done = False
            self.morning_candles = []
            self.cooldown = 0
            
        if self.cooldown > 0:
            self.cooldown -= 1
            return None
            
        # Collect candles for opening range (9:15 - 10:00)
        if time(9, 15) <= current_time < time(10, 0):
            self.morning_candles.append(data)
            return None
            
        # Set ORB at 10:00
        if current_time >= time(10, 0) and not self.orb_set and self.morning_candles:
            self.orb_high = max(c.high for c in self.morning_candles)
            self.orb_low = min(c.low for c in self.morning_candles)
            self.orb_set = True
            return None
            
        # Check for breakout after 10:00
        if self.orb_set and not self.breakout_done and current_time <= time(14, 30):
            # Volume confirmation
            volume_ok = not data.volume_ratio or data.volume_ratio > 1.0
            
            # Breakout above ORB high → Buy CE
            if data.close > self.orb_high and volume_ok:
                entry = data.close
                sl = data.low - 10
                risk = entry - sl
                target = entry + (risk * 2.5)  # 1:2.5 R:R
                
                signal = TradeSignal(
                    strategy_name=self.name,
                    timestamp=data.timestamp,
                    option_type=OptionType.CALL,
                    entry_price=entry,
                    stop_loss=sl,
                    target=target,
                    confidence=0.72,
                    reasoning=f"ORB breakout above {self.orb_high:.2f}",
                    risk_reward=2.5,
                    metadata={'orb_high': self.orb_high, 'orb_low': self.orb_low}
                )
                
                self.breakout_done = True
                self.cooldown = 5
                return signal
                
            # Breakout below ORB low → Buy PE
            if data.close < self.orb_low and volume_ok:
                entry = data.close
                sl = data.high + 10
                risk = sl - entry
                target = entry - (risk * 2.5)
                
                signal = TradeSignal(
                    strategy_name=self.name,
                    timestamp=data.timestamp,
                    option_type=OptionType.PUT,
                    entry_price=entry,
                    stop_loss=sl,
                    target=target,
                    confidence=0.75,
                    reasoning=f"ORB breakdown below {self.orb_low:.2f}",
                    risk_reward=2.5,
                    metadata={'orb_high': self.orb_high, 'orb_low': self.orb_low}
                )
                
                self.breakout_done = True
                self.cooldown = 5
                return signal
                
        return None
    
    def reset_daily(self):
        self.orb_high = None
        self.orb_low = None
        self.orb_set = False
        self.breakout_done = False
        self.morning_candles = []
        self.cooldown = 0


# ==================== STRATEGY 5: ANISH SINGH THAKUR - BULL/BEAR TRAP ====================

class BullBearTrap:
    """
    Anish Singh Thakur's Bull Trap / Bear Trap Strategy
    
    Rules:
    1. Use EMA (9, 20, or 50) to determine trend
    2. Bull Trap: Price breaks above resistance but fails, closes back below → Buy PE
    3. Bear Trap: Price breaks below support but reverses, closes back above → Buy CE
    4. ADX > 25 = strong trend (take breakout trades)
    5. ADX < 20 = range-bound (avoid breakout, look for traps)
    6. SL = Just beyond the trap level (false breakout high/low)
    """
    
    def __init__(self):
        self.name = "BullBearTrap_AnishThakur"
        self.history: List[MarketData] = []
        self.recent_highs: List[float] = []
        self.recent_lows: List[float] = []
        self.cooldown = 0
        
    def update(self, data: MarketData) -> Optional[TradeSignal]:
        self.history.append(data)
        if len(self.history) > 50:
            self.history.pop(0)
            
        self.recent_highs.append(data.high)
        self.recent_lows.append(data.low)
        if len(self.recent_highs) > 20:
            self.recent_highs.pop(0)
            self.recent_lows.pop(0)
            
        if self.cooldown > 0:
            self.cooldown -= 1
            return None
            
        if len(self.history) < 10 or not all([data.ema_9, data.ema_20]):
            return None
            
        # ADX filter (if available)
        adx_ok = data.adx is None or data.adx < 25  # Look for traps in low ADX
        
        # Calculate recent resistance and support
        if len(self.recent_highs) < 10:
            return None
            
        resistance = max(self.recent_highs[-10:-1])  # Exclude current candle
        support = min(self.recent_lows[-10:-1])
        
        prev_candle = self.history[-2] if len(self.history) >= 2 else None
        if not prev_candle:
            return None
            
        # BULL TRAP Detection
        # Previous candle broke above resistance, current candle closes back below
        if prev_candle.high > resistance and prev_candle.close > resistance:
            if data.close < resistance and data.close < data.open:  # Red candle closing below
                entry = data.close
                sl = prev_candle.high + 10
                risk = sl - entry
                target = entry - (risk * 2)
                
                signal = TradeSignal(
                    strategy_name=self.name,
                    timestamp=data.timestamp,
                    option_type=OptionType.PUT,
                    entry_price=entry,
                    stop_loss=sl,
                    target=target,
                    confidence=0.78,
                    reasoning=f"Bull Trap at {resistance:.2f} - false breakout",
                    risk_reward=2.0,
                    metadata={'resistance': resistance, 'trap_high': prev_candle.high}
                )
                
                self.cooldown = 5
                return signal
                
        # BEAR TRAP Detection
        # Previous candle broke below support, current candle closes back above
        if prev_candle.low < support and prev_candle.close < support:
            if data.close > support and data.close > data.open:  # Green candle closing above
                entry = data.close
                sl = prev_candle.low - 10
                risk = entry - sl
                target = entry + (risk * 2)
                
                signal = TradeSignal(
                    strategy_name=self.name,
                    timestamp=data.timestamp,
                    option_type=OptionType.CALL,
                    entry_price=entry,
                    stop_loss=sl,
                    target=target,
                    confidence=0.75,
                    reasoning=f"Bear Trap at {support:.2f} - false breakdown",
                    risk_reward=2.0,
                    metadata={'support': support, 'trap_low': prev_candle.low}
                )
                
                self.cooldown = 5
                return signal
                
        return None
    
    def reset_daily(self):
        self.cooldown = 0


# ==================== ORCHESTRATOR ====================

class IndianTraderOrchestrator:
    """
    Orchestrator that combines all Indian trader strategies.
    """
    
    def __init__(self, config: IndianTraderConfig = None):
        self.config = config or IndianTraderConfig()
        
        # Initialize strategies
        self.strategies = []
        
        if self.config.enable_5ema_reversal:
            self.strategies.append(FiveEMAReversal())
            
        if self.config.enable_big_bar:
            self.strategies.append(BigBarStrategy())
            
        if self.config.enable_ema_crossover:
            self.strategies.append(EMACrossover920())
            
        if self.config.enable_orb:
            self.strategies.append(OpeningRangeBreakout())
            
        if self.config.enable_bull_bear_trap:
            self.strategies.append(BullBearTrap())
            
        # State
        self.current_position: Optional[Dict] = None
        self.trade_history: List[TradeResult] = []
        self.daily_pnl: float = 0.0
        self.daily_trades: int = 0
        self.current_date: Optional[date] = None
        
    def reset_daily(self):
        self.daily_pnl = 0.0
        self.daily_trades = 0
        for strategy in self.strategies:
            strategy.reset_daily()
            
    def process_candle(self, data: MarketData) -> Optional[TradeSignal]:
        current_time = data.timestamp.time()
        current_date = data.timestamp.date()
        
        # Reset for new day
        if self.current_date != current_date:
            self.current_date = current_date
            self.reset_daily()
            
        # Check trading hours
        if not (self.config.trading_start <= current_time <= self.config.trading_end):
            return None
            
        # Check daily limits
        if self.daily_trades >= self.config.max_trades_per_day:
            return None
            
        max_loss = self.config.initial_capital * self.config.max_daily_loss_pct
        if self.daily_pnl <= -max_loss:
            return None
            
        max_profit = self.config.initial_capital * self.config.max_daily_profit_pct
        if self.daily_pnl >= max_profit:
            return None
            
        # If we have a position, check for exit
        if self.current_position:
            return self._check_exit(data)
            
        # Collect signals from all strategies
        signals: List[TradeSignal] = []
        for strategy in self.strategies:
            signal = strategy.update(data)
            if signal:
                signals.append(signal)
                
        # Select best signal (highest confidence)
        if signals:
            best_signal = max(signals, key=lambda s: s.confidence * s.risk_reward)
            
            # Calculate position size
            risk = abs(best_signal.entry_price - best_signal.stop_loss)
            max_risk_amount = self.config.initial_capital * self.config.max_risk_per_trade_pct
            risk_per_lot = risk * self.config.lot_size
            lots = int(max_risk_amount / risk_per_lot) if risk_per_lot > 0 else self.config.min_lots
            lots = max(self.config.min_lots, min(lots, self.config.max_lots))
            
            # Store position
            self.current_position = {
                'entry_time': data.timestamp,
                'option_type': best_signal.option_type,
                'entry': best_signal.entry_price,
                'sl': best_signal.stop_loss,
                'target': best_signal.target,
                'lots': lots,
                'strategy': best_signal.strategy_name,
            }
            
            return best_signal
            
        return None
        
    def _check_exit(self, data: MarketData) -> Optional[TradeSignal]:
        if not self.current_position:
            return None
            
        pos = self.current_position
        entry = pos['entry']
        sl = pos['sl']
        target = pos['target']
        option_type = pos['option_type']
        
        exit_trade = False
        exit_reason = ""
        exit_price = data.close
        
        current_time = data.timestamp.time()
        
        if option_type == OptionType.CALL:
            if data.low <= sl:
                exit_trade = True
                exit_reason = "Stop Loss"
                exit_price = sl
            elif data.high >= target:
                exit_trade = True
                exit_reason = "Target"
                exit_price = target
        else:
            if data.high >= sl:
                exit_trade = True
                exit_reason = "Stop Loss"
                exit_price = sl
            elif data.low <= target:
                exit_trade = True
                exit_reason = "Target"
                exit_price = target
                
        if current_time >= self.config.force_exit:
            exit_trade = True
            exit_reason = "EOD Exit"
            
        if exit_trade:
            if option_type == OptionType.CALL:
                pnl_points = exit_price - entry
            else:
                pnl_points = entry - exit_price
                
            pnl_rupees = pnl_points * pos['lots'] * self.config.lot_size
            
            result = TradeResult(
                strategy=pos['strategy'],
                entry_time=pos['entry_time'],
                exit_time=data.timestamp,
                option_type=option_type,
                entry_price=entry,
                exit_price=exit_price,
                stop_loss=sl,
                target=target,
                lots=pos['lots'],
                pnl_points=pnl_points,
                pnl_rupees=pnl_rupees,
                exit_reason=exit_reason,
            )
            
            self.trade_history.append(result)
            self.daily_pnl += pnl_rupees
            self.daily_trades += 1
            self.current_position = None
            
            # Return an exit signal for logging
            return TradeSignal(
                strategy_name=pos['strategy'],
                timestamp=data.timestamp,
                option_type=option_type,
                entry_price=exit_price,
                stop_loss=0,
                target=0,
                confidence=1.0,
                reasoning=f"EXIT: {exit_reason}, P&L: ₹{pnl_rupees:,.2f}",
                metadata={'exit': True, 'pnl': pnl_rupees, 'reason': exit_reason}
            )
            
        return None
        
    def get_statistics(self) -> Dict:
        if not self.trade_history:
            return {"error": "No trades"}
            
        trades = self.trade_history
        winners = [t for t in trades if t.pnl_rupees > 0]
        losers = [t for t in trades if t.pnl_rupees < 0]
        
        total_pnl = sum(t.pnl_rupees for t in trades)
        gross_profit = sum(t.pnl_rupees for t in winners) if winners else 0
        gross_loss = abs(sum(t.pnl_rupees for t in losers)) if losers else 1
        
        # By strategy
        strategy_pnl = {}
        for t in trades:
            if t.strategy not in strategy_pnl:
                strategy_pnl[t.strategy] = {'trades': 0, 'pnl': 0, 'wins': 0}
            strategy_pnl[t.strategy]['trades'] += 1
            strategy_pnl[t.strategy]['pnl'] += t.pnl_rupees
            if t.pnl_rupees > 0:
                strategy_pnl[t.strategy]['wins'] += 1
        
        call_trades = [t for t in trades if t.option_type == OptionType.CALL]
        put_trades = [t for t in trades if t.option_type == OptionType.PUT]
        
        return {
            "total_trades": len(trades),
            "winners": len(winners),
            "losers": len(losers),
            "win_rate": len(winners) / len(trades) * 100 if trades else 0,
            "profit_factor": gross_profit / gross_loss if gross_loss > 0 else float('inf'),
            "total_pnl": total_pnl,
            "avg_win": gross_profit / len(winners) if winners else 0,
            "avg_loss": sum(t.pnl_rupees for t in losers) / len(losers) if losers else 0,
            "call_trades": len(call_trades),
            "call_pnl": sum(t.pnl_rupees for t in call_trades),
            "put_trades": len(put_trades),
            "put_pnl": sum(t.pnl_rupees for t in put_trades),
            "max_win": max(t.pnl_rupees for t in trades) if trades else 0,
            "max_loss": min(t.pnl_rupees for t in trades) if trades else 0,
            "strategy_breakdown": strategy_pnl,
        }


if __name__ == "__main__":
    print("=" * 60)
    print("INDIAN TRADER STRATEGIES FRAMEWORK")
    print("=" * 60)
    
    config = IndianTraderConfig()
    orchestrator = IndianTraderOrchestrator(config)
    
    print(f"\nCapital: ₹{config.initial_capital:,.0f}")
    print(f"Trading: {config.trading_start} - {config.trading_end}")
    print(f"\nActive Strategies:")
    for s in orchestrator.strategies:
        print(f"  - {s.name}")
