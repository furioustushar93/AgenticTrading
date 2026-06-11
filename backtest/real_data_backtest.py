"""
Complete Real Data Backtest Engine

Includes ALL winning strategies:
1. 9/20 EMA Crossover (Stockburner)
2. Order Block Detection
3. Resistance Rejection / Support Bounce
4. Fair Value Gap (FVG)
5. Break of Structure (BOS)
6. Double Top/Bottom Patterns
7. Head & Shoulders
8. Triangle Breakouts
9. CPR-based setups

Uses real NIFTY/BANKNIFTY data from yfinance.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta, time, date
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    print("yfinance not installed. Run: pip install yfinance")

try:
    from tvDatafeed import TvDatafeed, Interval
    TV_AVAILABLE = True
except ImportError:
    try:
        from tvdatafeed import TvDatafeed, Interval
        TV_AVAILABLE = True
    except ImportError:
        TV_AVAILABLE = False

# Import real options data
try:
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from data.real_options_data import RealOptionsData
    REAL_OPTIONS_AVAILABLE = True
except ImportError:
    REAL_OPTIONS_AVAILABLE = False


class SignalType(Enum):
    """Types of trading signals"""
    # EMA Strategies
    EMA_CROSSOVER_LONG = "ema_crossover_long"
    EMA_CROSSOVER_SHORT = "ema_crossover_short"
    
    # Order Block / Smart Money
    ORDER_BLOCK_LONG = "order_block_long"
    ORDER_BLOCK_SHORT = "order_block_short"
    
    # Support/Resistance
    RESISTANCE_REJECTION = "resistance_rejection"
    SUPPORT_BOUNCE = "support_bounce"
    
    # Fair Value Gap
    FVG_LONG = "fvg_long"
    FVG_SHORT = "fvg_short"
    
    # Break of Structure
    BOS_LONG = "bos_long"
    BOS_SHORT = "bos_short"
    
    # Chart Patterns
    DOUBLE_BOTTOM = "double_bottom"
    DOUBLE_TOP = "double_top"
    HEAD_SHOULDERS_SHORT = "head_shoulders_short"
    INV_HEAD_SHOULDERS_LONG = "inv_head_shoulders_long"
    TRIANGLE_BREAKOUT_LONG = "triangle_breakout_long"
    TRIANGLE_BREAKOUT_SHORT = "triangle_breakout_short"
    
    # CPR Strategies
    CPR_BOUNCE_LONG = "cpr_bounce_long"
    CPR_BOUNCE_SHORT = "cpr_bounce_short"
    
    # NEW: VWAP Strategies
    VWAP_BOUNCE_LONG = "vwap_bounce_long"
    VWAP_BOUNCE_SHORT = "vwap_bounce_short"
    VWAP_BREAKOUT_LONG = "vwap_breakout_long"
    VWAP_BREAKOUT_SHORT = "vwap_breakout_short"
    
    # NEW: Opening Range Breakout (ORB)
    ORB_LONG = "orb_long"
    ORB_SHORT = "orb_short"
    
    # NEW: Momentum Strategies
    MOMENTUM_BURST_LONG = "momentum_burst_long"
    MOMENTUM_BURST_SHORT = "momentum_burst_short"
    
    # NEW: RSI Divergence
    RSI_OVERSOLD_LONG = "rsi_oversold_long"
    RSI_OVERBOUGHT_SHORT = "rsi_overbought_short"
    
    # NEW: Scalping Strategies
    SCALP_PULLBACK_LONG = "scalp_pullback_long"
    SCALP_PULLBACK_SHORT = "scalp_pullback_short"
    
    # NEW: Candle Pattern Strategies
    ENGULFING_LONG = "engulfing_long"
    ENGULFING_SHORT = "engulfing_short"
    PINBAR_LONG = "pinbar_long"
    PINBAR_SHORT = "pinbar_short"
    
    # NEW: Range Breakout
    RANGE_BREAKOUT_LONG = "range_breakout_long"
    RANGE_BREAKOUT_SHORT = "range_breakout_short"


@dataclass
class Signal:
    """Trading signal with confidence and metadata"""
    signal_type: SignalType
    direction: str  # "long" or "short"
    confidence: float  # 0-1
    price: float
    timestamp: datetime
    stop_loss: float
    take_profit: float
    metadata: Dict = field(default_factory=dict)


@dataclass
class OptionContract:
    """Option contract details"""
    strike: float
    option_type: str  # "CE" or "PE"
    premium: float
    delta: float
    theta: float
    vega: float
    iv: float
    lot_size: int = 50  # Nifty lot size


@dataclass
class Trade:
    """Trade record"""
    entry_time: datetime
    exit_time: Optional[datetime]
    signal_type: SignalType
    direction: str
    entry_price: float
    exit_price: float
    stop_loss: float
    take_profit: float
    pnl_points: float
    pnl_rupees: float
    exit_reason: str
    confidence: float
    # Option-specific fields
    option_type: str = "CE"  # CE or PE
    strike: float = 0
    entry_premium: float = 0
    exit_premium: float = 0
    lots: int = 1


class OptionsPricingEngine:
    """
    Simplified options pricing for backtesting.
    Uses approximations for speed while maintaining realistic behavior.
    """
    
    LOT_SIZE = 50  # Nifty lot size
    
    @staticmethod
    def get_atm_strike(spot: float, step: int = 50) -> float:
        """Get ATM strike price (rounded to nearest step)"""
        return round(spot / step) * step
    
    @staticmethod
    def estimate_premium(
        spot: float,
        strike: float,
        option_type: str,  # "CE" or "PE"
        dte: float = 0.02,  # Days to expiry as fraction of year (intraday ~0.02)
        iv: float = 15.0,  # Implied volatility %
    ) -> float:
        """
        Estimate option premium using simplified Black-Scholes approximation.
        For intraday trading on weekly expiry:
        - ATM Nifty options typically trade at ₹100-200 premium
        - Premium gives good leverage (50x qty per lot)
        """
        import math
        
        # Intrinsic value
        if option_type == "CE":
            intrinsic = max(0, spot - strike)
        else:  # PE
            intrinsic = max(0, strike - spot)
            
        # Time value approximation for intraday
        # ATM weekly options: premium ≈ spot * IV/100 * sqrt(DTE) * 0.4
        # For Nifty at 24000, IV 15%, 1 day to expiry:
        # Premium ≈ 24000 * 0.15 * sqrt(1/365) * 0.4 ≈ 75
        
        time_value = spot * (iv / 100) * math.sqrt(max(dte, 0.003)) * 0.4
        
        # Adjust time value based on moneyness
        moneyness = abs(spot - strike) / spot
        if moneyness > 0.01:  # OTM
            time_value *= max(0.3, 1 - moneyness * 10)
            
        # Realistic premium range for Nifty ATM options
        premium = intrinsic + time_value
        premium = max(premium, 30)  # Minimum ₹30 premium for ATM
        premium = min(premium, spot * 0.02)  # Max 2% of spot
        
        return round(premium, 2)
    
    @staticmethod
    def estimate_delta(
        spot: float,
        strike: float,
        option_type: str,
    ) -> float:
        """Estimate option delta"""
        moneyness = (spot - strike) / spot
        
        if option_type == "CE":
            if moneyness > 0.02:  # ITM
                return 0.7 + min(moneyness * 5, 0.25)
            elif moneyness < -0.02:  # OTM
                return 0.3 - min(abs(moneyness) * 5, 0.25)
            else:  # ATM
                return 0.5
        else:  # PE
            if moneyness < -0.02:  # ITM
                return -0.7 - min(abs(moneyness) * 5, 0.25)
            elif moneyness > 0.02:  # OTM
                return -0.3 + min(moneyness * 5, 0.25)
            else:  # ATM
                return -0.5
    
    @staticmethod
    def calculate_option_pnl(
        entry_spot: float,
        exit_spot: float,
        strike: float,
        option_type: str,
        entry_premium: float,
        lots: int = 1,
        holding_minutes: int = 30,
        entry_iv: float = 15.0,
    ) -> Tuple[float, float]:
        """
        Calculate option P&L based on spot movement.
        
        Options provide LEVERAGE:
        - ATM option with delta 0.5 moves ₹0.50 for every ₹1 spot move
        - But the premium is much smaller than spot, so % returns are amplified
        - Example: Spot at 24000, ATM CE premium = ₹150
        - If spot moves +100 points, premium moves ~₹50 (delta 0.5)
        - That's 33% return on the option vs 0.4% on spot!
        
        Returns: (exit_premium, pnl_rupees)
        """
        spot_change = exit_spot - entry_spot
        spot_change_pct = spot_change / entry_spot * 100
        
        # Delta P&L (main driver)
        delta = OptionsPricingEngine.estimate_delta(entry_spot, strike, option_type)
        delta_pnl = abs(delta) * spot_change  # Always positive for correct direction
        
        # Adjust sign based on option type and spot direction
        if option_type == "CE":
            delta_pnl = delta * spot_change  # Positive delta for calls
        else:  # PE
            delta_pnl = delta * spot_change  # Negative delta for puts (so negative spot = positive pnl)
            
        # Gamma effect - delta increases as option goes ITM
        if abs(spot_change) > 20:
            gamma_boost = abs(spot_change - 20) * 0.01  # Extra delta per point beyond 20
            if (option_type == "CE" and spot_change > 0) or (option_type == "PE" and spot_change < 0):
                delta_pnl += gamma_boost * abs(spot_change)
                
        # Time decay (theta) - minimal for short holding periods
        # ATM options lose about ₹2-5 per hour in theta
        theta_decay = min(entry_premium * 0.02, 3.0) * (holding_minutes / 60)
        
        # IV change impact
        # Big moves increase IV (VIX spike), which helps option buyers
        spot_move_pct = abs(spot_change) / entry_spot * 100
        if spot_move_pct > 0.3:
            # IV increases on big moves, helping long option positions
            vega_impact = entry_premium * spot_move_pct * 0.15
        else:
            vega_impact = 0
            
        # Calculate new premium
        exit_premium = entry_premium + delta_pnl - theta_decay + vega_impact
        exit_premium = max(exit_premium, 0.5)  # Minimum ₹0.50
        
        # P&L per lot (Nifty lot = 50 qty)
        premium_change = exit_premium - entry_premium
        pnl_per_lot = premium_change * OptionsPricingEngine.LOT_SIZE
        total_pnl = pnl_per_lot * lots
        
        return round(exit_premium, 2), round(total_pnl, 2)
    
    @staticmethod
    def get_option_for_signal(
        spot: float,
        direction: str,
        iv: float = 15.0,
    ) -> OptionContract:
        """
        Get the appropriate option contract for a trading signal.
        
        For aggressive trading:
        - Long signal -> Buy ATM CE
        - Short signal -> Buy ATM PE
        """
        strike = OptionsPricingEngine.get_atm_strike(spot)
        
        if direction == "long":
            option_type = "CE"
        else:
            option_type = "PE"
            
        premium = OptionsPricingEngine.estimate_premium(
            spot, strike, option_type, dte=0.02, iv=iv  # ~0.5 days for intraday
        )
        
        delta = OptionsPricingEngine.estimate_delta(spot, strike, option_type)
        
        # Theta for ATM intraday option (roughly 0.5-1% of premium per hour)
        theta = -premium * 0.01
        
        # Vega (sensitivity to IV change)
        vega = premium * 0.05
        
        return OptionContract(
            strike=strike,
            option_type=option_type,
            premium=premium,
            delta=delta,
            theta=theta,
            vega=vega,
            iv=iv,
        )


@dataclass
class HybridSignal:
    """Combined signal from multiple strategies"""
    direction: str
    hybrid_score: float  # 0-100
    confidence: float
    signals: List[Signal]
    volume_confirmation: bool
    momentum_score: float
    price: float
    timestamp: datetime
    stop_loss: float
    take_profit: float


class TechnicalAnalyzer:
    """
    Technical analysis engine for detecting all patterns and signals.
    Enhanced with volume analysis and momentum indicators.
    """
    
    def __init__(self, lookback: int = 100):
        self.lookback = lookback
        
        # Price history
        self.candles: deque = deque(maxlen=lookback)
        self.closes: List[float] = []
        self.highs: List[float] = []
        self.lows: List[float] = []
        self.volumes: List[float] = []
        
        # EMA state
        self.ema_9: Optional[float] = None
        self.ema_20: Optional[float] = None
        self.ema_9_prev: Optional[float] = None
        self.ema_20_prev: Optional[float] = None
        
        # EMA history for slope calculation (45-degree incline)
        self.ema_9_history: List[float] = []
        self.ema_20_history: List[float] = []
        
        # Volume analysis
        self.avg_volume: float = 0
        self.volume_ema: float = 0
        
        # RSI for momentum
        self.rsi: float = 50
        self.rsi_history: List[float] = []
        
        # VWAP
        self.vwap: float = 0
        self.vwap_cumulative_vol: float = 0
        self.vwap_cumulative_pv: float = 0
        
        # Swing points for structure
        self.swing_highs: List[Tuple[int, float]] = []
        self.swing_lows: List[Tuple[int, float]] = []
        
        # Order blocks
        self.bullish_obs: List[Dict] = []
        self.bearish_obs: List[Dict] = []
        
        # Fair Value Gaps
        self.fvgs: List[Dict] = []
        
        # Support/Resistance levels
        self.support_levels: List[float] = []
        self.resistance_levels: List[float] = []
        
        # CPR levels
        self.pivot: float = 0
        self.tc: float = 0  # Top Central
        self.bc: float = 0  # Bottom Central
        
        # Day tracking for VWAP reset
        self.current_day: Optional[date] = None
        
        # Opening Range Breakout (ORB) - first 15-30 mins
        self.orb_high: float = 0
        self.orb_low: float = 0
        self.orb_set: bool = False
        self.orb_candle_count: int = 0
        
        # Intraday range tracking
        self.day_high: float = 0
        self.day_low: float = 0
        
        # Momentum tracking
        self.momentum_values: List[float] = []
        
        # Previous candles for pattern detection
        self.prev_candle: Optional[Dict] = None
        self.prev_prev_candle: Optional[Dict] = None
        
    def update(self, candle: Dict) -> List[Signal]:
        """
        Update with new candle and return any signals.
        
        candle: {timestamp, open, high, low, close, volume}
        """
        self.candles.append(candle)
        self.closes.append(candle['close'])
        self.highs.append(candle['high'])
        self.lows.append(candle['low'])
        self.volumes.append(candle.get('volume', 0))
        
        # Keep lists bounded
        if len(self.closes) > self.lookback:
            self.closes = self.closes[-self.lookback:]
            self.highs = self.highs[-self.lookback:]
            self.lows = self.lows[-self.lookback:]
            self.volumes = self.volumes[-self.lookback:]
            
        signals = []
        
        if len(self.closes) < 20:
            return signals
            
        close = candle['close']
        high = candle['high']
        low = candle['low']
        volume = candle.get('volume', 0)
        timestamp = candle['timestamp']
        
        # Reset daily values on new day
        candle_date = timestamp.date() if hasattr(timestamp, 'date') else timestamp
        candle_time = timestamp.time() if hasattr(timestamp, 'time') else None
        
        if self.current_day != candle_date:
            self.current_day = candle_date
            self.vwap_cumulative_vol = 0
            self.vwap_cumulative_pv = 0
            # Reset ORB
            self.orb_high = 0
            self.orb_low = 0
            self.orb_set = False
            self.orb_candle_count = 0
            # Reset daily range
            self.day_high = high
            self.day_low = low
        else:
            # Update daily range
            self.day_high = max(self.day_high, high)
            self.day_low = min(self.day_low, low)
            
        # Track ORB (first 6 candles = 30 mins on 5m chart)
        if not self.orb_set and candle_time:
            self.orb_candle_count += 1
            if self.orb_candle_count <= 6:
                self.orb_high = max(self.orb_high, high) if self.orb_high else high
                self.orb_low = min(self.orb_low, low) if self.orb_low else low
            else:
                self.orb_set = True
            
        # Update volume analysis
        self._update_volume_analysis(volume)
        
        # Update RSI
        self._update_rsi(close)
        
        # Update VWAP
        self._update_vwap(close, high, low, volume)
        
        # Update EMAs
        ema_signal = self._update_ema_and_check(close, timestamp)
        if ema_signal:
            signals.append(ema_signal)
            
        # Update swing points
        self._update_swing_points()
        
        # Update CPR (daily)
        if len(self.closes) >= 2:
            self._update_cpr()
            
        # Check Order Blocks
        ob_signal = self._check_order_blocks(close, timestamp)
        if ob_signal:
            signals.append(ob_signal)
            
        # Check Support/Resistance
        sr_signal = self._check_support_resistance(close, high, low, timestamp)
        if sr_signal:
            signals.append(sr_signal)
            
        # Check FVG
        fvg_signal = self._check_fvg(close, timestamp)
        if fvg_signal:
            signals.append(fvg_signal)
            
        # Check Break of Structure
        bos_signal = self._check_bos(close, timestamp)
        if bos_signal:
            signals.append(bos_signal)
            
        # Check Patterns
        pattern_signals = self._check_patterns(close, timestamp)
        signals.extend(pattern_signals)
        
        # Check CPR setups
        cpr_signal = self._check_cpr(close, timestamp)
        if cpr_signal:
            signals.append(cpr_signal)
            
        # NEW STRATEGIES
        
        # Check VWAP strategies
        vwap_signals = self._check_vwap_strategies(close, high, low, timestamp)
        signals.extend(vwap_signals)
        
        # Check Opening Range Breakout
        orb_signal = self._check_orb(close, high, low, timestamp)
        if orb_signal:
            signals.append(orb_signal)
            
        # Check Momentum Burst
        momentum_signal = self._check_momentum_burst(close, timestamp)
        if momentum_signal:
            signals.append(momentum_signal)
            
        # Check RSI extremes
        rsi_signal = self._check_rsi_extremes(close, timestamp)
        if rsi_signal:
            signals.append(rsi_signal)
            
        # Check Scalp Pullback
        scalp_signal = self._check_scalp_pullback(close, timestamp)
        if scalp_signal:
            signals.append(scalp_signal)
            
        # Check Candlestick Patterns
        candle_signals = self._check_candle_patterns(candle, timestamp)
        signals.extend(candle_signals)
        
        # Check Range Breakout
        range_signal = self._check_range_breakout(close, high, low, timestamp)
        if range_signal:
            signals.append(range_signal)
            
        # Store previous candles for pattern detection
        self.prev_prev_candle = self.prev_candle
        self.prev_candle = candle
            
        return signals
        
    def _update_ema_and_check(self, close: float, timestamp: datetime) -> Optional[Signal]:
        """Update EMAs and check for crossover with 45-degree incline filter"""
        self.ema_9_prev = self.ema_9
        self.ema_20_prev = self.ema_20
        
        mult_9 = 2 / (9 + 1)
        mult_20 = 2 / (20 + 1)
        
        if self.ema_9 is None:
            self.ema_9 = close
            self.ema_20 = close
        else:
            self.ema_9 = (close - self.ema_9) * mult_9 + self.ema_9
            self.ema_20 = (close - self.ema_20) * mult_20 + self.ema_20
            
        # Store EMA history for slope calculation
        self.ema_9_history.append(self.ema_9)
        self.ema_20_history.append(self.ema_20)
        
        # Keep history bounded
        if len(self.ema_9_history) > 10:
            self.ema_9_history = self.ema_9_history[-10:]
            self.ema_20_history = self.ema_20_history[-10:]
            
        # Check crossover
        if self.ema_9_prev is not None and self.ema_20_prev is not None:
            # Calculate EMA slope (45-degree incline check)
            ema_slope = self._calculate_ema_slope()
            
            # For 45-degree incline on Nifty:
            # - Nifty moves ~50-200 points on a trending day
            # - On a 5-candle lookback, a strong move = 0.05-0.15% per candle
            # - Threshold: 0.03 = ~25-30 degree, 0.05 = ~35-40 degree, 0.08 = ~45+ degree
            min_slope_threshold = 0.03  # Minimum slope for any signal
            strong_trend_threshold = 0.05  # Strong trend (~40-45 degrees)
            
            is_valid_trend = abs(ema_slope) >= min_slope_threshold
            is_strong_trend = abs(ema_slope) >= strong_trend_threshold
            
            # Bullish crossover with incline check
            if self.ema_9_prev <= self.ema_20_prev and self.ema_9 > self.ema_20:
                # For bullish, we want positive or flat-to-positive slope
                # Allow crossover if EMA is at least not declining sharply
                if ema_slope >= -0.02:  # Not in strong downtrend
                    atr = self._calculate_atr()
                    # Confidence based on slope strength
                    if is_strong_trend and ema_slope > 0:
                        confidence = 0.80  # Strong 45° uptrend
                    elif is_valid_trend and ema_slope > 0:
                        confidence = 0.72  # Moderate uptrend
                    else:
                        confidence = 0.65  # Weak but valid crossover
                        
                    return Signal(
                        signal_type=SignalType.EMA_CROSSOVER_LONG,
                        direction="long",
                        confidence=confidence,
                        price=close,
                        timestamp=timestamp,
                        stop_loss=close - atr * 1.5,
                        take_profit=close + atr * 2.0,
                        metadata={
                            "ema_9": self.ema_9, 
                            "ema_20": self.ema_20,
                            "ema_slope": round(ema_slope, 4),
                            "slope_degrees": round(self._slope_to_degrees(ema_slope), 1),
                            "strong_45_trend": is_strong_trend and ema_slope > 0
                        }
                    )
                
            # Bearish crossover with decline check
            elif self.ema_9_prev >= self.ema_20_prev and self.ema_9 < self.ema_20:
                # For bearish, we want negative or flat-to-negative slope
                if ema_slope <= 0.02:  # Not in strong uptrend
                    atr = self._calculate_atr()
                    # Confidence based on slope strength
                    if is_strong_trend and ema_slope < 0:
                        confidence = 0.80  # Strong 45° downtrend
                    elif is_valid_trend and ema_slope < 0:
                        confidence = 0.72  # Moderate downtrend
                    else:
                        confidence = 0.65  # Weak but valid crossover
                        
                    return Signal(
                        signal_type=SignalType.EMA_CROSSOVER_SHORT,
                        direction="short",
                        confidence=confidence,
                        price=close,
                        timestamp=timestamp,
                        stop_loss=close + atr * 1.5,
                        take_profit=close - atr * 2.0,
                        metadata={
                            "ema_9": self.ema_9, 
                            "ema_20": self.ema_20,
                            "ema_slope": round(ema_slope, 4),
                            "slope_degrees": round(self._slope_to_degrees(ema_slope), 1),
                            "strong_45_trend": is_strong_trend and ema_slope < 0
                        }
                    )
                
        return None
        
    def _calculate_ema_slope(self, lookback: int = 5) -> float:
        """
        Calculate the slope of the 20 EMA over the last N candles.
        
        Returns a normalized slope value:
        - Positive = upward trend
        - Negative = downward trend
        - ~0.15 corresponds to roughly 45 degrees when normalized
        
        The slope is calculated as: (EMA_now - EMA_N_ago) / EMA_N_ago * 100
        This gives us a percentage change which we can relate to angle.
        """
        if len(self.ema_20_history) < lookback:
            return 0.0
            
        ema_now = self.ema_20_history[-1]
        ema_past = self.ema_20_history[-lookback]
        
        if ema_past == 0:
            return 0.0
            
        # Percentage change over lookback period
        pct_change = (ema_now - ema_past) / ema_past * 100
        
        # Normalize: divide by lookback to get per-candle change
        # Then scale so that ~0.15 ≈ 45 degrees
        normalized_slope = pct_change / lookback
        
        return normalized_slope
        
    def _slope_to_degrees(self, slope: float) -> float:
        """
        Convert normalized slope to approximate degrees.
        
        For visualization purposes:
        - slope of 0.15 ≈ 45 degrees
        - slope of 0.30 ≈ 60 degrees
        - slope of 0.05 ≈ 20 degrees
        """
        import math
        # Scale factor: 0.15 normalized slope = 45 degrees
        angle_radians = math.atan(slope * 300)  # 300 is scaling factor
        return math.degrees(angle_radians)
        
    def _update_volume_analysis(self, volume: float):
        """Update volume indicators"""
        if len(self.volumes) < 2:
            self.avg_volume = volume
            self.volume_ema = volume
            return
            
        # Calculate average volume (20 period)
        lookback = min(20, len(self.volumes))
        self.avg_volume = sum(self.volumes[-lookback:]) / lookback
        
        # Volume EMA (faster, 10 period)
        mult = 2 / (10 + 1)
        self.volume_ema = (volume - self.volume_ema) * mult + self.volume_ema
        
    def _update_rsi(self, close: float, period: int = 14):
        """Update RSI indicator"""
        if len(self.closes) < 2:
            return
            
        # Calculate price change
        change = close - self.closes[-2]
        
        gains = []
        losses = []
        
        lookback = min(period, len(self.closes) - 1)
        for i in range(-lookback, 0):
            diff = self.closes[i] - self.closes[i-1]
            if diff > 0:
                gains.append(diff)
                losses.append(0)
            else:
                gains.append(0)
                losses.append(abs(diff))
                
        avg_gain = sum(gains) / len(gains) if gains else 0
        avg_loss = sum(losses) / len(losses) if losses else 0
        
        if avg_loss == 0:
            self.rsi = 100
        else:
            rs = avg_gain / avg_loss
            self.rsi = 100 - (100 / (1 + rs))
            
        self.rsi_history.append(self.rsi)
        if len(self.rsi_history) > 50:
            self.rsi_history = self.rsi_history[-50:]
            
    def _update_vwap(self, close: float, high: float, low: float, volume: float):
        """Update VWAP (Volume Weighted Average Price)"""
        typical_price = (high + low + close) / 3
        
        self.vwap_cumulative_pv += typical_price * volume
        self.vwap_cumulative_vol += volume
        
        if self.vwap_cumulative_vol > 0:
            self.vwap = self.vwap_cumulative_pv / self.vwap_cumulative_vol
            
    def get_volume_confirmation(self, direction: str) -> Tuple[bool, float]:
        """
        Check if volume confirms the trade direction.
        Returns (is_confirmed, volume_ratio)
        
        Note: yfinance often returns 0 volume for indices, so we use
        price action volatility as a proxy.
        """
        if len(self.volumes) < 5:
            return True, 1.0  # Default to confirmed if no volume data
            
        # Check if we have actual volume data
        recent_volumes = [v for v in self.volumes[-5:] if v > 0]
        
        if not recent_volumes or self.avg_volume == 0:
            # Use volatility as proxy for volume
            if len(self.closes) >= 5:
                recent_range = max(self.highs[-5:]) - min(self.lows[-5:])
                avg_range = sum(h - l for h, l in zip(self.highs[-20:], self.lows[-20:])) / min(20, len(self.highs))
                
                if avg_range > 0:
                    volatility_ratio = recent_range / avg_range / 5
                    # High volatility = good volume proxy
                    return volatility_ratio >= 0.8, volatility_ratio
                    
            return True, 1.0  # Default to confirmed
            
        current_vol = self.volumes[-1]
        if current_vol == 0:
            return True, 1.0
            
        volume_ratio = current_vol / self.avg_volume
        
        # Volume should be above average for good signals
        is_confirmed = volume_ratio >= 1.2
        
        return is_confirmed, volume_ratio
        
    def get_momentum_score(self, direction: str) -> float:
        """
        Calculate momentum score (0-100) based on RSI and price action.
        """
        score = 50  # Neutral
        
        # RSI contribution
        if direction == "long":
            if 40 <= self.rsi <= 60:
                score += 15  # Neutral RSI, room to run
            elif self.rsi < 40:
                score += 25  # Oversold, good for long
            elif self.rsi > 70:
                score -= 20  # Overbought, risky for long
        else:  # short
            if 40 <= self.rsi <= 60:
                score += 15
            elif self.rsi > 60:
                score += 25  # Overbought, good for short
            elif self.rsi < 30:
                score -= 20  # Oversold, risky for short
                
        # VWAP contribution
        close = self.closes[-1] if self.closes else 0
        if self.vwap > 0 and close > 0:
            vwap_diff_pct = (close - self.vwap) / self.vwap * 100
            
            if direction == "long":
                if close > self.vwap:
                    score += 10  # Above VWAP, bullish
                else:
                    score -= 5
            else:  # short
                if close < self.vwap:
                    score += 10  # Below VWAP, bearish
                else:
                    score -= 5
                    
        # EMA trend contribution
        if self.ema_9 and self.ema_20:
            if direction == "long" and self.ema_9 > self.ema_20:
                score += 15
            elif direction == "short" and self.ema_9 < self.ema_20:
                score += 15
                
        return max(0, min(100, score))
        
    def _calculate_atr(self, period: int = 14) -> float:
        """Calculate Average True Range"""
        if len(self.highs) < period + 1:
            return (max(self.highs[-5:]) - min(self.lows[-5:])) if len(self.highs) >= 5 else 50
            
        trs = []
        for i in range(-period, 0):
            high = self.highs[i]
            low = self.lows[i]
            prev_close = self.closes[i-1] if i > -len(self.closes) else self.closes[0]
            
            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
            trs.append(tr)
            
        return sum(trs) / len(trs)
        
    def _update_swing_points(self):
        """Identify swing highs and lows"""
        if len(self.highs) < 5:
            return
            
        # Check for swing high (higher than 2 candles on each side)
        idx = len(self.highs) - 3
        if idx >= 2:
            if (self.highs[idx] > self.highs[idx-1] and 
                self.highs[idx] > self.highs[idx-2] and
                self.highs[idx] > self.highs[idx+1] and 
                self.highs[idx] > self.highs[idx+2]):
                self.swing_highs.append((idx, self.highs[idx]))
                self.resistance_levels.append(self.highs[idx])
                
        # Check for swing low
        if idx >= 2:
            if (self.lows[idx] < self.lows[idx-1] and 
                self.lows[idx] < self.lows[idx-2] and
                self.lows[idx] < self.lows[idx+1] and 
                self.lows[idx] < self.lows[idx+2]):
                self.swing_lows.append((idx, self.lows[idx]))
                self.support_levels.append(self.lows[idx])
                
        # Keep lists bounded
        self.swing_highs = self.swing_highs[-20:]
        self.swing_lows = self.swing_lows[-20:]
        self.resistance_levels = self.resistance_levels[-10:]
        self.support_levels = self.support_levels[-10:]
        
    def _update_cpr(self):
        """Calculate Central Pivot Range"""
        # Use yesterday's high/low/close for daily CPR
        # For intraday, we'll use recent swing points
        if len(self.highs) < 20:
            return
            
        # Simplified: use last N candles
        period_high = max(self.highs[-20:])
        period_low = min(self.lows[-20:])
        period_close = self.closes[-1]
        
        self.pivot = (period_high + period_low + period_close) / 3
        self.bc = (period_high + period_low) / 2
        self.tc = 2 * self.pivot - self.bc
        
    def _check_order_blocks(self, close: float, timestamp: datetime) -> Optional[Signal]:
        """Detect Order Block entries with stricter criteria"""
        if len(self.candles) < 10:
            return None
            
        atr = self._calculate_atr()
        
        # Look for bearish order block ONLY (bullish OB has very poor win rate)
        for i in range(-5, -2):
            candle = list(self.candles)[i]
            next_candle = list(self.candles)[i+1]
            
            # Bullish candle followed by STRONG bearish move
            if candle['close'] > candle['open']:  # Green candle
                candle_body = candle['close'] - candle['open']
                
                if next_candle['close'] < next_candle['open']:  # Red candle
                    next_body = next_candle['open'] - next_candle['close']
                    
                    # Require strong break (next candle body > current body)
                    if next_candle['close'] < candle['low'] and next_body > candle_body * 1.2:
                        # This is a high-quality bearish OB zone
                        ob_top = candle['close']
                        ob_bottom = candle['open']
                        
                        # Check if price is returning to OB (tighter tolerance)
                        if ob_bottom <= close <= ob_top * 1.001:
                            # Additional confirmation: trend should be bearish
                            if self.ema_9 and self.ema_20 and self.ema_9 < self.ema_20:
                                return Signal(
                                    signal_type=SignalType.ORDER_BLOCK_SHORT,
                                    direction="short",
                                    confidence=0.72,
                                    price=close,
                                    timestamp=timestamp,
                                    stop_loss=ob_top + atr * 0.3,  # Tighter SL
                                    take_profit=close - atr * 1.5,
                                    metadata={"ob_top": ob_top, "ob_bottom": ob_bottom}
                                )
                            
        return None
        
    def _check_support_resistance(
        self, 
        close: float, 
        high: float, 
        low: float, 
        timestamp: datetime
    ) -> Optional[Signal]:
        """Check for support bounce or resistance rejection"""
        atr = self._calculate_atr()
        tolerance = atr * 0.3  # 30% of ATR
        
        # Check resistance rejection
        for resistance in self.resistance_levels[-5:]:
            if abs(high - resistance) < tolerance and close < high - tolerance * 0.5:
                # Price touched resistance and rejected
                return Signal(
                    signal_type=SignalType.RESISTANCE_REJECTION,
                    direction="short",
                    confidence=0.72,
                    price=close,
                    timestamp=timestamp,
                    stop_loss=resistance + atr * 0.5,
                    take_profit=close - atr * 1.5,
                    metadata={"resistance": resistance}
                )
                
        # Check support bounce
        for support in self.support_levels[-5:]:
            if abs(low - support) < tolerance and close > low + tolerance * 0.5:
                # Price touched support and bounced
                return Signal(
                    signal_type=SignalType.SUPPORT_BOUNCE,
                    direction="long",
                    confidence=0.72,
                    price=close,
                    timestamp=timestamp,
                    stop_loss=support - atr * 0.5,
                    take_profit=close + atr * 1.5,
                    metadata={"support": support}
                )
                
        return None
        
    def _check_fvg(self, close: float, timestamp: datetime) -> Optional[Signal]:
        """Check for Fair Value Gap fill"""
        if len(self.candles) < 5:
            return None
            
        atr = self._calculate_atr()
        
        # Look for bullish FVG (gap up that hasn't been filled)
        for i in range(-5, -2):
            c1 = list(self.candles)[i]
            c2 = list(self.candles)[i+1]
            c3 = list(self.candles)[i+2]
            
            # Bullish FVG: c3.low > c1.high (gap)
            if c3['low'] > c1['high']:
                fvg_top = c3['low']
                fvg_bottom = c1['high']
                
                # Price filling the FVG from above
                if fvg_bottom <= close <= fvg_top:
                    return Signal(
                        signal_type=SignalType.FVG_LONG,
                        direction="long",
                        confidence=0.68,
                        price=close,
                        timestamp=timestamp,
                        stop_loss=fvg_bottom - atr * 0.5,
                        take_profit=close + atr * 1.5,
                        metadata={"fvg_top": fvg_top, "fvg_bottom": fvg_bottom}
                    )
                    
        # Look for bearish FVG
        for i in range(-5, -2):
            c1 = list(self.candles)[i]
            c2 = list(self.candles)[i+1]
            c3 = list(self.candles)[i+2]
            
            # Bearish FVG: c3.high < c1.low (gap down)
            if c3['high'] < c1['low']:
                fvg_top = c1['low']
                fvg_bottom = c3['high']
                
                # Price filling the FVG from below
                if fvg_bottom <= close <= fvg_top:
                    return Signal(
                        signal_type=SignalType.FVG_SHORT,
                        direction="short",
                        confidence=0.68,
                        price=close,
                        timestamp=timestamp,
                        stop_loss=fvg_top + atr * 0.5,
                        take_profit=close - atr * 1.5,
                        metadata={"fvg_top": fvg_top, "fvg_bottom": fvg_bottom}
                    )
                    
        return None
        
    def _check_bos(self, close: float, timestamp: datetime) -> Optional[Signal]:
        """Check for Break of Structure"""
        if len(self.swing_highs) < 2 or len(self.swing_lows) < 2:
            return None
            
        atr = self._calculate_atr()
        
        # Bullish BOS: price breaks above recent swing high
        recent_high = self.swing_highs[-1][1] if self.swing_highs else 0
        if close > recent_high * 1.001:  # Break with buffer
            return Signal(
                signal_type=SignalType.BOS_LONG,
                direction="long",
                confidence=0.70,
                price=close,
                timestamp=timestamp,
                stop_loss=recent_high - atr * 0.5,
                take_profit=close + atr * 2.0,
                metadata={"broken_high": recent_high}
            )
            
        # Bearish BOS: price breaks below recent swing low
        recent_low = self.swing_lows[-1][1] if self.swing_lows else float('inf')
        if close < recent_low * 0.999:  # Break with buffer
            return Signal(
                signal_type=SignalType.BOS_SHORT,
                direction="short",
                confidence=0.70,
                price=close,
                timestamp=timestamp,
                stop_loss=recent_low + atr * 0.5,
                take_profit=close - atr * 2.0,
                metadata={"broken_low": recent_low}
            )
            
        return None
        
    def _check_patterns(self, close: float, timestamp: datetime) -> List[Signal]:
        """Check for chart patterns"""
        signals = []
        
        if len(self.swing_highs) < 3 or len(self.swing_lows) < 3:
            return signals
            
        atr = self._calculate_atr()
        
        # Double Bottom
        if len(self.swing_lows) >= 2:
            low1 = self.swing_lows[-2][1]
            low2 = self.swing_lows[-1][1]
            
            # Similar lows (within 0.5%)
            if abs(low1 - low2) / low1 < 0.005:
                neckline = max(h[1] for h in self.swing_highs[-3:]) if self.swing_highs else close
                
                # Price breaking above neckline
                if close > neckline * 1.001:
                    signals.append(Signal(
                        signal_type=SignalType.DOUBLE_BOTTOM,
                        direction="long",
                        confidence=0.73,
                        price=close,
                        timestamp=timestamp,
                        stop_loss=min(low1, low2) - atr * 0.5,
                        take_profit=close + (neckline - min(low1, low2)),
                        metadata={"low1": low1, "low2": low2, "neckline": neckline}
                    ))
                    
        # Double Top
        if len(self.swing_highs) >= 2:
            high1 = self.swing_highs[-2][1]
            high2 = self.swing_highs[-1][1]
            
            # Similar highs
            if abs(high1 - high2) / high1 < 0.005:
                neckline = min(l[1] for l in self.swing_lows[-3:]) if self.swing_lows else close
                
                # Price breaking below neckline
                if close < neckline * 0.999:
                    signals.append(Signal(
                        signal_type=SignalType.DOUBLE_TOP,
                        direction="short",
                        confidence=0.73,
                        price=close,
                        timestamp=timestamp,
                        stop_loss=max(high1, high2) + atr * 0.5,
                        take_profit=close - (max(high1, high2) - neckline),
                        metadata={"high1": high1, "high2": high2, "neckline": neckline}
                    ))
                    
        return signals
        
    def _check_cpr(self, close: float, timestamp: datetime) -> Optional[Signal]:
        """Check for CPR-based setups"""
        if self.pivot == 0:
            return None
            
        atr = self._calculate_atr()
        tolerance = atr * 0.2
        
        # Bounce from Bottom Central (support)
        if abs(close - self.bc) < tolerance and close > self.bc:
            return Signal(
                signal_type=SignalType.CPR_BOUNCE_LONG,
                direction="long",
                confidence=0.68,
                price=close,
                timestamp=timestamp,
                stop_loss=self.bc - atr * 0.5,
                take_profit=self.tc,
                metadata={"pivot": self.pivot, "bc": self.bc, "tc": self.tc}
            )
            
        # Rejection from Top Central (resistance)
        if abs(close - self.tc) < tolerance and close < self.tc:
            return Signal(
                signal_type=SignalType.CPR_BOUNCE_SHORT,
                direction="short",
                confidence=0.68,
                price=close,
                timestamp=timestamp,
                stop_loss=self.tc + atr * 0.5,
                take_profit=self.bc,
                metadata={"pivot": self.pivot, "bc": self.bc, "tc": self.tc}
            )
            
        return None
        
    def _check_vwap_strategies(
        self, 
        close: float, 
        high: float, 
        low: float, 
        timestamp: datetime
    ) -> List[Signal]:
        """Check VWAP bounce and breakout strategies"""
        signals = []
        
        if self.vwap == 0:
            return signals
            
        atr = self._calculate_atr()
        tolerance = atr * 0.2
        
        # VWAP Bounce Long - price pulls back to VWAP in uptrend
        if self.ema_9 and self.ema_20 and self.ema_9 > self.ema_20:
            if abs(low - self.vwap) < tolerance and close > self.vwap:
                signals.append(Signal(
                    signal_type=SignalType.VWAP_BOUNCE_LONG,
                    direction="long",
                    confidence=0.72,
                    price=close,
                    timestamp=timestamp,
                    stop_loss=self.vwap - atr * 0.5,
                    take_profit=close + atr * 1.8,
                    metadata={"vwap": self.vwap}
                ))
                
        # VWAP Bounce Short - price pulls back to VWAP in downtrend
        if self.ema_9 and self.ema_20 and self.ema_9 < self.ema_20:
            if abs(high - self.vwap) < tolerance and close < self.vwap:
                signals.append(Signal(
                    signal_type=SignalType.VWAP_BOUNCE_SHORT,
                    direction="short",
                    confidence=0.72,
                    price=close,
                    timestamp=timestamp,
                    stop_loss=self.vwap + atr * 0.5,
                    take_profit=close - atr * 1.8,
                    metadata={"vwap": self.vwap}
                ))
                
        # VWAP Breakout - strong move above/below VWAP
        if len(self.closes) >= 3:
            prev_close = self.closes[-2]
            prev_prev_close = self.closes[-3]
            
            # Breakout Long - was below, now above with momentum
            if prev_prev_close < self.vwap and prev_close < self.vwap and close > self.vwap * 1.001:
                signals.append(Signal(
                    signal_type=SignalType.VWAP_BREAKOUT_LONG,
                    direction="long",
                    confidence=0.70,
                    price=close,
                    timestamp=timestamp,
                    stop_loss=self.vwap - atr * 0.3,
                    take_profit=close + atr * 2.0,
                    metadata={"vwap": self.vwap}
                ))
                
            # Breakout Short
            if prev_prev_close > self.vwap and prev_close > self.vwap and close < self.vwap * 0.999:
                signals.append(Signal(
                    signal_type=SignalType.VWAP_BREAKOUT_SHORT,
                    direction="short",
                    confidence=0.70,
                    price=close,
                    timestamp=timestamp,
                    stop_loss=self.vwap + atr * 0.3,
                    take_profit=close - atr * 2.0,
                    metadata={"vwap": self.vwap}
                ))
                
        return signals
        
    def _check_orb(
        self, 
        close: float, 
        high: float, 
        low: float, 
        timestamp: datetime
    ) -> Optional[Signal]:
        """Check Opening Range Breakout"""
        if not self.orb_set or self.orb_high == 0:
            return None
            
        atr = self._calculate_atr()
        orb_range = self.orb_high - self.orb_low
        
        # Only trade if ORB range is reasonable (not too wide/narrow)
        if orb_range < atr * 0.5 or orb_range > atr * 3:
            return None
            
        # ORB Breakout Long
        if close > self.orb_high * 1.001 and len(self.closes) >= 2:
            if self.closes[-2] <= self.orb_high:  # Just broke out
                return Signal(
                    signal_type=SignalType.ORB_LONG,
                    direction="long",
                    confidence=0.75,
                    price=close,
                    timestamp=timestamp,
                    stop_loss=self.orb_high - orb_range * 0.3,
                    take_profit=close + orb_range * 1.5,
                    metadata={"orb_high": self.orb_high, "orb_low": self.orb_low}
                )
                
        # ORB Breakout Short
        if close < self.orb_low * 0.999 and len(self.closes) >= 2:
            if self.closes[-2] >= self.orb_low:  # Just broke down
                return Signal(
                    signal_type=SignalType.ORB_SHORT,
                    direction="short",
                    confidence=0.75,
                    price=close,
                    timestamp=timestamp,
                    stop_loss=self.orb_low + orb_range * 0.3,
                    take_profit=close - orb_range * 1.5,
                    metadata={"orb_high": self.orb_high, "orb_low": self.orb_low}
                )
                
        return None
        
    def _check_momentum_burst(self, close: float, timestamp: datetime) -> Optional[Signal]:
        """Check for momentum burst / strong directional move"""
        if len(self.closes) < 5:
            return None
            
        atr = self._calculate_atr()
        
        # Calculate momentum (5-candle price change)
        momentum = (close - self.closes[-5]) / self.closes[-5] * 100
        
        # Store momentum
        self.momentum_values.append(momentum)
        if len(self.momentum_values) > 20:
            self.momentum_values = self.momentum_values[-20:]
            
        # Strong upward momentum burst
        if momentum > 0.3:  # 0.3% move in 5 candles
            # Check RSI is not overbought
            if self.rsi < 70:
                return Signal(
                    signal_type=SignalType.MOMENTUM_BURST_LONG,
                    direction="long",
                    confidence=0.68 + min(momentum / 2, 0.15),
                    price=close,
                    timestamp=timestamp,
                    stop_loss=close - atr * 0.8,
                    take_profit=close + atr * 1.5,
                    metadata={"momentum": momentum, "rsi": self.rsi}
                )
                
        # Strong downward momentum burst
        if momentum < -0.3:
            if self.rsi > 30:
                return Signal(
                    signal_type=SignalType.MOMENTUM_BURST_SHORT,
                    direction="short",
                    confidence=0.68 + min(abs(momentum) / 2, 0.15),
                    price=close,
                    timestamp=timestamp,
                    stop_loss=close + atr * 0.8,
                    take_profit=close - atr * 1.5,
                    metadata={"momentum": momentum, "rsi": self.rsi}
                )
                
        return None
        
    def _check_rsi_extremes(self, close: float, timestamp: datetime) -> Optional[Signal]:
        """Check for RSI extreme conditions"""
        if len(self.rsi_history) < 5:
            return None
            
        atr = self._calculate_atr()
        
        # RSI Oversold bounce
        if self.rsi < 30 and len(self.rsi_history) >= 2:
            # RSI turning up from oversold
            if self.rsi > self.rsi_history[-2]:
                return Signal(
                    signal_type=SignalType.RSI_OVERSOLD_LONG,
                    direction="long",
                    confidence=0.70,
                    price=close,
                    timestamp=timestamp,
                    stop_loss=close - atr * 1.0,
                    take_profit=close + atr * 1.5,
                    metadata={"rsi": self.rsi}
                )
                
        # RSI Overbought reversal
        if self.rsi > 70 and len(self.rsi_history) >= 2:
            # RSI turning down from overbought
            if self.rsi < self.rsi_history[-2]:
                return Signal(
                    signal_type=SignalType.RSI_OVERBOUGHT_SHORT,
                    direction="short",
                    confidence=0.70,
                    price=close,
                    timestamp=timestamp,
                    stop_loss=close + atr * 1.0,
                    take_profit=close - atr * 1.5,
                    metadata={"rsi": self.rsi}
                )
                
        return None
        
    def _check_scalp_pullback(self, close: float, timestamp: datetime) -> Optional[Signal]:
        """Check for scalp pullback in strong trend"""
        if not self.ema_9 or not self.ema_20 or len(self.closes) < 3:
            return None
            
        atr = self._calculate_atr()
        
        # Strong uptrend pullback to 9 EMA
        if self.ema_9 > self.ema_20 * 1.002:  # Clear uptrend
            ema_distance = (close - self.ema_9) / self.ema_9 * 100
            
            # Price pulled back near 9 EMA
            if -0.1 < ema_distance < 0.1:
                # And bouncing (current close > prev close)
                if close > self.closes[-2]:
                    return Signal(
                        signal_type=SignalType.SCALP_PULLBACK_LONG,
                        direction="long",
                        confidence=0.72,
                        price=close,
                        timestamp=timestamp,
                        stop_loss=self.ema_20 - atr * 0.2,
                        take_profit=close + atr * 1.2,
                        metadata={"ema_9": self.ema_9, "ema_20": self.ema_20}
                    )
                    
        # Strong downtrend pullback to 9 EMA
        if self.ema_9 < self.ema_20 * 0.998:  # Clear downtrend
            ema_distance = (close - self.ema_9) / self.ema_9 * 100
            
            # Price pulled back near 9 EMA
            if -0.1 < ema_distance < 0.1:
                # And rejecting (current close < prev close)
                if close < self.closes[-2]:
                    return Signal(
                        signal_type=SignalType.SCALP_PULLBACK_SHORT,
                        direction="short",
                        confidence=0.72,
                        price=close,
                        timestamp=timestamp,
                        stop_loss=self.ema_20 + atr * 0.2,
                        take_profit=close - atr * 1.2,
                        metadata={"ema_9": self.ema_9, "ema_20": self.ema_20}
                    )
                    
        return None
        
    def _check_candle_patterns(self, candle: Dict, timestamp: datetime) -> List[Signal]:
        """Check for candlestick patterns (Engulfing, Pinbar)"""
        signals = []
        
        if not self.prev_candle:
            return signals
            
        atr = self._calculate_atr()
        
        curr_open = candle['open']
        curr_close = candle['close']
        curr_high = candle['high']
        curr_low = candle['low']
        curr_body = abs(curr_close - curr_open)
        
        prev_open = self.prev_candle['open']
        prev_close = self.prev_candle['close']
        prev_body = abs(prev_close - prev_open)
        
        # Bullish Engulfing
        if prev_close < prev_open:  # Previous was bearish
            if curr_close > curr_open:  # Current is bullish
                if curr_close > prev_open and curr_open < prev_close:  # Engulfs
                    if curr_body > prev_body * 1.2:  # Significantly larger
                        signals.append(Signal(
                            signal_type=SignalType.ENGULFING_LONG,
                            direction="long",
                            confidence=0.70,
                            price=curr_close,
                            timestamp=timestamp,
                            stop_loss=curr_low - atr * 0.3,
                            take_profit=curr_close + atr * 1.5,
                            metadata={"pattern": "bullish_engulfing"}
                        ))
                        
        # Bearish Engulfing
        if prev_close > prev_open:  # Previous was bullish
            if curr_close < curr_open:  # Current is bearish
                if curr_close < prev_open and curr_open > prev_close:  # Engulfs
                    if curr_body > prev_body * 1.2:  # Significantly larger
                        signals.append(Signal(
                            signal_type=SignalType.ENGULFING_SHORT,
                            direction="short",
                            confidence=0.70,
                            price=curr_close,
                            timestamp=timestamp,
                            stop_loss=curr_high + atr * 0.3,
                            take_profit=curr_close - atr * 1.5,
                            metadata={"pattern": "bearish_engulfing"}
                        ))
                        
        # Pinbar / Hammer (long lower wick at bottom)
        upper_wick = curr_high - max(curr_open, curr_close)
        lower_wick = min(curr_open, curr_close) - curr_low
        
        if lower_wick > curr_body * 2 and upper_wick < curr_body * 0.5:
            # Hammer at support / in downtrend
            if self.ema_9 and curr_close < self.ema_9:
                signals.append(Signal(
                    signal_type=SignalType.PINBAR_LONG,
                    direction="long",
                    confidence=0.68,
                    price=curr_close,
                    timestamp=timestamp,
                    stop_loss=curr_low - atr * 0.2,
                    take_profit=curr_close + atr * 1.5,
                    metadata={"pattern": "hammer"}
                ))
                
        # Shooting Star (long upper wick at top)
        if upper_wick > curr_body * 2 and lower_wick < curr_body * 0.5:
            # Shooting star at resistance / in uptrend
            if self.ema_9 and curr_close > self.ema_9:
                signals.append(Signal(
                    signal_type=SignalType.PINBAR_SHORT,
                    direction="short",
                    confidence=0.68,
                    price=curr_close,
                    timestamp=timestamp,
                    stop_loss=curr_high + atr * 0.2,
                    take_profit=curr_close - atr * 1.5,
                    metadata={"pattern": "shooting_star"}
                ))
                
        return signals
        
    def _check_range_breakout(
        self, 
        close: float, 
        high: float, 
        low: float, 
        timestamp: datetime
    ) -> Optional[Signal]:
        """Check for range/consolidation breakout"""
        if len(self.closes) < 20:
            return None
            
        atr = self._calculate_atr()
        
        # Calculate recent range (last 10 candles)
        recent_high = max(self.highs[-10:])
        recent_low = min(self.lows[-10:])
        range_size = recent_high - recent_low
        
        # Range should be tight (consolidation)
        if range_size > atr * 2:
            return None
            
        # Breakout Long
        if close > recent_high * 1.001:
            return Signal(
                signal_type=SignalType.RANGE_BREAKOUT_LONG,
                direction="long",
                confidence=0.72,
                price=close,
                timestamp=timestamp,
                stop_loss=recent_low,
                take_profit=close + range_size * 1.5,
                metadata={"range_high": recent_high, "range_low": recent_low}
            )
            
        # Breakout Short
        if close < recent_low * 0.999:
            return Signal(
                signal_type=SignalType.RANGE_BREAKOUT_SHORT,
                direction="short",
                confidence=0.72,
                price=close,
                timestamp=timestamp,
                stop_loss=recent_high,
                take_profit=close - range_size * 1.5,
                metadata={"range_high": recent_high, "range_low": recent_low}
            )
            
        return None


class RealDataBacktestEngine:
    """
    Complete backtest engine using real data with all strategies.
    """
    
    NIFTY_SYMBOL = "^NSEI"
    BANKNIFTY_SYMBOL = "^NSEBANK"
    VIX_SYMBOL = "^INDIAVIX"
    
    # Win rates from REAL DATA backtest (updated)
    SIGNAL_WIN_RATES = {
        SignalType.DOUBLE_TOP: 0.68,  # Best performer
        SignalType.RESISTANCE_REJECTION: 0.49,
        SignalType.BOS_LONG: 0.50,
        SignalType.FVG_SHORT: 0.50,
        SignalType.EMA_CROSSOVER_SHORT: 0.50,
        SignalType.BOS_SHORT: 0.80,  # Good on 15m
        SignalType.DOUBLE_BOTTOM: 0.60,
        SignalType.SUPPORT_BOUNCE: 0.32,  # Poor
        SignalType.ORDER_BLOCK_SHORT: 0.32,  # Poor
        SignalType.ORDER_BLOCK_LONG: 0.10,  # Very poor
        SignalType.EMA_CROSSOVER_LONG: 0.45,
        SignalType.FVG_LONG: 0.50,
        SignalType.CPR_BOUNCE_LONG: 0.40,
        SignalType.CPR_BOUNCE_SHORT: 0.40,
    }
    
    # Winning strategies to focus on
    WINNING_STRATEGIES = {
        SignalType.DOUBLE_TOP,
        SignalType.RESISTANCE_REJECTION,
        SignalType.BOS_LONG,
        SignalType.BOS_SHORT,
        SignalType.FVG_SHORT,
        SignalType.FVG_LONG,
        SignalType.EMA_CROSSOVER_SHORT,
        SignalType.EMA_CROSSOVER_LONG,
        SignalType.DOUBLE_BOTTOM,
    }
    
    # Strategies to avoid (consistently lose)
    AVOID_STRATEGIES = {
        SignalType.ORDER_BLOCK_LONG,  # 10% win rate
        SignalType.CPR_BOUNCE_SHORT,  # 0% win rate
        SignalType.SUPPORT_BOUNCE,  # 32% win rate
        SignalType.CPR_BOUNCE_LONG,  # Poor performance
        SignalType.EMA_CROSSOVER_LONG,  # Poor performance on aggressive
        SignalType.FVG_LONG,  # Poor performance
    }
    
    # High-profit strategies to prioritize
    HIGH_PROFIT_STRATEGIES = {
        # Proven winners
        SignalType.BOS_SHORT,
        SignalType.RESISTANCE_REJECTION,
        SignalType.EMA_CROSSOVER_SHORT,
        SignalType.FVG_SHORT,
        SignalType.DOUBLE_TOP,
        # New high-potential strategies
        SignalType.ORB_SHORT,
        SignalType.ORB_LONG,
        SignalType.VWAP_BOUNCE_SHORT,
        SignalType.VWAP_BREAKOUT_SHORT,
        SignalType.MOMENTUM_BURST_SHORT,
        SignalType.SCALP_PULLBACK_SHORT,
        SignalType.ENGULFING_SHORT,
        SignalType.RANGE_BREAKOUT_SHORT,
        SignalType.RSI_OVERBOUGHT_SHORT,
    }
    
    def __init__(
        self,
        instrument: str = "NIFTY",
        timeframe: str = "5m",
        aggressive_mode: bool = False,
    ):
        self.instrument = instrument
        self.timeframe = timeframe
        self.symbol = self.NIFTY_SYMBOL if instrument == "NIFTY" else self.BANKNIFTY_SYMBOL
        self.aggressive_mode = aggressive_mode
        
        # Technical analyzer
        self.analyzer = TechnicalAnalyzer()
        
        # Trading state
        self.position: Optional[str] = None
        self.entry_signal: Optional[Signal] = None
        self.entry_hybrid: Optional[HybridSignal] = None
        self.entry_price: float = 0
        self._max_profit_pct: float = 0
        
        # VIX data for risk management
        self.vix_data: Dict[date, float] = {}
        
        # Trade cooldown - shorter for aggressive mode
        self.last_trade_time: Optional[datetime] = None
        self.trade_cooldown_minutes: int = 8 if aggressive_mode else 15
        
        # Hybrid signal weights (higher = more important)
        self.signal_weights = {
            # Proven winners
            SignalType.DOUBLE_TOP: 25,
            SignalType.RESISTANCE_REJECTION: 22,
            SignalType.BOS_SHORT: 22,
            SignalType.EMA_CROSSOVER_SHORT: 24,
            SignalType.FVG_SHORT: 18,
            
            # Good performers
            SignalType.BOS_LONG: 18,
            SignalType.EMA_CROSSOVER_LONG: 16,
            SignalType.DOUBLE_BOTTOM: 18,
            SignalType.ORDER_BLOCK_SHORT: 15,
            
            # NEW strategies - aggressive weights
            SignalType.ORB_LONG: 22,
            SignalType.ORB_SHORT: 24,
            SignalType.VWAP_BOUNCE_LONG: 20,
            SignalType.VWAP_BOUNCE_SHORT: 22,
            SignalType.VWAP_BREAKOUT_LONG: 18,
            SignalType.VWAP_BREAKOUT_SHORT: 20,
            SignalType.MOMENTUM_BURST_LONG: 20,
            SignalType.MOMENTUM_BURST_SHORT: 22,
            SignalType.RSI_OVERSOLD_LONG: 18,
            SignalType.RSI_OVERBOUGHT_SHORT: 20,
            SignalType.SCALP_PULLBACK_LONG: 20,
            SignalType.SCALP_PULLBACK_SHORT: 22,
            SignalType.ENGULFING_LONG: 18,
            SignalType.ENGULFING_SHORT: 20,
            SignalType.PINBAR_LONG: 16,
            SignalType.PINBAR_SHORT: 18,
            SignalType.RANGE_BREAKOUT_LONG: 18,
            SignalType.RANGE_BREAKOUT_SHORT: 20,
        }
        
        # Results
        self.trades: List[Trade] = []
        self.daily_pnl: Dict[date, float] = {}
        self.signals_generated: Dict[SignalType, int] = {s: 0 for s in SignalType}
        self.hybrid_signals_taken: int = 0
        self.volume_confirmed_trades: int = 0
        
    def fetch_data(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Fetch real historical data"""
        if not YFINANCE_AVAILABLE:
            raise ImportError("yfinance not installed")
            
        print(f"Fetching {self.instrument} data ({self.timeframe})...")
        
        ticker = yf.Ticker(self.symbol)
        df = ticker.history(start=start_date, end=end_date, interval=self.timeframe)
        
        if df.empty:
            print("No data returned")
            return pd.DataFrame()
            
        df = df.reset_index()
        df.columns = [c.lower() for c in df.columns]
        
        if 'datetime' in df.columns:
            df = df.rename(columns={'datetime': 'timestamp'})
        elif 'date' in df.columns:
            df = df.rename(columns={'date': 'timestamp'})
            
        print(f"Fetched {len(df)} candles")
        
        # Fetch VIX data for risk management
        self._fetch_vix(start_date, end_date)
        
        return df
        
    def _fetch_vix(self, start_date: str, end_date: str):
        """Fetch India VIX data"""
        try:
            vix_ticker = yf.Ticker(self.VIX_SYMBOL)
            vix_df = vix_ticker.history(start=start_date, end=end_date)
            
            if not vix_df.empty:
                vix_df = vix_df.reset_index()
                for _, row in vix_df.iterrows():
                    dt = row['Date'] if 'Date' in row else row['Datetime']
                    if hasattr(dt, 'date'):
                        self.vix_data[dt.date()] = row['Close']
                    else:
                        self.vix_data[dt] = row['Close']
                print(f"Fetched {len(self.vix_data)} days of VIX data")
        except Exception as e:
            print(f"Could not fetch VIX: {e}")
        
    def _run_backtest_on_data(
        self,
        initial_capital: float = 500000,
        risk_per_trade_pct: float = 0.02,
        daily_target_pct: float = 0.10,
        daily_loss_cap_pct: float = 0.05,
        lot_size: int = 50,
        point_value: float = 1.0,
        use_tighter_stops: bool = False,
        use_hybrid: bool = True,
        position_scaling: bool = True,
        use_options: bool = True,
        base_iv: float = 14.0,
    ) -> Dict:
        """Run backtest on pre-loaded data (self.data)"""
        
        df = self.data
        if df is None or df.empty:
            return {"error": "No data loaded"}
        
        # Ensure column names are correct
        if 'timestamp' not in df.columns and 'datetime' in df.columns:
            df = df.rename(columns={'datetime': 'timestamp'})
        if 'open' not in df.columns and 'Open' in df.columns:
            df = df.rename(columns={'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close', 'Volume': 'volume'})
        
        return self._execute_backtest(
            df, initial_capital, risk_per_trade_pct, daily_target_pct,
            daily_loss_cap_pct, lot_size, point_value, use_tighter_stops,
            use_hybrid, position_scaling, use_options, base_iv
        )
    
    def run_backtest(
        self,
        start_date: str,
        end_date: str,
        initial_capital: float = 500000,
        risk_per_trade_pct: float = 0.02,
        daily_target_pct: float = 0.10,  # 10% daily target for aggressive
        daily_loss_cap_pct: float = 0.05,
        lot_size: int = 50,  # Nifty lot
        point_value: float = 1.0,  # ₹1 per point per qty
        use_tighter_stops: bool = False,  # For 15m timeframe
        use_hybrid: bool = True,  # Use hybrid signal scoring
        position_scaling: bool = True,  # Scale position on high-confidence signals
        use_options: bool = True,  # Use options for leverage
        base_iv: float = 14.0,  # Base implied volatility
    ) -> Dict:
        """Run complete backtest with hybrid approach and OPTIONS trading"""
        
        df = self.fetch_data(start_date, end_date)
        
        if df.empty:
            return {"error": "No data"}
        
        return self._execute_backtest(
            df, initial_capital, risk_per_trade_pct, daily_target_pct,
            daily_loss_cap_pct, lot_size, point_value, use_tighter_stops,
            use_hybrid, position_scaling, use_options, base_iv
        )
    
    def _execute_backtest(
        self,
        df: pd.DataFrame,
        initial_capital: float,
        risk_per_trade_pct: float,
        daily_target_pct: float,
        daily_loss_cap_pct: float,
        lot_size: int,
        point_value: float,
        use_tighter_stops: bool,
        use_hybrid: bool,
        position_scaling: bool,
        use_options: bool,
        base_iv: float,
    ) -> Dict:
        """Execute backtest on provided DataFrame"""
        
        # Ensure column names are lowercase
        if 'timestamp' not in df.columns and 'datetime' in df.columns:
            df = df.rename(columns={'datetime': 'timestamp'})
        if 'open' not in df.columns and 'Open' in df.columns:
            df = df.rename(columns={'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close', 'Volume': 'volume'})
            
        print(f"\n{'='*70}")
        print(f"BACKTEST: {self.instrument} {self.timeframe.upper()}")
        if use_options:
            print(f"MODE: OPTIONS TRADING (CE/PE)")
        print(f"{'='*70}")
        print(f"Capital: ₹{initial_capital:,.0f} | Risk/Trade: {risk_per_trade_pct*100}%")
        print(f"Daily Target: {daily_target_pct*100}% | Loss Cap: {daily_loss_cap_pct*100}%")
        print(f"Candles: {len(df)} | Base IV: {base_iv}%")
        print("-" * 70)
        
        # State
        capital = initial_capital
        # More aggressive capital allocation
        active_capital = capital * (0.8 if self.aggressive_mode else 0.6)
        current_date = None
        daily_pnl = 0
        daily_target_hit = False
        daily_loss_hit = False
        trades_today = 0
        
        # For position scaling
        base_lot_size = lot_size
        
        # Options state
        self.current_option: Optional[OptionContract] = None
        self.entry_option_premium: float = 0
        self.lots_traded: int = 1
        
        # Process each candle
        for idx, row in df.iterrows():
            timestamp = row['timestamp']
            if isinstance(timestamp, str):
                timestamp = pd.to_datetime(timestamp)
            if timestamp.tzinfo is not None:
                timestamp = timestamp.tz_localize(None)
                
            candle_date = timestamp.date()
            candle_time = timestamp.time()
            
            # New day
            if current_date != candle_date:
                if current_date is not None:
                    self.daily_pnl[current_date] = daily_pnl
                    pnl_pct = daily_pnl / active_capital * 100
                    target_marker = " 🎯 TARGET!" if daily_target_hit else ""
                    loss_marker = " ❌ LOSS CAP" if daily_loss_hit else ""
                    print(f"{current_date}: {trades_today} trades, P&L ₹{daily_pnl:,.0f} ({pnl_pct:+.1f}%){target_marker}{loss_marker}")
                    
                current_date = candle_date
                daily_pnl = 0
                daily_target_hit = False
                daily_loss_hit = False
                trades_today = 0
                
            # Skip if daily limits hit
            if daily_target_hit or daily_loss_hit:
                continue
                
            # Skip non-market hours
            if candle_time < time(9, 15) or candle_time > time(15, 30):
                continue
                
            # Build candle dict
            candle = {
                'timestamp': timestamp,
                'open': row['open'],
                'high': row['high'],
                'low': row['low'],
                'close': row['close'],
                'volume': row.get('volume', 0),
            }
            
            # Get signals from analyzer
            signals = self.analyzer.update(candle)
            
            # Track signals
            for sig in signals:
                self.signals_generated[sig.signal_type] += 1
                
            # Check existing position
            if self.position:
                # Get current VIX for IV estimation
                current_vix = self.vix_data.get(candle_date, base_iv)
                
                pnl = self._check_exit_options(
                    candle, 
                    self.lots_traded, 
                    use_options, 
                    current_vix
                ) if use_options else self._check_exit(candle, lot_size, point_value)
                
                if pnl is not None:
                    daily_pnl += pnl
                    trades_today += 1
                    
                    # Check daily limits
                    if daily_pnl >= active_capital * daily_target_pct:
                        daily_target_hit = True
                    if daily_pnl <= -active_capital * daily_loss_cap_pct:
                        daily_loss_hit = True
                        
            # Look for entry (if no position and time OK)
            if not self.position and signals and candle_time < time(15, 0):
                # Check VIX guard (more lenient in aggressive mode)
                current_vix = self.vix_data.get(candle_date, 15.0)
                max_vix = 25 if self.aggressive_mode else 22
                if current_vix > max_vix:
                    continue
                    
                # Check trade cooldown
                if self.last_trade_time:
                    mins_since_trade = (timestamp - self.last_trade_time).total_seconds() / 60
                    if mins_since_trade < self.trade_cooldown_minutes:
                        continue
                
                # Use hybrid signal if enabled
                if use_hybrid:
                    hybrid_signal = self._calculate_hybrid_signal(signals, candle)
                    
                    if hybrid_signal:
                        # Very aggressive position scaling
                        if position_scaling:
                            # Check if signal is from high-profit strategy
                            is_high_profit = any(
                                s.signal_type in self.HIGH_PROFIT_STRATEGIES 
                                for s in hybrid_signal.signals
                            )
                            
                            if hybrid_signal.hybrid_score >= 70 and is_high_profit:
                                # Super confident + high profit strategy - 4x position
                                lot_size = int(base_lot_size * 4.0)
                            elif hybrid_signal.hybrid_score >= 60:
                                # High confidence - 3x position
                                lot_size = int(base_lot_size * 3.0)
                            elif hybrid_signal.hybrid_score >= 45:
                                # Medium-high confidence - 2.5x position
                                lot_size = int(base_lot_size * 2.5)
                            elif hybrid_signal.hybrid_score >= 30:
                                # Medium confidence - 2x position
                                lot_size = int(base_lot_size * 2.0)
                            else:
                                lot_size = int(base_lot_size * 1.5)
                        else:
                            lot_size = base_lot_size
                            
                        # Track volume confirmation
                        if hybrid_signal.volume_confirmation:
                            self.volume_confirmed_trades += 1
                            
                        self.position = hybrid_signal.direction
                        self.entry_hybrid = hybrid_signal
                        self.entry_signal = hybrid_signal.signals[0] if hybrid_signal.signals else None
                        self.entry_price = hybrid_signal.price
                        self.last_trade_time = timestamp
                        self.hybrid_signals_taken += 1
                        
                        # OPTIONS: Get option contract for this trade
                        if use_options:
                            current_vix = self.vix_data.get(candle_date, base_iv)
                            self.current_option = OptionsPricingEngine.get_option_for_signal(
                                spot=hybrid_signal.price,
                                direction=hybrid_signal.direction,
                                iv=current_vix,
                            )
                            self.entry_option_premium = self.current_option.premium
                            
                            # Calculate lots based on risk
                            # Risk per trade = premium * lot_size * lots
                            risk_amount = active_capital * risk_per_trade_pct
                            premium_per_lot = self.current_option.premium * 50  # Nifty lot size
                            
                            # Scale lots based on hybrid score
                            base_lots = max(1, int(risk_amount / premium_per_lot))
                            
                            # Check if high profit (may not be defined in non-scaling mode)
                            is_high_profit_signal = any(
                                s.signal_type in self.HIGH_PROFIT_STRATEGIES 
                                for s in hybrid_signal.signals
                            ) if position_scaling else False
                            
                            if hybrid_signal.hybrid_score >= 70 and is_high_profit_signal:
                                self.lots_traded = min(base_lots * 4, 20)  # Cap at 20 lots
                            elif hybrid_signal.hybrid_score >= 60:
                                self.lots_traded = min(base_lots * 3, 15)
                            elif hybrid_signal.hybrid_score >= 45:
                                self.lots_traded = min(base_lots * 2, 10)
                            else:
                                self.lots_traded = min(base_lots, 5)
                        
                        # Override SL/TP from hybrid
                        if self.entry_signal:
                            self.entry_signal.stop_loss = hybrid_signal.stop_loss
                            self.entry_signal.take_profit = hybrid_signal.take_profit
                else:
                    # Fallback to single best signal
                    best_signal = self._select_best_signal(signals)
                    
                    if best_signal:
                        # For 15m timeframe, use tighter stops to limit losses
                        if use_tighter_stops:
                            atr_mult = 0.7  # Tighter stops for 15m
                            atr = self.analyzer._calculate_atr()
                            if best_signal.direction == "long":
                                best_signal.stop_loss = best_signal.price - atr * atr_mult
                                best_signal.take_profit = best_signal.price + atr * 1.2
                            else:
                                best_signal.stop_loss = best_signal.price + atr * atr_mult
                                best_signal.take_profit = best_signal.price - atr * 1.2
                                
                        self.position = best_signal.direction
                        self.entry_signal = best_signal
                        self.entry_price = best_signal.price
                        self.last_trade_time = timestamp
                    
        # Store final day
        if current_date:
            self.daily_pnl[current_date] = daily_pnl
            
        return self._compile_results(initial_capital)
        
    def _calculate_hybrid_signal(self, signals: List[Signal], candle: Dict) -> Optional[HybridSignal]:
        """
        Calculate a hybrid signal combining multiple strategies.
        Returns a HybridSignal if score is high enough.
        """
        if not signals:
            return None
            
        # Filter out consistently losing strategies
        signals = [s for s in signals if s.signal_type not in self.AVOID_STRATEGIES]
        
        if not signals:
            return None
            
        # Separate by direction
        long_signals = [s for s in signals if s.direction == "long"]
        short_signals = [s for s in signals if s.direction == "short"]
        
        # Calculate scores for each direction
        long_score = sum(self.signal_weights.get(s.signal_type, 10) * s.confidence for s in long_signals)
        short_score = sum(self.signal_weights.get(s.signal_type, 10) * s.confidence for s in short_signals)
        
        # Determine winning direction
        if long_score > short_score and long_score > 0:
            direction = "long"
            winning_signals = long_signals
            base_score = long_score
        elif short_score > long_score and short_score > 0:
            direction = "short"
            winning_signals = short_signals
            base_score = short_score
        else:
            return None
            
        # Get volume and momentum confirmation
        vol_confirmed, vol_ratio = self.analyzer.get_volume_confirmation(direction)
        momentum_score = self.analyzer.get_momentum_score(direction)
        
        # Calculate final hybrid score
        # Base score from signals (max ~50 for single strong signal, ~100+ for confluence)
        # Volume bonus: +20 for high volume
        # Momentum bonus: up to +30
        
        hybrid_score = base_score
        
        # Volume bonus
        if vol_confirmed:
            hybrid_score += 20 * min(vol_ratio, 2.0)  # Cap at 2x volume
            
        # Momentum bonus
        hybrid_score += (momentum_score - 50) * 0.5  # -25 to +25
        
        # Confluence bonus
        if len(winning_signals) >= 2:
            hybrid_score += 15 * (len(winning_signals) - 1)  # +15 per additional signal
            
        # Normalize to 0-100 scale
        hybrid_score = min(100, max(0, hybrid_score))
        
        # Threshold for taking trade - lower for aggressive mode
        min_score = 18 if self.aggressive_mode else 30
        
        if hybrid_score < min_score:
            return None
            
        # Calculate aggregate SL/TP
        close = candle['close']
        atr = self.analyzer._calculate_atr()
        
        # More aggressive R:R for aggressive mode
        if self.aggressive_mode:
            sl_mult = 0.8   # Tighter stop
            tp_mult = 1.8   # Larger target
        else:
            sl_mult = 1.2
            tp_mult = 1.5
            
        if direction == "long":
            stop_loss = close - atr * sl_mult
            take_profit = close + atr * tp_mult
        else:
            stop_loss = close + atr * sl_mult
            take_profit = close - atr * tp_mult
            
        # Calculate confidence from hybrid score
        confidence = 0.5 + (hybrid_score / 200)  # 0.5 to 1.0
        
        return HybridSignal(
            direction=direction,
            hybrid_score=hybrid_score,
            confidence=confidence,
            signals=winning_signals,
            volume_confirmation=vol_confirmed,
            momentum_score=momentum_score,
            price=close,
            timestamp=candle['timestamp'],
            stop_loss=stop_loss,
            take_profit=take_profit,
        )
        
    def _select_best_signal(self, signals: List[Signal]) -> Optional[Signal]:
        """Select the best signal from available signals with confluence"""
        if not signals:
            return None
            
        # Filter out consistently losing strategies
        signals = [s for s in signals if s.signal_type not in self.AVOID_STRATEGIES]
        
        if not signals:
            return None
            
        # Priority order (based on REAL DATA win rates)
        priority = [
            SignalType.DOUBLE_TOP,         # 68% win rate
            SignalType.BOS_SHORT,          # 80% on 15m
            SignalType.RESISTANCE_REJECTION, # 49% but profitable
            SignalType.FVG_SHORT,          # 50% win rate
            SignalType.BOS_LONG,           # 50% win rate
            SignalType.EMA_CROSSOVER_SHORT, # 50% win rate
            SignalType.FVG_LONG,           # 50% win rate
            SignalType.DOUBLE_BOTTOM,      # 60% win rate
            SignalType.EMA_CROSSOVER_LONG, # 45% win rate
            SignalType.ORDER_BLOCK_SHORT,  # Lower priority due to poor performance
        ]
        
        # Check for confluence (multiple signals in same direction)
        long_signals = [s for s in signals if s.direction == "long"]
        short_signals = [s for s in signals if s.direction == "short"]
        
        has_long_confluence = len(long_signals) >= 2
        has_short_confluence = len(short_signals) >= 2
        
        # Boost confidence for confluent signals
        for sig in signals:
            if sig.direction == "long" and has_long_confluence:
                sig.confidence = min(sig.confidence * 1.15, 0.95)
                sig.metadata["confluence"] = True
            elif sig.direction == "short" and has_short_confluence:
                sig.confidence = min(sig.confidence * 1.15, 0.95)
                sig.metadata["confluence"] = True
                
        # Sort by priority then confidence
        def sort_key(sig):
            priority_idx = priority.index(sig.signal_type) if sig.signal_type in priority else 99
            win_rate = self.SIGNAL_WIN_RATES.get(sig.signal_type, 0.5)
            return (priority_idx, -win_rate, -sig.confidence)
            
        signals.sort(key=sort_key)
        
        # Return highest priority with confidence > 0.60
        for sig in signals:
            # Require higher confidence for losing strategies
            min_confidence = 0.70 if sig.signal_type not in self.WINNING_STRATEGIES else 0.60
            if sig.confidence >= min_confidence:
                return sig
                
        return None
        
    def _check_exit_options(
        self, 
        candle: Dict, 
        lots: int,
        use_options: bool,
        current_iv: float,
    ) -> Optional[float]:
        """Check for exit conditions using OPTIONS pricing"""
        if not self.position or not self.entry_signal or not self.current_option:
            return self._check_exit(candle, 50, 1.0)  # Fallback
            
        close = candle['close']
        high = candle['high']
        low = candle['low']
        timestamp = candle['timestamp']
        
        exit_reason = ""
        exit_price = close
        
        sl = self.entry_signal.stop_loss
        tp = self.entry_signal.take_profit
        
        # Calculate holding time
        if hasattr(self, 'last_trade_time') and self.last_trade_time:
            holding_minutes = int((timestamp - self.last_trade_time).total_seconds() / 60)
        else:
            holding_minutes = 15
            
        # Check exit conditions based on spot price
        if self.position == "long":
            # Using CE option
            if low <= sl:
                exit_reason = "Stop Loss"
                exit_price = sl
            elif high >= tp:
                exit_reason = "Take Profit"
                exit_price = tp
            elif timestamp.time() >= time(15, 20):
                exit_reason = "Time Exit"
        else:
            # Using PE option
            if high >= sl:
                exit_reason = "Stop Loss"
                exit_price = sl
            elif low <= tp:
                exit_reason = "Take Profit"
                exit_price = tp
            elif timestamp.time() >= time(15, 20):
                exit_reason = "Time Exit"
                
        # Smart profit protection
        current_pnl_pct = abs(exit_price - self.entry_price) / self.entry_price * 100
        if not hasattr(self, '_max_profit_pct'):
            self._max_profit_pct = 0
            
        # Track max favorable movement
        if self.position == "long":
            favorable_price = high
        else:
            favorable_price = low
        favorable_pnl_pct = abs(favorable_price - self.entry_price) / self.entry_price * 100
        self._max_profit_pct = max(self._max_profit_pct, favorable_pnl_pct)
        
        # Profit protection: if we had good profit but giving back
        if self._max_profit_pct > 0.3 and current_pnl_pct < self._max_profit_pct * 0.5:
            exit_reason = "Profit Protection"
            
        # Quick profit for options
        if not exit_reason and current_pnl_pct >= 0.4:
            exit_reason = "Quick Profit"
                
        if exit_reason:
            # Calculate option P&L
            exit_premium, pnl_rupees = OptionsPricingEngine.calculate_option_pnl(
                entry_spot=self.entry_price,
                exit_spot=exit_price,
                strike=self.current_option.strike,
                option_type=self.current_option.option_type,
                entry_premium=self.entry_option_premium,
                lots=lots,
                holding_minutes=holding_minutes,
                entry_iv=current_iv,
            )
            
            # Record trade
            self.trades.append(Trade(
                entry_time=self.last_trade_time,
                exit_time=timestamp,
                signal_type=self.entry_signal.signal_type,
                direction=self.position,
                entry_price=self.entry_price,
                exit_price=exit_price,
                stop_loss=sl,
                take_profit=tp,
                pnl_points=exit_price - self.entry_price if self.position == "long" else self.entry_price - exit_price,
                pnl_rupees=pnl_rupees,
                exit_reason=exit_reason,
                confidence=self.entry_signal.confidence,
                option_type=self.current_option.option_type,
                strike=self.current_option.strike,
                entry_premium=self.entry_option_premium,
                exit_premium=exit_premium,
                lots=lots,
            ))
            
            # Reset state
            self.position = None
            self.entry_signal = None
            self.entry_price = 0
            self._max_profit_pct = 0
            self.current_option = None
            
            return pnl_rupees
            
        return None
        
    def _check_exit(self, candle: Dict, lot_size: int, point_value: float) -> Optional[float]:
        """Check for exit conditions with smart profit protection (non-options fallback)"""
        if not self.position or not self.entry_signal:
            return None
            
        close = candle['close']
        high = candle['high']
        low = candle['low']
        timestamp = candle['timestamp']
        
        pnl_points = 0
        exit_reason = ""
        exit_price = close
        
        sl = self.entry_signal.stop_loss
        tp = self.entry_signal.take_profit
        
        # Calculate current unrealized P&L
        if self.position == "long":
            current_pnl_pct = (close - self.entry_price) / self.entry_price * 100
        else:
            current_pnl_pct = (self.entry_price - close) / self.entry_price * 100
            
        # Track max favorable excursion for trailing logic
        if not hasattr(self, '_max_profit_pct'):
            self._max_profit_pct = 0
        self._max_profit_pct = max(self._max_profit_pct, current_pnl_pct)
        
        if self.position == "long":
            # Stop Loss
            if low <= sl:
                pnl_points = sl - self.entry_price
                exit_price = sl
                exit_reason = "Stop Loss"
            # Take Profit
            elif high >= tp:
                pnl_points = tp - self.entry_price
                exit_price = tp
                exit_reason = "Take Profit"
            # Smart profit protection - lock in 50% of max profit if giving back 30%
            elif self._max_profit_pct > 0.3 and current_pnl_pct < self._max_profit_pct * 0.7:
                pnl_points = close - self.entry_price
                exit_reason = "Profit Protection"
            # Quick profit exit - take 0.5% and move on
            elif current_pnl_pct >= 0.5:
                # Wait for confirmation of pullback before exiting
                if close < high * 0.998:  # Small pullback from candle high
                    pnl_points = close - self.entry_price
                    exit_reason = "Quick Profit"
            # EOD profit lock
            elif current_pnl_pct > 0.2 and timestamp.time() >= time(14, 30):
                pnl_points = close - self.entry_price
                exit_reason = "EOD Profit Lock"
            # Time exit
            elif timestamp.time() >= time(15, 20):
                pnl_points = close - self.entry_price
                exit_reason = "Time Exit"
                
        else:  # short
            # Stop Loss
            if high >= sl:
                pnl_points = self.entry_price - sl
                exit_price = sl
                exit_reason = "Stop Loss"
            # Take Profit
            elif low <= tp:
                pnl_points = self.entry_price - tp
                exit_price = tp
                exit_reason = "Take Profit"
            # Smart profit protection
            elif self._max_profit_pct > 0.3 and current_pnl_pct < self._max_profit_pct * 0.7:
                pnl_points = self.entry_price - close
                exit_reason = "Profit Protection"
            # Quick profit exit
            elif current_pnl_pct >= 0.5:
                if close > low * 1.002:  # Small bounce from candle low
                    pnl_points = self.entry_price - close
                    exit_reason = "Quick Profit"
            # EOD profit lock
            elif current_pnl_pct > 0.2 and timestamp.time() >= time(14, 30):
                pnl_points = self.entry_price - close
                exit_reason = "EOD Profit Lock"
            # Time exit
            elif timestamp.time() >= time(15, 20):
                pnl_points = self.entry_price - close
                exit_reason = "Time Exit"
                
        if exit_reason:
            pnl_rupees = pnl_points * lot_size * point_value
            
            self.trades.append(Trade(
                entry_time=self.entry_signal.timestamp,
                exit_time=timestamp,
                signal_type=self.entry_signal.signal_type,
                direction=self.position,
                entry_price=self.entry_price,
                exit_price=exit_price,
                stop_loss=sl,
                take_profit=tp,
                pnl_points=pnl_points,
                pnl_rupees=pnl_rupees,
                exit_reason=exit_reason,
                confidence=self.entry_signal.confidence,
            ))
            
            self.position = None
            self.entry_signal = None
            self.entry_price = 0
            self._max_profit_pct = 0
            
            return pnl_rupees
            
        return None
        
    def _compile_results(self, initial_capital: float) -> Dict:
        """Compile backtest results"""
        
        total_trades = len(self.trades)
        winners = [t for t in self.trades if t.pnl_rupees > 0]
        losers = [t for t in self.trades if t.pnl_rupees < 0]
        
        win_rate = len(winners) / total_trades * 100 if total_trades > 0 else 0
        total_pnl = sum(t.pnl_rupees for t in self.trades)
        
        avg_win = sum(t.pnl_rupees for t in winners) / len(winners) if winners else 0
        avg_loss = sum(t.pnl_rupees for t in losers) / len(losers) if losers else 0
        
        profit_factor = abs(sum(t.pnl_rupees for t in winners) / sum(t.pnl_rupees for t in losers)) if losers and sum(t.pnl_rupees for t in losers) != 0 else float('inf')
        
        # Daily stats
        active_capital = initial_capital * (0.8 if self.aggressive_mode else 0.6)
        target_10pct = sum(1 for pnl in self.daily_pnl.values() if pnl >= active_capital * 0.10)
        target_5pct = sum(1 for pnl in self.daily_pnl.values() if pnl >= active_capital * 0.05)
        target_3pct = sum(1 for pnl in self.daily_pnl.values() if pnl >= active_capital * 0.03)
        profitable_days = sum(1 for pnl in self.daily_pnl.values() if pnl > 0)
        losing_days = sum(1 for pnl in self.daily_pnl.values() if pnl < 0)
        
        # Strategy breakdown
        strategy_stats = {}
        for signal_type in SignalType:
            trades = [t for t in self.trades if t.signal_type == signal_type]
            if trades:
                wins = len([t for t in trades if t.pnl_rupees > 0])
                strategy_stats[signal_type.value] = {
                    "trades": len(trades),
                    "wins": wins,
                    "win_rate": round(wins / len(trades) * 100, 1),
                    "pnl": round(sum(t.pnl_rupees for t in trades), 2),
                    "signals_generated": self.signals_generated[signal_type],
                }
                
        # Print results
        print("\n" + "=" * 70)
        print("BACKTEST RESULTS")
        print("=" * 70)
        
        print(f"\n{'SUMMARY':^70}")
        print("-" * 70)
        print(f"Total Trades:        {total_trades}")
        print(f"Winning Trades:      {len(winners)} ({win_rate:.1f}%)")
        print(f"Losing Trades:       {len(losers)}")
        print(f"Total P&L:           ₹{total_pnl:,.2f}")
        print(f"Return:              {total_pnl/initial_capital*100:+.2f}%")
        print(f"Profit Factor:       {profit_factor:.2f}")
        print(f"Avg Win:             ₹{avg_win:,.2f}")
        print(f"Avg Loss:            ₹{avg_loss:,.2f}")
        
        print(f"\n{'DAILY PERFORMANCE':^70}")
        print("-" * 70)
        print(f"Trading Days:        {len(self.daily_pnl)}")
        print(f"10%+ Target Days:    {target_10pct} ({target_10pct/len(self.daily_pnl)*100:.1f}%)" if self.daily_pnl else "N/A")
        print(f"5%+ Target Days:     {target_5pct} ({target_5pct/len(self.daily_pnl)*100:.1f}%)" if self.daily_pnl else "N/A")
        print(f"3%+ Target Days:     {target_3pct} ({target_3pct/len(self.daily_pnl)*100:.1f}%)" if self.daily_pnl else "N/A")
        print(f"Profitable Days:     {profitable_days}")
        print(f"Losing Days:         {losing_days}")
        
        # Hybrid stats
        if self.hybrid_signals_taken > 0:
            print(f"\n{'HYBRID SIGNAL STATS':^70}")
            print("-" * 70)
            print(f"Hybrid Signals Taken: {self.hybrid_signals_taken}")
            print(f"Volume Confirmed:     {self.volume_confirmed_trades} ({self.volume_confirmed_trades/self.hybrid_signals_taken*100:.1f}%)")
        
        print(f"\n{'STRATEGY BREAKDOWN':^70}")
        print("-" * 70)
        print(f"{'Strategy':<30} {'Trades':>8} {'Win%':>8} {'P&L':>15}")
        print("-" * 70)
        
        for strategy, stats in sorted(strategy_stats.items(), key=lambda x: x[1]['pnl'], reverse=True):
            pnl_str = f"₹{stats['pnl']:,.0f}"
            print(f"{strategy:<30} {stats['trades']:>8} {stats['win_rate']:>7.1f}% {pnl_str:>15}")
        
        # Show EMA signals with slope info
        ema_trades = [t for t in self.trades if 'ema_crossover' in t.signal_type.value]
        if ema_trades:
            print(f"\n{'EMA CROSSOVER SIGNALS (45° incline filtered)':^70}")
            print("-" * 70)
            for t in ema_trades[-5:]:  # Show last 5
                print(f"  {t.entry_time}: {t.signal_type.value} @ ₹{t.entry_price:.0f} -> P&L ₹{t.pnl_rupees:,.0f}")
            
        print("=" * 70)
        
        return {
            "summary": {
                "timeframe": self.timeframe,
                "total_trades": total_trades,
                "winning_trades": len(winners),
                "losing_trades": len(losers),
                "win_rate": round(win_rate, 2),
                "total_pnl": round(total_pnl, 2),
                "return_pct": round(total_pnl / initial_capital * 100, 2),
                "profit_factor": round(profit_factor, 2),
                "avg_win": round(avg_win, 2),
                "avg_loss": round(avg_loss, 2),
            },
            "daily_stats": {
                "trading_days": len(self.daily_pnl),
                "target_hit_days": target_10pct,
                "target_5pct_days": target_5pct,
                "target_3pct_days": target_3pct,
                "profitable_days": profitable_days,
                "losing_days": losing_days,
            },
            "strategy_breakdown": strategy_stats,
            "trades": [
                {
                    "entry_time": str(t.entry_time),
                    "exit_time": str(t.exit_time),
                    "signal": t.signal_type.value,
                    "direction": t.direction,
                    "pnl": t.pnl_rupees,
                    "exit_reason": t.exit_reason,
                }
                for t in self.trades[-20:]  # Last 20 trades
            ],
            "daily_pnl": {str(k): v for k, v in self.daily_pnl.items()},
        }


def run_tv_yearly_backtest():
    """
    Run backtest using TradingView data (FREE) - up to 10 months of 15-minute data.
    """
    
    if not TV_AVAILABLE:
        print("ERROR: tvdatafeed not installed. Run: pip install git+https://github.com/rongardF/tvdatafeed.git")
        return None
    
    print("=" * 80)
    print("YEARLY BACKTEST - TRADINGVIEW DATA (FREE)")
    print("Using 15-Minute Timeframe for Extended History")
    print("=" * 80)
    
    # Initialize TradingView fetcher
    tv = TvDatafeed()
    
    # Fetch 15-minute data (can get ~10 months)
    print("\nFetching NIFTY 15-minute data from TradingView...")
    df = tv.get_hist(symbol="NIFTY", exchange="NSE", interval=Interval.in_15_minute, n_bars=5000)
    
    if df is None or df.empty:
        print("ERROR: Could not fetch data from TradingView")
        return None
    
    df = df.reset_index()
    df = df.rename(columns={
        'datetime': 'datetime',
        'open': 'Open',
        'high': 'High',
        'low': 'Low',
        'close': 'Close',
        'volume': 'Volume'
    })
    
    print(f"Fetched {len(df)} candles")
    print(f"Period: {df['datetime'].min()} to {df['datetime'].max()}")
    trading_days = df['datetime'].dt.date.nunique()
    print(f"Trading days: {trading_days}")
    
    # Fetch VIX data
    print("\nFetching India VIX data...")
    vix_df = tv.get_hist(symbol="INDIAVIX", exchange="NSE", interval=Interval.in_daily, n_bars=400)
    
    if vix_df is not None and not vix_df.empty:
        vix_df = vix_df.reset_index()
        vix_df['date'] = pd.to_datetime(vix_df['datetime']).dt.date
        vix_dict = dict(zip(vix_df['date'], vix_df['close']))
        print(f"Fetched {len(vix_df)} days of VIX data")
    else:
        vix_dict = {}
        print("Warning: Could not fetch VIX data")
    
    # Create engine with custom data
    engine = RealDataBacktestEngine(
        instrument="NIFTY",
        timeframe="15m",
        aggressive_mode=True
    )
    
    # Override the data with TradingView data
    engine.data = df
    engine.vix_data = vix_dict
    
    # Run backtest
    print("\n" + "=" * 80)
    print("RUNNING BACKTEST")
    print("=" * 80)
    
    results = engine._run_backtest_on_data(
        initial_capital=500000,
        risk_per_trade_pct=0.03,
        daily_target_pct=0.08,
        daily_loss_cap_pct=0.05,
        use_hybrid=True,
        position_scaling=True,
        use_options=True,
        base_iv=14.0,
    )
    
    # Monthly breakdown
    if "daily_pnl" in results:
        print("\n" + "=" * 80)
        print("MONTHLY BREAKDOWN")
        print("=" * 80)
        
        from collections import defaultdict
        monthly_pnl = defaultdict(float)
        monthly_trades = defaultdict(int)
        monthly_wins = defaultdict(int)
        
        for date_str, pnl in results["daily_pnl"].items():
            if isinstance(date_str, str):
                dt = datetime.strptime(date_str, "%Y-%m-%d")
            else:
                dt = date_str
            month_key = dt.strftime("%Y-%m")
            monthly_pnl[month_key] += pnl
            monthly_trades[month_key] += 1
            if pnl > 0:
                monthly_wins[month_key] += 1
                
        print(f"\n{'Month':<12} {'P&L':>15} {'Return %':>12} {'Trading Days':>15} {'Win Rate':>12}")
        print("-" * 70)
        
        initial_capital = 500000
        total_pnl = 0
        total_days = 0
        total_wins = 0
        
        for month in sorted(monthly_pnl.keys()):
            pnl = monthly_pnl[month]
            total_pnl += pnl
            return_pct = pnl / initial_capital * 100
            wins = monthly_wins[month]
            total = monthly_trades[month]
            total_days += total
            total_wins += wins
            win_rate = wins / total * 100 if total > 0 else 0
            
            pnl_str = f"₹{pnl:,.0f}"
            print(f"{month:<12} {pnl_str:>15} {return_pct:>+11.2f}% {total:>10} days    {win_rate:>10.1f}%")
            
        print("-" * 70)
        overall_win_rate = total_wins / total_days * 100 if total_days > 0 else 0
        print(f"{'TOTAL':<12} {'₹' + f'{total_pnl:,.0f}':>15} {total_pnl/initial_capital*100:>+11.2f}% {total_days:>10} days    {overall_win_rate:>10.1f}%")
        
        # Annualized projection
        print("\n" + "=" * 80)
        print("ANNUALIZED PROJECTION")
        print("=" * 80)
        
        avg_daily_pnl = total_pnl / total_days if total_days > 0 else 0
        projected_yearly = avg_daily_pnl * 250
        
        print(f"\nActual Period: {total_days} trading days")
        print(f"Actual P&L: ₹{total_pnl:,.0f} ({total_pnl/initial_capital*100:+.2f}%)")
        print(f"Avg Daily P&L: ₹{avg_daily_pnl:,.0f} ({avg_daily_pnl/initial_capital*100:+.2f}%)")
        print(f"\nProjected Yearly P&L (250 days): ₹{projected_yearly:,.0f} ({projected_yearly/initial_capital*100:+.2f}%)")
    
    return results


def run_yearly_backtest():
    """
    Run backtest over available data with monthly breakdown.
    Uses 5-minute data (limited to ~60 days by yfinance) and projects yearly performance.
    """
    
    print("=" * 80)
    print("YEARLY PERFORMANCE PROJECTION - OPTIONS TRADING")
    print("Based on Real 5-Minute Data Backtest")
    print("=" * 80)
    
    # yfinance only provides ~60 days of 5-minute intraday data
    # We'll run the backtest on available data and project to yearly
    end_date = datetime.now()
    start_date = end_date - timedelta(days=55)  # ~55 days of 5m data available
    
    print(f"\nAvailable Data Period: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
    print("(yfinance limits intraday data to ~60 days)")
    
    # Run backtest on available 5-minute data
    engine = RealDataBacktestEngine(
        instrument="NIFTY",
        timeframe="5m",
        aggressive_mode=True
    )
    
    results = engine.run_backtest(
        start_date=start_date.strftime("%Y-%m-%d"),
        end_date=end_date.strftime("%Y-%m-%d"),
        initial_capital=500000,
        risk_per_trade_pct=0.04,
        daily_target_pct=0.12,
        daily_loss_cap_pct=0.08,
        use_hybrid=True,
        position_scaling=True,
        use_options=True,
        base_iv=14.0,
    )
    
    # Compile monthly breakdown from daily P&L
    if "daily_pnl" in results:
        print("\n" + "=" * 80)
        print("MONTHLY BREAKDOWN (Actual Data)")
        print("=" * 80)
        
        from collections import defaultdict
        monthly_pnl = defaultdict(float)
        monthly_trades = defaultdict(int)
        monthly_wins = defaultdict(int)
        
        for date_str, pnl in results["daily_pnl"].items():
            if isinstance(date_str, str):
                dt = datetime.strptime(date_str, "%Y-%m-%d")
            else:
                dt = date_str
            month_key = dt.strftime("%Y-%m")
            monthly_pnl[month_key] += pnl
            monthly_trades[month_key] += 1
            if pnl > 0:
                monthly_wins[month_key] += 1
                
        print(f"\n{'Month':<12} {'P&L':>15} {'Return %':>12} {'Trading Days':>15} {'Win Rate':>12}")
        print("-" * 70)
        
        initial_capital = 500000
        total_pnl = 0
        total_days = 0
        total_wins = 0
        
        for month in sorted(monthly_pnl.keys()):
            pnl = monthly_pnl[month]
            total_pnl += pnl
            return_pct = pnl / initial_capital * 100
            wins = monthly_wins[month]
            total = monthly_trades[month]
            total_days += total
            total_wins += wins
            win_rate = wins / total * 100 if total > 0 else 0
            
            pnl_str = f"₹{pnl:,.0f}"
            print(f"{month:<12} {pnl_str:>15} {return_pct:>+11.2f}% {total:>10} days    {win_rate:>10.1f}%")
            
        print("-" * 70)
        overall_win_rate = total_wins / total_days * 100 if total_days > 0 else 0
        print(f"{'TOTAL':<12} {'₹' + f'{total_pnl:,.0f}':>15} {total_pnl/initial_capital*100:>+11.2f}% {total_days:>10} days    {overall_win_rate:>10.1f}%")
        
        # Project to yearly performance
        print("\n" + "=" * 80)
        print("YEARLY PROJECTION (Based on Actual Performance)")
        print("=" * 80)
        
        avg_daily_pnl = total_pnl / total_days if total_days > 0 else 0
        avg_daily_return = avg_daily_pnl / initial_capital * 100
        
        # Assume ~250 trading days per year
        projected_yearly_pnl = avg_daily_pnl * 250
        projected_yearly_return = projected_yearly_pnl / initial_capital * 100
        
        # Monthly projections (assume 20-22 trading days per month)
        avg_monthly_pnl = avg_daily_pnl * 21
        avg_monthly_return = avg_monthly_pnl / initial_capital * 100
        
        print(f"\n{'Metric':<35} {'Value':>20}")
        print("-" * 55)
        print(f"{'Backtest Period':<35} {total_days:>17} days")
        print(f"{'Total P&L (Actual)':<35} {'₹' + f'{total_pnl:,.0f}':>20}")
        print(f"{'Return (Actual)':<35} {total_pnl/initial_capital*100:>+19.2f}%")
        print(f"{'Win Rate':<35} {overall_win_rate:>19.1f}%")
        print("-" * 55)
        print(f"{'Avg Daily P&L':<35} {'₹' + f'{avg_daily_pnl:,.0f}':>20}")
        print(f"{'Avg Daily Return':<35} {avg_daily_return:>+19.2f}%")
        print("-" * 55)
        print(f"{'PROJECTED Monthly P&L':<35} {'₹' + f'{avg_monthly_pnl:,.0f}':>20}")
        print(f"{'PROJECTED Monthly Return':<35} {avg_monthly_return:>+19.2f}%")
        print("-" * 55)
        print(f"{'PROJECTED Yearly P&L':<35} {'₹' + f'{projected_yearly_pnl:,.0f}':>20}")
        print(f"{'PROJECTED Yearly Return':<35} {projected_yearly_return:>+19.2f}%")
        
        # Monthly projection table
        print("\n" + "=" * 80)
        print("PROJECTED MONTHLY PERFORMANCE (12 Months)")
        print("=" * 80)
        
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                  'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        trading_days_per_month = [21, 19, 22, 20, 21, 21, 22, 21, 21, 22, 20, 20]
        
        print(f"\n{'Month':<10} {'Trading Days':>15} {'Projected P&L':>18} {'Projected Return':>18} {'Cumulative':>15}")
        print("-" * 80)
        
        cumulative_pnl = 0
        for i, month in enumerate(months):
            days = trading_days_per_month[i]
            month_pnl = avg_daily_pnl * days
            cumulative_pnl += month_pnl
            month_return = month_pnl / initial_capital * 100
            cumulative_return = cumulative_pnl / initial_capital * 100
            
            print(f"{month:<10} {days:>15} {'₹' + f'{month_pnl:,.0f}':>18} {month_return:>+17.2f}% {'₹' + f'{cumulative_pnl:,.0f}':>15}")
            
        print("-" * 80)
        print(f"{'YEARLY':<10} {sum(trading_days_per_month):>15} {'₹' + f'{cumulative_pnl:,.0f}':>18} {cumulative_pnl/initial_capital*100:>+17.2f}%")
        
        # Risk metrics
        print("\n" + "=" * 80)
        print("RISK METRICS")
        print("=" * 80)
        
        daily_returns = list(results["daily_pnl"].values())
        if daily_returns:
            import statistics
            max_drawdown_day = min(daily_returns)
            best_day = max(daily_returns)
            std_dev = statistics.stdev(daily_returns) if len(daily_returns) > 1 else 0
            
            # Sharpe ratio approximation (assuming 6% risk-free rate)
            risk_free_daily = 0.06 / 250
            sharpe = (avg_daily_return/100 - risk_free_daily) / (std_dev/initial_capital) * (250**0.5) if std_dev > 0 else 0
            
            print(f"\n{'Metric':<35} {'Value':>20}")
            print("-" * 55)
            print(f"{'Best Day P&L':<35} {'₹' + f'{best_day:,.0f}':>20}")
            print(f"{'Worst Day P&L':<35} {'₹' + f'{max_drawdown_day:,.0f}':>20}")
            print(f"{'Daily P&L Std Dev':<35} {'₹' + f'{std_dev:,.0f}':>20}")
            print(f"{'Sharpe Ratio (annualized)':<35} {sharpe:>20.2f}")
            print(f"{'Profit Factor':<35} {results['summary'].get('profit_factor', 0):>20.2f}")
        
    return results


def run_complete_backtest():
    """Run aggressive 5-minute backtest targeting 10-15% daily"""
    
    print("=" * 70)
    print("AGGRESSIVE HYBRID BACKTEST - 5 MINUTE")
    print("Target: 10-15% Daily Profit")
    print("Features: Hybrid Signals, Volume Analysis, Position Scaling")
    print("=" * 70)
    
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=55)).strftime("%Y-%m-%d")
    
    results = {}
    
    # AGGRESSIVE 5-minute backtest with hybrid approach
    print("\n" + "=" * 70)
    print("5-MINUTE AGGRESSIVE MODE")
    print("=" * 70)
    
    engine_5m = RealDataBacktestEngine(
        instrument="NIFTY", 
        timeframe="5m",
        aggressive_mode=True
    )
    results["5m_aggressive"] = engine_5m.run_backtest(
        start_date=start_date,
        end_date=end_date,
        initial_capital=500000,
        risk_per_trade_pct=0.04,  # 4% risk per trade
        daily_target_pct=0.12,   # 12% daily target
        daily_loss_cap_pct=0.08,  # 8% loss cap
        use_hybrid=True,
        position_scaling=True,
        use_options=True,  # Enable OPTIONS trading
        base_iv=14.0,
    )
    
    # Also run standard mode for comparison
    print("\n" + "=" * 70)
    print("5-MINUTE STANDARD MODE (for comparison)")
    print("=" * 70)
    
    engine_5m_std = RealDataBacktestEngine(
        instrument="NIFTY", 
        timeframe="5m",
        aggressive_mode=False
    )
    results["5m_standard"] = engine_5m_std.run_backtest(
        start_date=start_date,
        end_date=end_date,
        initial_capital=500000,
        risk_per_trade_pct=0.02,
        daily_target_pct=0.05,
        daily_loss_cap_pct=0.05,
        use_hybrid=True,
        position_scaling=False,
        use_options=True,  # Enable OPTIONS trading
        base_iv=14.0,
    )
    
    # Final comparison
    print("\n" + "=" * 70)
    print("COMPARISON: AGGRESSIVE vs STANDARD MODE")
    print("=" * 70)
    
    print(f"\n{'Metric':<25} {'Aggressive':>15} {'Standard':>15}")
    print("-" * 55)
    
    for key in ["total_trades", "win_rate", "total_pnl", "profit_factor", "return_pct"]:
        val_agg = results["5m_aggressive"]["summary"].get(key, 0) if "summary" in results["5m_aggressive"] else 0
        val_std = results["5m_standard"]["summary"].get(key, 0) if "summary" in results["5m_standard"] else 0
        
        if key == "total_pnl":
            print(f"{key:<25} {'₹' + f'{int(val_agg):,}':>15} {'₹' + f'{int(val_std):,}':>15}")
        elif key in ["win_rate", "return_pct"]:
            print(f"{key:<25} {str(val_agg) + '%':>15} {str(val_std) + '%':>15}")
        else:
            print(f"{key:<25} {val_agg:>15} {val_std:>15}")
    
    # Daily target comparison        
    print(f"\n{'Daily Target Performance':^55}")
    print("-" * 55)
    
    agg_daily = results["5m_aggressive"]["daily_stats"]
    std_daily = results["5m_standard"]["daily_stats"]
    
    print(f"{'10%+ Days':<25} {agg_daily.get('target_hit_days', 0):>15} {std_daily.get('target_hit_days', 0):>15}")
    print(f"{'Profitable Days':<25} {agg_daily.get('profitable_days', 0):>15} {std_daily.get('profitable_days', 0):>15}")
            
    print("\n" + "=" * 70)
    
    return results


def run_real_options_backtest():
    """
    Run backtest using REAL options prices from NSE Bhavcopy.
    Uses actual historical CE/PE premiums instead of estimated values.
    """
    
    if not REAL_OPTIONS_AVAILABLE:
        print("ERROR: Real options data not available.")
        print("Run: cd data && git clone https://github.com/sajal101agrawal/nse-options-last-5-years.git nse_options_archive")
        return None
    
    print("=" * 80)
    print("BACKTEST WITH REAL OPTIONS DATA")
    print("Using Actual NSE Options Premiums (2020-2025)")
    print("=" * 80)
    
    # Initialize real options data
    options_data = RealOptionsData()
    available_dates = options_data.get_available_dates()
    
    if not available_dates:
        print("No options data available!")
        return None
    
    print(f"Options data available: {available_dates[0]} to {available_dates[-1]}")
    print(f"Total trading days: {len(available_dates)}")
    
    # Use daily NIFTY data from yfinance that overlaps with options data
    print("\nFetching NIFTY spot data...")
    
    # Use full available data range (5 years)
    start_date = available_dates[0]
    end_date = available_dates[-1]
    
    # Fetch spot data
    nifty = yf.download("^NSEI", start=start_date, end=end_date, progress=False)
    nifty = nifty.reset_index()
    # Handle both old and new pandas column formats
    if isinstance(nifty.columns, pd.MultiIndex):
        nifty.columns = [col[0] if col[1] == '' else col[0] for col in nifty.columns]
    nifty = nifty.rename(columns={'Date': 'datetime', 'Adj Close': 'Adj_Close'})
    
    print(f"Spot data: {len(nifty)} days")
    
    # Backtest parameters
    initial_capital = 500000
    risk_per_trade = 0.03  # 3% risk per trade
    lot_size = 50  # NIFTY lot size
    
    # Track results
    trades = []
    daily_pnl = {}
    capital = initial_capital
    
    print("\n" + "=" * 80)
    print("RUNNING BACKTEST WITH REAL OPTIONS PREMIUMS")
    print("=" * 80)
    
    # Process each day
    for idx in range(20, len(nifty)):  # Start after 20 days for indicator warmup
        row = nifty.iloc[idx]
        current_date = row['datetime']
        
        if isinstance(current_date, pd.Timestamp):
            date_str = current_date.strftime('%Y-%m-%d')
        else:
            date_str = str(current_date)[:10]
        
        # Check if we have options data for this date
        if date_str not in available_dates:
            continue
        
        spot_price = row['Close']
        prev_close = nifty.iloc[idx-1]['Close']
        
        # Multiple signal detection
        ma_5 = nifty.iloc[idx-5:idx+1]['Close'].mean()
        ma_9 = nifty.iloc[idx-9:idx+1]['Close'].mean()
        ma_20 = nifty.iloc[idx-20:idx+1]['Close'].mean()
        
        prev_ma_9 = nifty.iloc[idx-10:idx]['Close'].mean()
        prev_ma_20 = nifty.iloc[idx-21:idx-1]['Close'].mean()
        
        # RSI calculation
        closes = nifty.iloc[idx-14:idx+1]['Close']
        deltas = closes.diff()
        gains = deltas.where(deltas > 0, 0).mean()
        losses = (-deltas.where(deltas < 0, 0)).mean()
        rs = gains / losses if losses != 0 else 100
        rsi = 100 - (100 / (1 + rs))
        
        # Daily momentum
        daily_change = (spot_price - prev_close) / prev_close * 100
        
        signal = None
        signal_strength = 0
        
        # Signal 1: 9/20 EMA crossover
        if prev_ma_9 <= prev_ma_20 and ma_9 > ma_20:
            signal = 'long'
            signal_strength += 2
        elif prev_ma_9 >= prev_ma_20 and ma_9 < ma_20:
            signal = 'short'
            signal_strength += 2
        
        # Signal 2: RSI extremes
        if rsi < 30 and daily_change < -1:
            signal = 'long'  # Oversold bounce
            signal_strength += 1
        elif rsi > 70 and daily_change > 1:
            signal = 'short'  # Overbought reversal
            signal_strength += 1
        
        # Signal 3: Strong momentum continuation
        if daily_change > 1.5 and ma_5 > ma_20:
            signal = 'long'
            signal_strength += 1
        elif daily_change < -1.5 and ma_5 < ma_20:
            signal = 'short'
            signal_strength += 1
        
        # Signal 4: Support/Resistance bounce (using recent high/low)
        recent_high = nifty.iloc[idx-10:idx]['High'].max()
        recent_low = nifty.iloc[idx-10:idx]['Low'].min()
        
        if spot_price < recent_low * 1.01 and daily_change > 0:
            signal = 'long'  # Support bounce
            signal_strength += 1
        elif spot_price > recent_high * 0.99 and daily_change < 0:
            signal = 'short'  # Resistance rejection
            signal_strength += 1
        
        if signal:
            # Get REAL option prices
            option_type = 'CE' if signal == 'long' else 'PE'
            option = options_data.get_atm_option(date_str, spot_price, option_type)
            
            if option and option['close'] > 0:
                entry_premium = option['close']
                strike = option['strike']
                
                # Calculate position size based on risk
                risk_amount = capital * risk_per_trade
                lots = max(1, int(risk_amount / (entry_premium * lot_size * 0.5)))  # Max 50% loss on premium
                lots = min(lots, 10)  # Cap at 10 lots
                
                # Simulate next day exit (simple exit strategy)
                if idx + 1 < len(nifty):
                    next_date = nifty.iloc[idx+1]['datetime']
                    if isinstance(next_date, pd.Timestamp):
                        next_date_str = next_date.strftime('%Y-%m-%d')
                    else:
                        next_date_str = str(next_date)[:10]
                    
                    next_spot = nifty.iloc[idx+1]['Close']
                    
                    # Get exit option price
                    exit_option = options_data.get_atm_option(next_date_str, next_spot, option_type)
                    
                    if exit_option and exit_option['strike'] == strike:
                        exit_premium = exit_option['close']
                    else:
                        # Estimate exit premium based on spot movement
                        spot_move = next_spot - spot_price
                        delta = 0.5  # ATM delta
                        if option_type == 'PE':
                            spot_move = -spot_move
                        exit_premium = max(1, entry_premium + spot_move * delta * 0.8)
                    
                    # Calculate P&L
                    pnl_per_lot = (exit_premium - entry_premium) * lot_size
                    total_pnl = pnl_per_lot * lots
                    
                    # Record trade
                    trade = {
                        'date': date_str,
                        'signal': signal,
                        'option_type': option_type,
                        'strike': strike,
                        'entry_premium': entry_premium,
                        'exit_premium': exit_premium,
                        'spot_entry': spot_price,
                        'spot_exit': next_spot,
                        'lots': lots,
                        'pnl': total_pnl,
                        'oi': option['oi'],
                    }
                    trades.append(trade)
                    
                    # Update daily P&L
                    daily_pnl[date_str] = daily_pnl.get(date_str, 0) + total_pnl
                    capital += total_pnl
    
    # Compile results
    print("\n" + "=" * 80)
    print("BACKTEST RESULTS - REAL OPTIONS DATA")
    print("=" * 80)
    
    if not trades:
        print("No trades executed!")
        return None
    
    trades_df = pd.DataFrame(trades)
    
    # Summary stats
    total_trades = len(trades_df)
    winning_trades = len(trades_df[trades_df['pnl'] > 0])
    losing_trades = len(trades_df[trades_df['pnl'] <= 0])
    win_rate = winning_trades / total_trades * 100
    
    total_pnl = trades_df['pnl'].sum()
    avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if winning_trades > 0 else 0
    avg_loss = trades_df[trades_df['pnl'] <= 0]['pnl'].mean() if losing_trades > 0 else 0
    
    gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
    gross_loss = abs(trades_df[trades_df['pnl'] <= 0]['pnl'].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    print(f"\n{'SUMMARY':^70}")
    print("-" * 70)
    print(f"Initial Capital:     ₹{initial_capital:,.0f}")
    print(f"Final Capital:       ₹{capital:,.0f}")
    print(f"Total P&L:           ₹{total_pnl:,.0f}")
    print(f"Return:              {total_pnl/initial_capital*100:+.2f}%")
    print(f"\nTotal Trades:        {total_trades}")
    print(f"Winning Trades:      {winning_trades} ({win_rate:.1f}%)")
    print(f"Losing Trades:       {losing_trades}")
    print(f"Profit Factor:       {profit_factor:.2f}")
    print(f"Avg Win:             ₹{avg_win:,.0f}")
    print(f"Avg Loss:            ₹{avg_loss:,.0f}")
    
    # Monthly breakdown
    trades_df['month'] = pd.to_datetime(trades_df['date']).dt.to_period('M')
    monthly = trades_df.groupby('month').agg({
        'pnl': ['sum', 'count'],
    }).reset_index()
    monthly.columns = ['Month', 'P&L', 'Trades']
    
    print(f"\n{'MONTHLY BREAKDOWN':^70}")
    print("-" * 70)
    print(f"{'Month':<15} {'P&L':>15} {'Return':>12} {'Trades':>10}")
    print("-" * 70)
    
    for _, row in monthly.iterrows():
        pnl = row['P&L']
        return_pct = pnl / initial_capital * 100
        print(f"{str(row['Month']):<15} ₹{pnl:>14,.0f} {return_pct:>+11.2f}% {int(row['Trades']):>10}")
    
    print("-" * 70)
    print(f"{'TOTAL':<15} ₹{total_pnl:>14,.0f} {total_pnl/initial_capital*100:>+11.2f}% {total_trades:>10}")
    
    # Sample trades
    print(f"\n{'SAMPLE TRADES (Last 10)':^70}")
    print("-" * 70)
    print(f"{'Date':<12} {'Type':<5} {'Strike':>8} {'Entry':>8} {'Exit':>8} {'P&L':>12}")
    print("-" * 70)
    for _, t in trades_df.tail(10).iterrows():
        print(f"{t['date']:<12} {t['option_type']:<5} {t['strike']:>8.0f} ₹{t['entry_premium']:>7.2f} ₹{t['exit_premium']:>7.2f} ₹{t['pnl']:>11,.0f}")
    
    return {
        'trades': trades_df,
        'daily_pnl': daily_pnl,
        'summary': {
            'total_pnl': total_pnl,
            'return_pct': total_pnl/initial_capital*100,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
        }
    }


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "yearly":
        run_yearly_backtest()
    elif len(sys.argv) > 1 and sys.argv[1] == "tv":
        run_tv_yearly_backtest()
    elif len(sys.argv) > 1 and sys.argv[1] == "real":
        run_real_options_backtest()
    else:
        run_complete_backtest()
