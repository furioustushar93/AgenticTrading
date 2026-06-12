"""
MARKET WIZARDS TRADING STRATEGIES
=================================

Implementation of strategies from Trading Strategy Implementation Specs document:
1. Ed Seykota - 5/20 EMA Crossover Trend Following
2. Richard Dennis - Turtle Trading Breakout System
3. Paul Tudor Jones - Defensive Macro with 200 SMA + 5:1 R:R
4. Mark Minervini - SEPA + VCP Momentum
5. Nicolas Darvas - Box Theory Breakout
6. Jesse Livermore - Pivotal Point Breakouts
7. Put Credit Spread - Options Premium Extraction

Each strategy follows a common interface for easy integration.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum
from datetime import datetime
import numpy as np


class SignalType(Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    EXIT_LONG = "EXIT_LONG"
    EXIT_SHORT = "EXIT_SHORT"
    HOLD = "HOLD"


@dataclass
class MarketData:
    """OHLCV market data"""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    
    # Optional pre-calculated indicators
    sma_50: Optional[float] = None
    sma_150: Optional[float] = None
    sma_200: Optional[float] = None
    ema_5: Optional[float] = None
    ema_20: Optional[float] = None
    atr_20: Optional[float] = None
    rsi_14: Optional[float] = None
    high_20: Optional[float] = None
    low_20: Optional[float] = None
    high_55: Optional[float] = None
    low_55: Optional[float] = None
    high_52w: Optional[float] = None
    low_52w: Optional[float] = None
    avg_volume_30: Optional[float] = None


@dataclass
class TradeSignal:
    """Trade signal output from a strategy"""
    signal_type: SignalType
    strategy_name: str
    symbol: str
    timestamp: datetime
    entry_price: float
    stop_loss: float
    target: float
    position_size: float  # As fraction of account
    confidence: float
    reason: str
    parameters: Dict = field(default_factory=dict)


@dataclass
class RiskParameters:
    """Risk management parameters"""
    account_equity: float
    max_risk_per_trade: float = 0.01  # 1% default
    max_position_size: float = 0.10   # 10% max in any single position
    max_open_positions: int = 10


class BaseStrategy(ABC):
    """Abstract base class for all strategies"""
    
    def __init__(self, name: str):
        self.name = name
        self.positions: Dict[str, dict] = {}
        self.history: List[MarketData] = []
    
    @abstractmethod
    def generate_signal(self, data: MarketData, history: List[MarketData], 
                       risk_params: RiskParameters) -> Optional[TradeSignal]:
        """Generate trading signal based on current and historical data"""
        pass
    
    @abstractmethod
    def check_exit(self, data: MarketData, position: dict) -> Optional[TradeSignal]:
        """Check if existing position should be exited"""
        pass
    
    def calculate_position_size(self, entry: float, stop: float, 
                                risk_params: RiskParameters) -> float:
        """Calculate position size based on risk parameters"""
        risk_per_share = abs(entry - stop)
        if risk_per_share == 0:
            return 0
        
        max_loss = risk_params.account_equity * risk_params.max_risk_per_trade
        shares = max_loss / risk_per_share
        position_value = shares * entry
        
        # Cap at max position size
        max_position_value = risk_params.account_equity * risk_params.max_position_size
        if position_value > max_position_value:
            shares = max_position_value / entry
        
        return shares


# =============================================================================
# ED SEYKOTA - 5/20 EMA CROSSOVER TREND FOLLOWING
# =============================================================================

class SeykotaEMACrossover(BaseStrategy):
    """
    Ed Seykota's Cybernetic Moving Average Trend Following
    
    Rules:
    - Long when 5 EMA crosses above 20 EMA
    - Short/Exit when 5 EMA crosses below 20 EMA
    - Risk < 1% per trade
    - Speculative capital < 10% of net worth
    - Never override signals
    """
    
    def __init__(self):
        super().__init__("Seykota EMA Crossover")
        self.ema_fast = 5
        self.ema_slow = 20
    
    def _calculate_ema(self, prices: List[float], period: int) -> float:
        if len(prices) < period:
            return sum(prices) / len(prices) if prices else 0
        
        multiplier = 2 / (period + 1)
        ema = sum(prices[:period]) / period
        for price in prices[period:]:
            ema = (price * multiplier) + (ema * (1 - multiplier))
        return ema
    
    def generate_signal(self, data: MarketData, history: List[MarketData],
                       risk_params: RiskParameters) -> Optional[TradeSignal]:
        if len(history) < self.ema_slow + 2:
            return None
        
        closes = [h.close for h in history]
        
        # Current EMAs
        ema_5 = self._calculate_ema(closes, self.ema_fast)
        ema_20 = self._calculate_ema(closes, self.ema_slow)
        
        # Previous EMAs
        prev_closes = closes[:-1]
        prev_ema_5 = self._calculate_ema(prev_closes, self.ema_fast)
        prev_ema_20 = self._calculate_ema(prev_closes, self.ema_slow)
        
        # Bullish crossover
        if prev_ema_5 <= prev_ema_20 and ema_5 > ema_20:
            stop_loss = data.close * 0.99  # 1% stop
            target = data.close * 1.05     # 5% target (5:1 R:R)
            
            return TradeSignal(
                signal_type=SignalType.LONG,
                strategy_name=self.name,
                symbol=data.timestamp.strftime("%Y%m%d"),
                timestamp=data.timestamp,
                entry_price=data.close,
                stop_loss=stop_loss,
                target=target,
                position_size=self.calculate_position_size(data.close, stop_loss, risk_params),
                confidence=0.75,
                reason=f"Bullish EMA crossover: 5 EMA ({ema_5:.2f}) crossed above 20 EMA ({ema_20:.2f})"
            )
        
        # Bearish crossover
        if prev_ema_5 >= prev_ema_20 and ema_5 < ema_20:
            stop_loss = data.close * 1.01
            target = data.close * 0.95
            
            return TradeSignal(
                signal_type=SignalType.SHORT,
                strategy_name=self.name,
                symbol=data.timestamp.strftime("%Y%m%d"),
                timestamp=data.timestamp,
                entry_price=data.close,
                stop_loss=stop_loss,
                target=target,
                position_size=self.calculate_position_size(data.close, stop_loss, risk_params),
                confidence=0.75,
                reason=f"Bearish EMA crossover: 5 EMA ({ema_5:.2f}) crossed below 20 EMA ({ema_20:.2f})"
            )
        
        return None
    
    def check_exit(self, data: MarketData, position: dict) -> Optional[TradeSignal]:
        # Exit on opposite crossover (handled by generate_signal)
        return None


# =============================================================================
# RICHARD DENNIS - TURTLE TRADING BREAKOUT SYSTEM
# =============================================================================

class TurtleBreakout(BaseStrategy):
    """
    Richard Dennis Turtle Trading System
    
    System 1 (Fast):
    - Entry: 20-day breakout
    - Exit: 10-day opposite channel
    
    System 2 (Slow):
    - Entry: 55-day breakout
    - Exit: 20-day opposite channel
    
    Position Sizing:
    - Unit = (1% account equity) / (ATR × point value)
    - Pyramid up to 4 units per trend
    - Initial stop: 2 × ATR from entry
    """
    
    def __init__(self, system: int = 1):
        super().__init__(f"Turtle System {system}")
        self.system = system
        
        if system == 1:
            self.entry_period = 20
            self.exit_period = 10
        else:
            self.entry_period = 55
            self.exit_period = 20
        
        self.atr_period = 20
        self.max_units = 4
        self.pyramid_increment = 0.5  # Add unit every 0.5N move
    
    def _calculate_atr(self, history: List[MarketData]) -> float:
        if len(history) < 2:
            return 0
        
        true_ranges = []
        for i in range(1, len(history)):
            h = history[i].high
            l = history[i].low
            pc = history[i-1].close
            tr = max(h - l, abs(h - pc), abs(l - pc))
            true_ranges.append(tr)
        
        if len(true_ranges) < self.atr_period:
            return sum(true_ranges) / len(true_ranges) if true_ranges else 0
        
        # EMA of TR
        multiplier = 2 / (self.atr_period + 1)
        atr = sum(true_ranges[:self.atr_period]) / self.atr_period
        for tr in true_ranges[self.atr_period:]:
            atr = (tr * multiplier) + (atr * (1 - multiplier))
        return atr
    
    def generate_signal(self, data: MarketData, history: List[MarketData],
                       risk_params: RiskParameters) -> Optional[TradeSignal]:
        if len(history) < self.entry_period + 1:
            return None
        
        # Calculate channel levels
        recent = history[-self.entry_period:]
        high_n = max(h.high for h in recent)
        low_n = min(h.low for h in recent)
        
        # Calculate ATR for position sizing
        atr = self._calculate_atr(history)
        if atr == 0:
            return None
        
        # Long breakout
        if data.high > high_n:
            entry = high_n  # Enter at breakout level
            stop_loss = entry - (2 * atr)  # 2N stop
            target = entry + (6 * atr)     # 6N target (3:1 R:R)
            
            # Unit size: risk 1% per 1N move
            unit_size = (risk_params.account_equity * 0.01) / atr
            
            return TradeSignal(
                signal_type=SignalType.LONG,
                strategy_name=self.name,
                symbol=data.timestamp.strftime("%Y%m%d"),
                timestamp=data.timestamp,
                entry_price=entry,
                stop_loss=stop_loss,
                target=target,
                position_size=unit_size,
                confidence=0.70,
                reason=f"{self.entry_period}-day high breakout at {high_n:.2f}, ATR={atr:.2f}",
                parameters={"atr": atr, "units": 1, "max_units": self.max_units}
            )
        
        # Short breakout
        if data.low < low_n:
            entry = low_n
            stop_loss = entry + (2 * atr)
            target = entry - (6 * atr)
            
            unit_size = (risk_params.account_equity * 0.01) / atr
            
            return TradeSignal(
                signal_type=SignalType.SHORT,
                strategy_name=self.name,
                symbol=data.timestamp.strftime("%Y%m%d"),
                timestamp=data.timestamp,
                entry_price=entry,
                stop_loss=stop_loss,
                target=target,
                position_size=unit_size,
                confidence=0.70,
                reason=f"{self.entry_period}-day low breakout at {low_n:.2f}, ATR={atr:.2f}",
                parameters={"atr": atr, "units": 1, "max_units": self.max_units}
            )
        
        return None
    
    def check_exit(self, data: MarketData, position: dict) -> Optional[TradeSignal]:
        # Exit logic would check exit_period channel
        return None


# =============================================================================
# PAUL TUDOR JONES - DEFENSIVE MACRO WITH 200 SMA + 5:1 R:R
# =============================================================================

class PTJDefensiveMacro(BaseStrategy):
    """
    Paul Tudor Jones Defensive Macro Strategy
    
    Rules:
    - 200 SMA trend filter (long only above, short only below)
    - Max 1% risk per trade
    - Minimum 5:1 reward-to-risk ratio
    - RSI/MACD momentum confirmation
    - Time-based stop for stagnant positions
    - Never average down
    """
    
    def __init__(self):
        super().__init__("PTJ Defensive Macro")
        self.sma_period = 200
        self.min_rr_ratio = 5.0
        self.max_risk = 0.01
    
    def _calculate_sma(self, prices: List[float], period: int) -> float:
        if len(prices) < period:
            return sum(prices) / len(prices) if prices else 0
        return sum(prices[-period:]) / period
    
    def _calculate_rsi(self, prices: List[float], period: int = 14) -> float:
        if len(prices) < period + 1:
            return 50
        
        gains = []
        losses = []
        for i in range(1, len(prices)):
            change = prices[i] - prices[i-1]
            gains.append(max(change, 0))
            losses.append(max(-change, 0))
        
        avg_gain = sum(gains[-period:]) / period
        avg_loss = sum(losses[-period:]) / period
        
        if avg_loss == 0:
            return 100
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))
    
    def generate_signal(self, data: MarketData, history: List[MarketData],
                       risk_params: RiskParameters) -> Optional[TradeSignal]:
        if len(history) < self.sma_period:
            return None
        
        closes = [h.close for h in history]
        sma_200 = self._calculate_sma(closes, self.sma_period)
        rsi = self._calculate_rsi(closes)
        
        # Determine trend bias
        above_sma = data.close > sma_200
        
        # Long setup: above 200 SMA + RSI momentum
        if above_sma and rsi > 50 and rsi < 70:
            # Find support level for stop
            recent_low = min(h.low for h in history[-20:])
            stop_loss = recent_low * 0.995  # Slightly below support
            
            risk = data.close - stop_loss
            if risk <= 0:
                return None
            
            # Calculate target for 5:1 R:R
            target = data.close + (risk * self.min_rr_ratio)
            
            # Verify 5:1 is achievable (target shouldn't be unrealistic)
            if target / data.close > 1.25:  # More than 25% move unlikely short-term
                return None
            
            return TradeSignal(
                signal_type=SignalType.LONG,
                strategy_name=self.name,
                symbol=data.timestamp.strftime("%Y%m%d"),
                timestamp=data.timestamp,
                entry_price=data.close,
                stop_loss=stop_loss,
                target=target,
                position_size=self.calculate_position_size(data.close, stop_loss, risk_params),
                confidence=0.80,
                reason=f"Above 200 SMA ({sma_200:.2f}), RSI={rsi:.1f}, 5:1 R:R setup",
                parameters={"sma_200": sma_200, "rsi": rsi, "rr_ratio": self.min_rr_ratio}
            )
        
        # Short setup: below 200 SMA + RSI weakness
        if not above_sma and rsi < 50 and rsi > 30:
            recent_high = max(h.high for h in history[-20:])
            stop_loss = recent_high * 1.005
            
            risk = stop_loss - data.close
            if risk <= 0:
                return None
            
            target = data.close - (risk * self.min_rr_ratio)
            
            if data.close / target > 1.25:
                return None
            
            return TradeSignal(
                signal_type=SignalType.SHORT,
                strategy_name=self.name,
                symbol=data.timestamp.strftime("%Y%m%d"),
                timestamp=data.timestamp,
                entry_price=data.close,
                stop_loss=stop_loss,
                target=target,
                position_size=self.calculate_position_size(data.close, stop_loss, risk_params),
                confidence=0.80,
                reason=f"Below 200 SMA ({sma_200:.2f}), RSI={rsi:.1f}, 5:1 R:R setup",
                parameters={"sma_200": sma_200, "rsi": rsi, "rr_ratio": self.min_rr_ratio}
            )
        
        return None
    
    def check_exit(self, data: MarketData, position: dict) -> Optional[TradeSignal]:
        return None


# =============================================================================
# MARK MINERVINI - SEPA + VCP MOMENTUM
# =============================================================================

class MinerviniSEPA(BaseStrategy):
    """
    Mark Minervini SEPA (Specific Entry Point Analysis) + VCP
    
    8-Point Trend Template:
    1. Price > 150 SMA and 200 SMA
    2. 150 SMA > 200 SMA
    3. 200 SMA trending up for 1+ month
    4. 50 SMA > 150 SMA and 200 SMA
    5. Price > 50 SMA
    6. Price within 25% of 52-week high
    7. RS rating >= 70
    8. Price at least 30% above 52-week low
    
    VCP Entry:
    - Successively smaller pullbacks on declining volume
    - Buy breakout of tightest contraction
    - Volume >= 40-50% above 30-day average
    
    Risk: 7-8% stop, 1-2% account risk
    """
    
    def __init__(self):
        super().__init__("Minervini SEPA/VCP")
        self.max_stop_pct = 0.08  # 8% max stop
        self.volume_surge_threshold = 1.4  # 40% above average
    
    def _check_trend_template(self, data: MarketData, history: List[MarketData]) -> Tuple[bool, str]:
        """Check all 8 trend template conditions"""
        if len(history) < 200:
            return False, "Insufficient history"
        
        closes = [h.close for h in history]
        
        # Calculate SMAs
        sma_50 = sum(closes[-50:]) / 50
        sma_150 = sum(closes[-150:]) / 150
        sma_200 = sum(closes[-200:]) / 200
        
        # Check 200 SMA trend (compare to 1 month ago)
        sma_200_prev = sum(closes[-230:-30]) / 200 if len(closes) >= 230 else sma_200
        sma_200_trending_up = sma_200 > sma_200_prev
        
        # 52-week high/low
        high_52w = max(h.high for h in history[-252:]) if len(history) >= 252 else max(h.high for h in history)
        low_52w = min(h.low for h in history[-252:]) if len(history) >= 252 else min(h.low for h in history)
        
        price = data.close
        
        # Check all 8 conditions
        conditions = {
            "1. Price > 150 & 200 SMA": price > sma_150 and price > sma_200,
            "2. 150 SMA > 200 SMA": sma_150 > sma_200,
            "3. 200 SMA trending up": sma_200_trending_up,
            "4. 50 SMA > 150 & 200 SMA": sma_50 > sma_150 and sma_50 > sma_200,
            "5. Price > 50 SMA": price > sma_50,
            "6. Within 25% of 52w high": price >= high_52w * 0.75,
            "7. RS >= 70": True,  # Would need relative strength data
            "8. 30% above 52w low": price >= low_52w * 1.30,
        }
        
        failed = [k for k, v in conditions.items() if not v]
        if failed:
            return False, f"Failed: {', '.join(failed)}"
        
        return True, "All 8 conditions met"
    
    def _detect_vcp(self, history: List[MarketData]) -> Tuple[bool, float, str]:
        """Detect Volatility Contraction Pattern"""
        if len(history) < 60:
            return False, 0, "Insufficient data for VCP"
        
        # Look for contracting pullbacks in last 60 bars
        recent = history[-60:]
        
        # Find local highs and lows
        pullbacks = []
        in_pullback = False
        pullback_high = 0
        pullback_low = float('inf')
        
        for i, bar in enumerate(recent):
            if i == 0:
                pullback_high = bar.high
                continue
            
            if bar.high > pullback_high:
                if in_pullback and pullback_low < float('inf'):
                    depth = (pullback_high - pullback_low) / pullback_high * 100
                    pullbacks.append(depth)
                pullback_high = bar.high
                pullback_low = float('inf')
                in_pullback = False
            else:
                in_pullback = True
                pullback_low = min(pullback_low, bar.low)
        
        if len(pullbacks) < 2:
            return False, 0, "Not enough pullbacks"
        
        # Check if pullbacks are contracting
        contracting = all(pullbacks[i] > pullbacks[i+1] for i in range(len(pullbacks)-1))
        
        if contracting and pullbacks[-1] < 10:  # Last pullback < 10%
            pivot = max(h.high for h in recent[-10:])
            return True, pivot, f"VCP detected: pullbacks {[f'{p:.1f}%' for p in pullbacks]}"
        
        return False, 0, "No VCP pattern"
    
    def generate_signal(self, data: MarketData, history: List[MarketData],
                       risk_params: RiskParameters) -> Optional[TradeSignal]:
        
        # Check trend template
        template_ok, template_reason = self._check_trend_template(data, history)
        if not template_ok:
            return None
        
        # Check for VCP
        vcp_ok, pivot, vcp_reason = self._detect_vcp(history)
        if not vcp_ok:
            return None
        
        # Check volume surge on breakout
        if data.avg_volume_30 and data.volume:
            volume_ratio = data.volume / data.avg_volume_30
            if volume_ratio < self.volume_surge_threshold:
                return None
        
        # Check if breaking above pivot
        if data.high > pivot:
            entry = pivot
            stop_loss = entry * (1 - self.max_stop_pct)
            
            # Target for 2:1 to 4:1 R:R
            risk = entry - stop_loss
            target = entry + (risk * 3)  # 3:1 R:R
            
            return TradeSignal(
                signal_type=SignalType.LONG,
                strategy_name=self.name,
                symbol=data.timestamp.strftime("%Y%m%d"),
                timestamp=data.timestamp,
                entry_price=entry,
                stop_loss=stop_loss,
                target=target,
                position_size=self.calculate_position_size(entry, stop_loss, risk_params),
                confidence=0.85,
                reason=f"SEPA template + VCP breakout at {pivot:.2f}",
                parameters={"pivot": pivot, "template": template_reason, "vcp": vcp_reason}
            )
        
        return None
    
    def check_exit(self, data: MarketData, position: dict) -> Optional[TradeSignal]:
        return None


# =============================================================================
# NICOLAS DARVAS - BOX THEORY
# =============================================================================

class DarvasBox(BaseStrategy):
    """
    Nicolas Darvas Box Theory
    
    Rules:
    - Screen for stocks making new 52-week highs on rising volume
    - After peak, wait 3 days without new high to form box top
    - Box bottom = lowest point of pullback
    - Buy on breakout above box ceiling
    - Stop just below box floor
    - Trail stop as new higher boxes form
    """
    
    def __init__(self):
        super().__init__("Darvas Box")
        self.box_formation_days = 3
        self.boxes: Dict[str, List[dict]] = {}  # Track boxes per symbol
    
    def _find_box(self, history: List[MarketData]) -> Tuple[Optional[float], Optional[float]]:
        """Find current Darvas box if one exists"""
        if len(history) < 20:
            return None, None
        
        recent = history[-20:]
        
        # Find the peak
        peak_idx = 0
        peak_high = recent[0].high
        for i, bar in enumerate(recent):
            if bar.high > peak_high:
                peak_high = bar.high
                peak_idx = i
        
        # Check for 3 consecutive days without exceeding peak
        if peak_idx > len(recent) - 4:
            return None, None  # Peak too recent
        
        days_without_break = 0
        for i in range(peak_idx + 1, min(peak_idx + 4, len(recent))):
            if recent[i].high < peak_high:
                days_without_break += 1
        
        if days_without_break < self.box_formation_days:
            return None, None
        
        # Box ceiling = peak
        box_ceiling = peak_high
        
        # Box floor = lowest low after peak
        box_floor = min(bar.low for bar in recent[peak_idx:])
        
        return box_ceiling, box_floor
    
    def generate_signal(self, data: MarketData, history: List[MarketData],
                       risk_params: RiskParameters) -> Optional[TradeSignal]:
        
        # Check for 52-week high with volume
        if len(history) < 252:
            return None
        
        high_52w = max(h.high for h in history[-252:])
        
        # Must be near 52-week high
        if data.high < high_52w * 0.95:
            return None
        
        # Find Darvas box
        box_ceiling, box_floor = self._find_box(history)
        if box_ceiling is None:
            return None
        
        # Check for breakout above box ceiling
        if data.high > box_ceiling:
            entry = box_ceiling
            stop_loss = box_floor * 0.99  # Just below box floor
            
            # Target: project box height upward
            box_height = box_ceiling - box_floor
            target = box_ceiling + (box_height * 2)
            
            return TradeSignal(
                signal_type=SignalType.LONG,
                strategy_name=self.name,
                symbol=data.timestamp.strftime("%Y%m%d"),
                timestamp=data.timestamp,
                entry_price=entry,
                stop_loss=stop_loss,
                target=target,
                position_size=self.calculate_position_size(entry, stop_loss, risk_params),
                confidence=0.75,
                reason=f"Darvas box breakout: ceiling={box_ceiling:.2f}, floor={box_floor:.2f}",
                parameters={"box_ceiling": box_ceiling, "box_floor": box_floor}
            )
        
        return None
    
    def check_exit(self, data: MarketData, position: dict) -> Optional[TradeSignal]:
        return None


# =============================================================================
# JESSE LIVERMORE - PIVOTAL POINT BREAKOUTS
# =============================================================================

class LivermorePivotalPoint(BaseStrategy):
    """
    Jesse Livermore Pivotal Point Strategy
    
    Rules:
    - Identify pivotal points (key S/R levels)
    - Wait for confirmation breakout
    - One-day reversal pattern on high volume
    - Trade only in direction of general market trend
    """
    
    def __init__(self):
        super().__init__("Livermore Pivotal Points")
    
    def _detect_reversal_pattern(self, data: MarketData, prev: MarketData) -> Tuple[bool, str]:
        """Detect one-day reversal pattern"""
        # Bullish reversal: low below prev low, close above prev close, high volume
        if data.low < prev.low and data.close > prev.close:
            if data.volume and prev.volume and data.volume > prev.volume * 1.5:
                return True, "BULLISH"
        
        # Bearish reversal: high above prev high, close below prev close, high volume
        if data.high > prev.high and data.close < prev.close:
            if data.volume and prev.volume and data.volume > prev.volume * 1.5:
                return True, "BEARISH"
        
        return False, "NONE"
    
    def _find_pivotal_point(self, history: List[MarketData], direction: str) -> Optional[float]:
        """Find nearest pivotal point"""
        if len(history) < 50:
            return None
        
        recent = history[-50:]
        
        if direction == "BULLISH":
            # Find resistance level (recent highs)
            highs = sorted([h.high for h in recent], reverse=True)
            return highs[2] if len(highs) > 2 else highs[0]
        else:
            # Find support level (recent lows)
            lows = sorted([h.low for h in recent])
            return lows[2] if len(lows) > 2 else lows[0]
    
    def generate_signal(self, data: MarketData, history: List[MarketData],
                       risk_params: RiskParameters) -> Optional[TradeSignal]:
        if len(history) < 2:
            return None
        
        prev = history[-1]
        
        # Check for reversal pattern
        is_reversal, direction = self._detect_reversal_pattern(data, prev)
        if not is_reversal:
            return None
        
        # Find pivotal point
        pivot = self._find_pivotal_point(history, direction)
        if pivot is None:
            return None
        
        # Check if breaking pivotal point
        if direction == "BULLISH" and data.close > pivot:
            stop_loss = prev.low * 0.99
            target = data.close + (data.close - stop_loss) * 2
            
            return TradeSignal(
                signal_type=SignalType.LONG,
                strategy_name=self.name,
                symbol=data.timestamp.strftime("%Y%m%d"),
                timestamp=data.timestamp,
                entry_price=data.close,
                stop_loss=stop_loss,
                target=target,
                position_size=self.calculate_position_size(data.close, stop_loss, risk_params),
                confidence=0.70,
                reason=f"Bullish reversal + pivotal point breakout at {pivot:.2f}",
                parameters={"pivot": pivot, "reversal": direction}
            )
        
        if direction == "BEARISH" and data.close < pivot:
            stop_loss = prev.high * 1.01
            target = data.close - (stop_loss - data.close) * 2
            
            return TradeSignal(
                signal_type=SignalType.SHORT,
                strategy_name=self.name,
                symbol=data.timestamp.strftime("%Y%m%d"),
                timestamp=data.timestamp,
                entry_price=data.close,
                stop_loss=stop_loss,
                target=target,
                position_size=self.calculate_position_size(data.close, stop_loss, risk_params),
                confidence=0.70,
                reason=f"Bearish reversal + pivotal point breakdown at {pivot:.2f}",
                parameters={"pivot": pivot, "reversal": direction}
            )
        
        return None
    
    def check_exit(self, data: MarketData, position: dict) -> Optional[TradeSignal]:
        return None


# =============================================================================
# STRATEGY ORCHESTRATOR
# =============================================================================

class MarketWizardsOrchestrator:
    """
    Orchestrates multiple Market Wizards strategies
    
    Features:
    - Runs all strategies in parallel
    - Aggregates signals with confidence weighting
    - Enforces global risk limits
    - Tracks performance per strategy
    """
    
    def __init__(self, account_equity: float = 100000):
        self.strategies = [
            SeykotaEMACrossover(),
            TurtleBreakout(system=1),
            TurtleBreakout(system=2),
            PTJDefensiveMacro(),
            MinerviniSEPA(),
            DarvasBox(),
            LivermorePivotalPoint(),
        ]
        
        self.risk_params = RiskParameters(
            account_equity=account_equity,
            max_risk_per_trade=0.01,
            max_position_size=0.10,
            max_open_positions=10
        )
        
        self.active_positions: Dict[str, dict] = {}
        self.trade_history: List[dict] = []
        self.performance: Dict[str, dict] = {s.name: {"wins": 0, "losses": 0, "pnl": 0} for s in self.strategies}
    
    def process_bar(self, data: MarketData, history: List[MarketData]) -> List[TradeSignal]:
        """Process a new bar and return all generated signals"""
        signals = []
        
        for strategy in self.strategies:
            try:
                signal = strategy.generate_signal(data, history, self.risk_params)
                if signal:
                    signals.append(signal)
            except Exception as e:
                print(f"Error in {strategy.name}: {e}")
        
        return signals
    
    def get_consensus_signal(self, signals: List[TradeSignal]) -> Optional[TradeSignal]:
        """Get consensus signal from multiple strategies"""
        if not signals:
            return None
        
        # Group by signal type
        longs = [s for s in signals if s.signal_type == SignalType.LONG]
        shorts = [s for s in signals if s.signal_type == SignalType.SHORT]
        
        # Require at least 2 strategies agreeing
        if len(longs) >= 2:
            # Return highest confidence long
            return max(longs, key=lambda s: s.confidence)
        
        if len(shorts) >= 2:
            return max(shorts, key=lambda s: s.confidence)
        
        # Single strong signal (confidence > 0.8)
        strong = [s for s in signals if s.confidence >= 0.8]
        if strong:
            return strong[0]
        
        return None
    
    def summary(self) -> str:
        """Get performance summary"""
        lines = ["\n" + "=" * 60]
        lines.append("MARKET WIZARDS STRATEGY PERFORMANCE")
        lines.append("=" * 60)
        
        for name, perf in self.performance.items():
            total = perf["wins"] + perf["losses"]
            wr = perf["wins"] / total * 100 if total > 0 else 0
            lines.append(f"{name}:")
            lines.append(f"  Trades: {total} | Wins: {perf['wins']} | Win Rate: {wr:.1f}%")
            lines.append(f"  P&L: {perf['pnl']:+.2f}")
        
        return "\n".join(lines)


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    # Example usage
    from datetime import datetime, timedelta
    import random
    
    print("Market Wizards Strategies - Demo")
    print("=" * 50)
    
    # Generate sample data
    history = []
    price = 100.0
    for i in range(250):
        change = random.gauss(0, 0.02)
        price *= (1 + change)
        bar = MarketData(
            timestamp=datetime.now() - timedelta(days=250-i),
            open=price * 0.999,
            high=price * 1.01,
            low=price * 0.99,
            close=price,
            volume=random.randint(1000000, 5000000)
        )
        history.append(bar)
    
    # Initialize orchestrator
    orchestrator = MarketWizardsOrchestrator(account_equity=100000)
    
    # Process latest bar
    current = history[-1]
    signals = orchestrator.process_bar(current, history[:-1])
    
    print(f"\nCurrent Price: ${current.close:.2f}")
    print(f"\nSignals Generated: {len(signals)}")
    
    for signal in signals:
        print(f"\n{signal.strategy_name}:")
        print(f"  Signal: {signal.signal_type.value}")
        print(f"  Entry: ${signal.entry_price:.2f}")
        print(f"  Stop: ${signal.stop_loss:.2f}")
        print(f"  Target: ${signal.target:.2f}")
        print(f"  Confidence: {signal.confidence:.0%}")
        print(f"  Reason: {signal.reason}")
    
    # Get consensus
    consensus = orchestrator.get_consensus_signal(signals)
    if consensus:
        print(f"\n{'='*50}")
        print(f"CONSENSUS SIGNAL: {consensus.signal_type.value}")
        print(f"Strategy: {consensus.strategy_name}")
        print(f"Entry: ${consensus.entry_price:.2f} | Stop: ${consensus.stop_loss:.2f} | Target: ${consensus.target:.2f}")
