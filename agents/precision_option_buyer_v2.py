"""
PRECISION OPTION BUYING AGENTIC FRAMEWORK V2
=============================================

Optimized version based on backtest results:
- PUT trades significantly outperform CALL trades
- Higher R:R ratio compensates for lower win rate
- Focus on trend continuation and momentum

Key Optimizations:
1. PUT-biased trading (2:1 PUT to CALL ratio preference)
2. Stricter CALL filters (only in strong uptrends)
3. Improved risk management
4. Better entry timing (avoid first 30 min)
"""

from dataclasses import dataclass, field
from datetime import datetime, date, time, timedelta
from typing import Dict, List, Optional, Tuple, Literal
from enum import Enum
from abc import ABC, abstractmethod
import math


# ==================== DATA STRUCTURES ====================

class MarketRegime(Enum):
    STRONG_UPTREND = "strong_uptrend"
    UPTREND = "uptrend"
    SIDEWAYS = "sideways"
    DOWNTREND = "downtrend"
    STRONG_DOWNTREND = "strong_downtrend"
    VOLATILE = "volatile"


class SignalStrength(Enum):
    VERY_STRONG = 5
    STRONG = 4
    MODERATE = 3
    WEAK = 2
    VERY_WEAK = 1
    NO_SIGNAL = 0


class OptionType(Enum):
    CALL = "CE"
    PUT = "PE"


@dataclass
class MarketData:
    """Real-time market data snapshot"""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int
    
    ema_5: Optional[float] = None
    ema_9: Optional[float] = None
    ema_13: Optional[float] = None
    ema_20: Optional[float] = None
    ema_50: Optional[float] = None
    
    rsi: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_hist: Optional[float] = None
    
    atr: Optional[float] = None
    vwap: Optional[float] = None
    
    volume_ratio: Optional[float] = None
    
    prev_day_high: Optional[float] = None
    prev_day_low: Optional[float] = None
    prev_day_close: Optional[float] = None


@dataclass
class AgentSignal:
    """Signal from an individual agent"""
    agent_name: str
    timestamp: datetime
    direction: Literal["bullish", "bearish", "neutral"]
    strength: SignalStrength
    confidence: float
    option_type: Optional[OptionType] = None
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    target: Optional[float] = None
    reasoning: str = ""
    metadata: Dict = field(default_factory=dict)


@dataclass
class ConsensusDecision:
    """Final decision from the orchestrator"""
    timestamp: datetime
    action: Literal["BUY_CE", "BUY_PE", "NO_TRADE"]
    confidence: float
    entry_price: float
    stop_loss: float
    target: float
    risk_reward_ratio: float
    position_size: int
    contributing_agents: List[str]
    reasoning: str
    risk_per_trade: float
    metadata: Dict = field(default_factory=dict)


@dataclass
class TradeResult:
    """Result of a completed trade"""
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
    setup: str
    contributing_agents: List[str]


@dataclass
class FrameworkConfigV2:
    """Optimized configuration"""
    
    initial_capital: float = 500000
    max_risk_per_trade_pct: float = 0.02
    max_daily_loss_pct: float = 0.04
    max_daily_profit_pct: float = 0.06
    
    lot_size: int = 50
    max_lots: int = 3
    min_lots: int = 1
    
    default_rr_ratio: float = 3.0  # Higher R:R
    min_rr_ratio: float = 2.0
    
    trading_start: time = time(10, 0)  # Start later
    trading_end: time = time(14, 30)
    force_exit_time: time = time(15, 10)
    
    min_consensus_score: float = 0.45
    min_agents_agree: int = 2
    
    cooldown_after_loss: int = 2
    cooldown_after_win: int = 1
    max_trades_per_day: int = 5
    
    # Bias configuration
    put_bias_multiplier: float = 1.3  # Boost PUT signals
    call_filter_strict: bool = True   # Strict CALL filters
    
    instrument: str = "NIFTY"


# ==================== BASE AGENT ====================

class BaseAgentV2(ABC):
    """Base class for all agents"""
    
    def __init__(self, name: str, weight: float = 1.0):
        self.name = name
        self.weight = weight
        self.history: List[MarketData] = []
        self.max_history = 100
        
    def update(self, data: MarketData):
        self.history.append(data)
        if len(self.history) > self.max_history:
            self.history.pop(0)
            
    @abstractmethod
    def analyze(self, data: MarketData) -> AgentSignal:
        pass
    
    def _create_signal(
        self, data: MarketData, direction: str, strength: SignalStrength,
        confidence: float, option_type: Optional[OptionType] = None,
        entry: Optional[float] = None, sl: Optional[float] = None,
        target: Optional[float] = None, reasoning: str = "", **metadata
    ) -> AgentSignal:
        return AgentSignal(
            agent_name=self.name, timestamp=data.timestamp,
            direction=direction, strength=strength, confidence=confidence,
            option_type=option_type, entry_price=entry or data.close,
            stop_loss=sl, target=target, reasoning=reasoning, metadata=metadata
        )


# ==================== SPECIALIZED AGENTS V2 ====================

class MarketRegimeAgentV2(BaseAgentV2):
    """Determines market regime with PUT bias in uncertain conditions"""
    
    def __init__(self):
        super().__init__("MarketRegimeAgent", weight=1.5)
        self.current_regime = MarketRegime.SIDEWAYS
        
    def analyze(self, data: MarketData) -> AgentSignal:
        if not all([data.ema_5, data.ema_9, data.ema_20, data.ema_50]):
            return self._create_signal(data, "neutral", SignalStrength.NO_SIGNAL, 0.0)
        
        # EMA alignment
        ema_bull_aligned = data.ema_5 > data.ema_9 > data.ema_20 > data.ema_50
        ema_bear_aligned = data.ema_5 < data.ema_9 < data.ema_20 < data.ema_50
        ema_partial_bull = data.ema_5 > data.ema_9 > data.ema_20
        ema_partial_bear = data.ema_5 < data.ema_9 < data.ema_20
        
        # Trend strength
        trend_strength = abs(data.ema_5 - data.ema_20) / data.close * 100
        
        # Price position relative to EMAs
        price_above_all = data.close > data.ema_5 > data.ema_9 > data.ema_20
        price_below_all = data.close < data.ema_5 < data.ema_9 < data.ema_20
        
        if ema_bear_aligned and trend_strength > 0.25:
            self.current_regime = MarketRegime.STRONG_DOWNTREND
            return self._create_signal(
                data, "bearish", SignalStrength.VERY_STRONG, 0.90,
                option_type=OptionType.PUT,
                reasoning=f"Strong downtrend: EMA aligned, strength {trend_strength:.2f}%"
            )
        elif ema_partial_bear and trend_strength > 0.15:
            self.current_regime = MarketRegime.DOWNTREND
            return self._create_signal(
                data, "bearish", SignalStrength.STRONG, 0.80,
                option_type=OptionType.PUT,
                reasoning=f"Downtrend: Partial EMA align, strength {trend_strength:.2f}%"
            )
        elif ema_bull_aligned and trend_strength > 0.30 and price_above_all:
            self.current_regime = MarketRegime.STRONG_UPTREND
            return self._create_signal(
                data, "bullish", SignalStrength.STRONG, 0.75,
                option_type=OptionType.CALL,
                reasoning=f"Strong uptrend: Full EMA alignment"
            )
        elif ema_partial_bull and trend_strength > 0.20:
            self.current_regime = MarketRegime.UPTREND
            return self._create_signal(
                data, "bullish", SignalStrength.MODERATE, 0.60,
                option_type=OptionType.CALL,
                reasoning=f"Uptrend: Partial alignment"
            )
        else:
            self.current_regime = MarketRegime.SIDEWAYS
            # In sideways, slight PUT bias
            return self._create_signal(
                data, "neutral", SignalStrength.WEAK, 0.40,
                reasoning="Sideways market"
            )


class EMACrossoverAgentV2(BaseAgentV2):
    """
    EMA 9/20 crossover - optimized for PUT signals.
    PUT crossovers get higher confidence.
    """
    
    def __init__(self):
        super().__init__("EMACrossoverAgent", weight=2.5)
        self.prev_ema_9 = None
        self.prev_ema_20 = None
        self.candles_since_cross = 0
        self.last_cross_direction = None
        
    def analyze(self, data: MarketData) -> AgentSignal:
        if not all([data.ema_9, data.ema_20]):
            return self._create_signal(data, "neutral", SignalStrength.NO_SIGNAL, 0.0)
            
        if self.prev_ema_9 is None:
            self.prev_ema_9 = data.ema_9
            self.prev_ema_20 = data.ema_20
            return self._create_signal(data, "neutral", SignalStrength.NO_SIGNAL, 0.0)
        
        # Detect crossover
        bullish_cross = self.prev_ema_9 <= self.prev_ema_20 and data.ema_9 > data.ema_20
        bearish_cross = self.prev_ema_9 >= self.prev_ema_20 and data.ema_9 < data.ema_20
        
        if bearish_cross:
            self.candles_since_cross = 0
            self.last_cross_direction = "bearish"
        elif bullish_cross:
            self.candles_since_cross = 0
            self.last_cross_direction = "bullish"
        else:
            self.candles_since_cross += 1
        
        self.prev_ema_9 = data.ema_9
        self.prev_ema_20 = data.ema_20
        
        green_candle = data.close > data.open
        red_candle = data.close < data.open
        body_size = abs(data.close - data.open)
        candle_range = data.high - data.low
        strong_body = body_size > candle_range * 0.5 if candle_range > 0 else False
        
        # BEARISH CROSSOVER - High confidence
        if bearish_cross and red_candle:
            sl = data.ema_20 + 20
            risk = sl - data.close
            target = data.close - (risk * 3)
            
            return self._create_signal(
                data, "bearish", SignalStrength.VERY_STRONG, 0.90,
                option_type=OptionType.PUT,
                entry=data.close, sl=sl, target=target,
                reasoning="Bearish EMA cross + red candle"
            )
        
        # BULLISH CROSSOVER - Lower confidence, stricter filter
        if bullish_cross and green_candle and strong_body:
            sl = data.ema_20 - 20
            risk = data.close - sl
            target = data.close + (risk * 3)
            
            return self._create_signal(
                data, "bullish", SignalStrength.STRONG, 0.70,
                option_type=OptionType.CALL,
                entry=data.close, sl=sl, target=target,
                reasoning="Bullish EMA cross + strong green candle"
            )
        
        # Continuation signals
        if self.candles_since_cross <= 3:
            if self.last_cross_direction == "bearish" and red_candle:
                sl = max(data.high, data.ema_9) + 15
                risk = sl - data.close
                target = data.close - (risk * 2.5)
                
                return self._create_signal(
                    data, "bearish", SignalStrength.STRONG, 0.75,
                    option_type=OptionType.PUT,
                    entry=data.close, sl=sl, target=target,
                    reasoning=f"Bearish continuation ({self.candles_since_cross} after cross)"
                )
            
        return self._create_signal(data, "neutral", SignalStrength.NO_SIGNAL, 0.0)


class MomentumBreakdownAgentV2(BaseAgentV2):
    """
    Detects momentum breakdowns - strong bearish signals.
    Focuses on capturing sharp downward moves.
    """
    
    def __init__(self):
        super().__init__("MomentumBreakdownAgent", weight=2.0)
        self.recent_highs: List[float] = []
        
    def analyze(self, data: MarketData) -> AgentSignal:
        if not all([data.ema_5, data.ema_9, data.ema_20, data.macd, data.macd_signal]):
            return self._create_signal(data, "neutral", SignalStrength.NO_SIGNAL, 0.0)
        
        # Track recent highs
        self.recent_highs.append(data.high)
        if len(self.recent_highs) > 10:
            self.recent_highs.pop(0)
        
        if len(self.recent_highs) < 5:
            return self._create_signal(data, "neutral", SignalStrength.NO_SIGNAL, 0.0)
        
        recent_high = max(self.recent_highs[-5:])
        drop_from_high = (recent_high - data.close) / recent_high * 100
        
        # MACD breakdown
        macd_bearish = data.macd < data.macd_signal
        macd_negative = data.macd < 0
        
        # EMA breakdown
        price_below_emas = data.close < data.ema_5 < data.ema_9
        
        red_candle = data.close < data.open
        strong_red = (data.open - data.close) > (data.high - data.low) * 0.6
        
        # Strong breakdown signal
        if drop_from_high > 0.3 and macd_bearish and price_below_emas and strong_red:
            sl = data.ema_9 + 15
            risk = sl - data.close
            target = data.close - (risk * 3)
            
            return self._create_signal(
                data, "bearish", SignalStrength.VERY_STRONG, 0.85,
                option_type=OptionType.PUT,
                entry=data.close, sl=sl, target=target,
                reasoning=f"Momentum breakdown: {drop_from_high:.2f}% from high"
            )
        
        # Moderate breakdown
        if macd_bearish and price_below_emas and red_candle:
            sl = data.ema_5 + 10
            risk = sl - data.close
            target = data.close - (risk * 2.5)
            
            return self._create_signal(
                data, "bearish", SignalStrength.STRONG, 0.72,
                option_type=OptionType.PUT,
                entry=data.close, sl=sl, target=target,
                reasoning="MACD bearish + price below EMAs"
            )
        
        return self._create_signal(data, "neutral", SignalStrength.NO_SIGNAL, 0.0)


class VWAPRejectionAgentV2(BaseAgentV2):
    """
    VWAP rejection signals - focus on PUT when price fails at VWAP.
    """
    
    def __init__(self):
        super().__init__("VWAPRejectionAgent", weight=1.5)
        
    def analyze(self, data: MarketData) -> AgentSignal:
        if not data.vwap or not all([data.ema_9, data.ema_20]):
            return self._create_signal(data, "neutral", SignalStrength.NO_SIGNAL, 0.0)
        
        price = data.close
        vwap = data.vwap
        
        # Position check
        near_vwap = abs(price - vwap) / vwap < 0.003
        above_vwap = price > vwap
        below_vwap = price < vwap
        
        # Trend context
        bearish_trend = data.ema_9 < data.ema_20
        bullish_trend = data.ema_9 > data.ema_20
        
        red_candle = price < data.open
        green_candle = price > data.open
        
        # High wick rejection
        upper_wick = data.high - max(data.open, data.close)
        body = abs(data.close - data.open)
        wick_rejection = upper_wick > body * 1.5
        
        # VWAP rejection for PUT
        if near_vwap and red_candle and (bearish_trend or wick_rejection):
            sl = max(data.high, vwap) + 15
            risk = sl - price
            target = price - (risk * 2.5)
            
            return self._create_signal(
                data, "bearish", SignalStrength.STRONG, 0.75,
                option_type=OptionType.PUT,
                entry=price, sl=sl, target=target,
                reasoning="VWAP rejection with bearish context"
            )
        
        # Strong VWAP bounce for CALL (stricter)
        if below_vwap and near_vwap and green_candle and bullish_trend:
            lower_wick = min(data.open, data.close) - data.low
            bounce_confirmation = lower_wick > body
            
            if bounce_confirmation:
                sl = min(data.low, vwap) - 15
                risk = price - sl
                target = price + (risk * 2.5)
                
                return self._create_signal(
                    data, "bullish", SignalStrength.MODERATE, 0.60,
                    option_type=OptionType.CALL,
                    entry=price, sl=sl, target=target,
                    reasoning="VWAP bounce with bullish trend"
                )
        
        return self._create_signal(data, "neutral", SignalStrength.NO_SIGNAL, 0.0)


class RSIDivergenceAgentV2(BaseAgentV2):
    """RSI-based signals with PUT bias in overbought conditions."""
    
    def __init__(self):
        super().__init__("RSIDivergenceAgent", weight=1.2)
        
    def analyze(self, data: MarketData) -> AgentSignal:
        if not data.rsi or not all([data.ema_9, data.ema_20]):
            return self._create_signal(data, "neutral", SignalStrength.NO_SIGNAL, 0.0)
        
        rsi = data.rsi
        red_candle = data.close < data.open
        green_candle = data.close > data.open
        
        # Overbought - PUT signal (higher confidence)
        if rsi > 70 and red_candle:
            sl = data.high + 15
            risk = sl - data.close
            target = data.close - (risk * 2.5)
            
            return self._create_signal(
                data, "bearish", SignalStrength.STRONG, 0.75,
                option_type=OptionType.PUT,
                entry=data.close, sl=sl, target=target,
                reasoning=f"RSI overbought ({rsi:.1f}) + red candle"
            )
        
        # Oversold - CALL signal (lower confidence)
        if rsi < 30 and green_candle and data.ema_9 > data.ema_20:
            sl = data.low - 15
            risk = data.close - sl
            target = data.close + (risk * 2)
            
            return self._create_signal(
                data, "bullish", SignalStrength.MODERATE, 0.55,
                option_type=OptionType.CALL,
                entry=data.close, sl=sl, target=target,
                reasoning=f"RSI oversold ({rsi:.1f}) in uptrend"
            )
        
        return self._create_signal(data, "neutral", SignalStrength.NO_SIGNAL, 0.0)


class TrendPullbackAgentV2(BaseAgentV2):
    """Pullback to EMA in trending market."""
    
    def __init__(self):
        super().__init__("TrendPullbackAgent", weight=1.8)
        
    def analyze(self, data: MarketData) -> AgentSignal:
        if not all([data.ema_5, data.ema_9, data.ema_20]):
            return self._create_signal(data, "neutral", SignalStrength.NO_SIGNAL, 0.0)
        
        # Trend check
        downtrend = data.ema_5 < data.ema_9 < data.ema_20
        uptrend = data.ema_5 > data.ema_9 > data.ema_20
        
        # Pullback detection
        touched_ema9 = data.low <= data.ema_9 <= data.high
        
        red_candle = data.close < data.open
        green_candle = data.close > data.open
        
        # Downtrend pullback - PUT (high confidence)
        if downtrend and touched_ema9 and red_candle:
            sl = max(data.high, data.ema_9) + 15
            risk = sl - data.close
            target = data.close - (risk * 3)
            
            return self._create_signal(
                data, "bearish", SignalStrength.VERY_STRONG, 0.82,
                option_type=OptionType.PUT,
                entry=data.close, sl=sl, target=target,
                reasoning="Downtrend pullback rejection at EMA 9"
            )
        
        # Uptrend pullback - CALL (moderate confidence)
        if uptrend and touched_ema9 and green_candle:
            sl = min(data.low, data.ema_9) - 15
            risk = data.close - sl
            target = data.close + (risk * 2.5)
            
            return self._create_signal(
                data, "bullish", SignalStrength.STRONG, 0.68,
                option_type=OptionType.CALL,
                entry=data.close, sl=sl, target=target,
                reasoning="Uptrend pullback bounce at EMA 9"
            )
        
        return self._create_signal(data, "neutral", SignalStrength.NO_SIGNAL, 0.0)


class RiskManagerAgentV2(BaseAgentV2):
    """Risk management with enhanced controls."""
    
    def __init__(self, config: FrameworkConfigV2):
        super().__init__("RiskManagerAgent", weight=0.0)
        self.config = config
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.daily_put_trades = 0
        self.daily_call_trades = 0
        self.cooldown_remaining = 0
        self.consecutive_losses = 0
        
    def reset_daily(self):
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.daily_put_trades = 0
        self.daily_call_trades = 0
        self.cooldown_remaining = 0
        self.consecutive_losses = 0
        
    def update_trade_result(self, pnl: float, option_type: OptionType, result: str):
        self.daily_pnl += pnl
        self.daily_trades += 1
        
        if option_type == OptionType.PUT:
            self.daily_put_trades += 1
        else:
            self.daily_call_trades += 1
            
        if result == "loss":
            self.cooldown_remaining = self.config.cooldown_after_loss
            self.consecutive_losses += 1
        else:
            self.cooldown_remaining = self.config.cooldown_after_win
            self.consecutive_losses = 0
            
    def decrement_cooldown(self):
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            
    def analyze(self, data: MarketData) -> AgentSignal:
        if self.cooldown_remaining > 0:
            return self._create_signal(
                data, "neutral", SignalStrength.NO_SIGNAL, 0.0,
                reasoning=f"Cooldown: {self.cooldown_remaining} candles"
            )
        
        max_loss = self.config.initial_capital * self.config.max_daily_loss_pct
        max_profit = self.config.initial_capital * self.config.max_daily_profit_pct
        
        if self.daily_pnl <= -max_loss:
            return self._create_signal(
                data, "neutral", SignalStrength.NO_SIGNAL, 0.0,
                reasoning=f"Daily loss limit: ₹{self.daily_pnl:,.2f}"
            )
            
        if self.daily_pnl >= max_profit:
            return self._create_signal(
                data, "neutral", SignalStrength.NO_SIGNAL, 0.0,
                reasoning=f"Daily target reached: ₹{self.daily_pnl:,.2f}"
            )
            
        if self.daily_trades >= self.config.max_trades_per_day:
            return self._create_signal(
                data, "neutral", SignalStrength.NO_SIGNAL, 0.0,
                reasoning=f"Max trades: {self.daily_trades}"
            )
        
        # Reduce size after consecutive losses
        if self.consecutive_losses >= 2:
            return self._create_signal(
                data, "neutral", SignalStrength.WEAK, 0.5,
                reasoning=f"Reduced confidence after {self.consecutive_losses} losses"
            )
        
        return self._create_signal(
            data, "neutral", SignalStrength.MODERATE, 1.0,
            reasoning="Risk checks passed"
        )
        
    def calculate_position_size(self, entry: float, stop_loss: float) -> int:
        risk_per_point = abs(entry - stop_loss)
        if risk_per_point <= 0:
            return self.config.min_lots
            
        max_risk = self.config.initial_capital * self.config.max_risk_per_trade_pct
        
        # Reduce size after losses
        if self.consecutive_losses >= 2:
            max_risk *= 0.5
        
        risk_per_lot = risk_per_point * self.config.lot_size
        optimal_lots = int(max_risk / risk_per_lot)
        
        return max(self.config.min_lots, min(optimal_lots, self.config.max_lots))


# ==================== ORCHESTRATOR V2 ====================

class PrecisionOrchestratorV2:
    """
    Optimized orchestrator with PUT bias.
    """
    
    def __init__(self, config: FrameworkConfigV2 = None):
        self.config = config or FrameworkConfigV2()
        
        self.agents: List[BaseAgentV2] = [
            MarketRegimeAgentV2(),
            EMACrossoverAgentV2(),
            MomentumBreakdownAgentV2(),
            VWAPRejectionAgentV2(),
            RSIDivergenceAgentV2(),
            TrendPullbackAgentV2(),
        ]
        
        self.risk_manager = RiskManagerAgentV2(self.config)
        
        self.current_position: Optional[Dict] = None
        self.trade_history: List[TradeResult] = []
        
    def reset_daily(self):
        self.risk_manager.reset_daily()
        
    def process_candle(self, data: MarketData) -> Optional[ConsensusDecision]:
        current_time = data.timestamp.time()
        
        if not (self.config.trading_start <= current_time <= self.config.trading_end):
            return None
            
        for agent in self.agents:
            agent.update(data)
            
        self.risk_manager.decrement_cooldown()
        
        if self.current_position:
            return self._check_exit(data)
            
        risk_signal = self.risk_manager.analyze(data)
        if risk_signal.strength == SignalStrength.NO_SIGNAL:
            return None
            
        signals: List[AgentSignal] = []
        for agent in self.agents:
            signal = agent.analyze(data)
            if signal.strength != SignalStrength.NO_SIGNAL:
                signals.append(signal)
                
        return self._build_consensus(data, signals)
        
    def _build_consensus(self, data: MarketData, signals: List[AgentSignal]) -> Optional[ConsensusDecision]:
        if not signals:
            return None
            
        bullish = [s for s in signals if s.direction == "bullish" and s.option_type == OptionType.CALL]
        bearish = [s for s in signals if s.direction == "bearish" and s.option_type == OptionType.PUT]
        
        # Calculate scores with PUT bias
        bullish_score = sum(s.confidence * self._get_weight(s.agent_name) for s in bullish)
        bearish_score = sum(s.confidence * self._get_weight(s.agent_name) for s in bearish)
        
        # Apply PUT bias
        bearish_score *= self.config.put_bias_multiplier
        
        total_weight = sum(a.weight for a in self.agents)
        bullish_score /= total_weight
        bearish_score /= total_weight
        
        # Decision with stricter CALL filter
        if bearish_score > bullish_score and bearish_score >= self.config.min_consensus_score:
            if len(bearish) >= self.config.min_agents_agree:
                return self._create_decision(data, bearish, OptionType.PUT, bearish_score)
                
        elif bullish_score > bearish_score and bullish_score >= self.config.min_consensus_score:
            # Extra filter for CALLs
            if self.config.call_filter_strict:
                strong_bull = [s for s in bullish if s.strength.value >= SignalStrength.STRONG.value]
                if len(strong_bull) >= self.config.min_agents_agree:
                    return self._create_decision(data, bullish, OptionType.CALL, bullish_score)
            elif len(bullish) >= self.config.min_agents_agree:
                return self._create_decision(data, bullish, OptionType.CALL, bullish_score)
                
        return None
        
    def _get_weight(self, name: str) -> float:
        for agent in self.agents:
            if agent.name == name:
                return agent.weight
        return 1.0
        
    def _create_decision(
        self, data: MarketData, signals: List[AgentSignal],
        option_type: OptionType, score: float
    ) -> ConsensusDecision:
        best = max(signals, key=lambda s: s.confidence * self._get_weight(s.agent_name))
        
        entry = best.entry_price or data.close
        sl = best.stop_loss or (data.low - 15 if option_type == OptionType.CALL else data.high + 15)
        
        risk = abs(entry - sl)
        rr = self.config.default_rr_ratio
        
        if option_type == OptionType.CALL:
            target = entry + (risk * rr)
        else:
            target = entry - (risk * rr)
            
        lots = self.risk_manager.calculate_position_size(entry, sl)
        risk_amount = risk * lots * self.config.lot_size
        
        agents = list(set(s.agent_name for s in signals))
        reasoning = f"{option_type.value}: {len(signals)} signals, best: {best.agent_name}"
        
        action = "BUY_CE" if option_type == OptionType.CALL else "BUY_PE"
        
        decision = ConsensusDecision(
            timestamp=data.timestamp,
            action=action,
            confidence=score,
            entry_price=entry,
            stop_loss=sl,
            target=target,
            risk_reward_ratio=rr,
            position_size=lots,
            contributing_agents=agents,
            reasoning=reasoning,
            risk_per_trade=risk_amount,
            metadata={"signals": len(signals), "option_type": option_type.value}
        )
        
        self.current_position = {
            "entry_time": data.timestamp,
            "option_type": option_type,
            "entry": entry,
            "sl": sl,
            "target": target,
            "lots": lots,
            "agents": agents,
        }
        
        return decision
        
    def _check_exit(self, data: MarketData) -> Optional[ConsensusDecision]:
        pos = self.current_position
        if not pos:
            return None
            
        entry = pos["entry"]
        sl = pos["sl"]
        target = pos["target"]
        option_type = pos["option_type"]
        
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
                
        if current_time >= self.config.force_exit_time:
            exit_trade = True
            exit_reason = "EOD Exit"
            exit_price = data.close
            
        if exit_trade:
            if option_type == OptionType.CALL:
                pnl_points = exit_price - entry
            else:
                pnl_points = entry - exit_price
                
            pnl_rupees = pnl_points * pos["lots"] * self.config.lot_size
            
            result = TradeResult(
                entry_time=pos["entry_time"],
                exit_time=data.timestamp,
                option_type=option_type,
                entry_price=entry,
                exit_price=exit_price,
                stop_loss=sl,
                target=target,
                lots=pos["lots"],
                pnl_points=pnl_points,
                pnl_rupees=pnl_rupees,
                exit_reason=exit_reason,
                setup=f"{option_type.value}_buy",
                contributing_agents=pos["agents"],
            )
            
            self.trade_history.append(result)
            
            trade_result = "win" if pnl_rupees > 0 else "loss"
            self.risk_manager.update_trade_result(pnl_rupees, option_type, trade_result)
            
            self.current_position = None
            
            return ConsensusDecision(
                timestamp=data.timestamp,
                action="NO_TRADE",
                confidence=1.0,
                entry_price=exit_price,
                stop_loss=0,
                target=0,
                risk_reward_ratio=0,
                position_size=0,
                contributing_agents=[],
                reasoning=f"EXIT: {exit_reason}, P&L: ₹{pnl_rupees:,.2f}",
                risk_per_trade=0,
                metadata={"exit": True, "pnl": pnl_rupees, "reason": exit_reason}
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
        }


if __name__ == "__main__":
    print("=" * 60)
    print("PRECISION OPTION BUYING V2 - PUT OPTIMIZED")
    print("=" * 60)
    
    config = FrameworkConfigV2()
    orchestrator = PrecisionOrchestratorV2(config)
    
    print(f"\nCapital: ₹{config.initial_capital:,.0f}")
    print(f"R:R Ratio: 1:{config.default_rr_ratio}")
    print(f"PUT Bias: {config.put_bias_multiplier}x")
    print(f"Trading: {config.trading_start} - {config.trading_end}")
    print(f"\nAgents: {len(orchestrator.agents)}")
    for a in orchestrator.agents:
        print(f"  - {a.name} (w={a.weight})")
