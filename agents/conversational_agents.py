"""
CONVERSATIONAL MULTI-AGENT TRADING SYSTEM
==========================================

A sophisticated multi-agent system where agents actively communicate,
debate, challenge each other, and reach consensus through conversation.

Architecture:
- Each agent has a personality and expertise
- Agents can agree, disagree, or request more information
- The Moderator facilitates discussion and extracts final decision
- All conversations are logged for transparency

Agents:
1. TrendAnalyst - Analyzes market trend and direction
2. MomentumTrader - Focuses on momentum and entry timing
3. RiskManager - Evaluates risk and position sizing
4. PatternRecognizer - Identifies chart patterns and setups
5. Contrarian - Plays devil's advocate, challenges bullish/bearish bias
6. Moderator - Facilitates discussion and makes final call
"""

from dataclasses import dataclass, field
from datetime import datetime, date, time
from typing import Dict, List, Optional, Tuple, Literal
from enum import Enum
from abc import ABC, abstractmethod
import random


# ==================== DATA STRUCTURES ====================

class Opinion(Enum):
    STRONGLY_BULLISH = "STRONGLY_BULLISH"
    BULLISH = "BULLISH"
    NEUTRAL = "NEUTRAL"
    BEARISH = "BEARISH"
    STRONGLY_BEARISH = "STRONGLY_BEARISH"
    UNCERTAIN = "UNCERTAIN"


class OptionType(Enum):
    CALL = "CE"
    PUT = "PE"


@dataclass
class MarketSnapshot:
    """Current market state for agents to analyze"""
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
    
    # Indicators
    rsi: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    atr: Optional[float] = None
    vwap: Optional[float] = None
    volume_ratio: Optional[float] = None
    
    prev_day_high: Optional[float] = None
    prev_day_low: Optional[float] = None


@dataclass
class AgentMessage:
    """A message from an agent in the conversation"""
    agent_name: str
    timestamp: datetime
    opinion: Opinion
    confidence: float  # 0.0 to 1.0
    message: str
    trade_recommendation: Optional[str] = None  # "BUY_CE", "BUY_PE", "NO_TRADE"
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    target: Optional[float] = None
    responding_to: Optional[str] = None  # Agent name being responded to
    metadata: Dict = field(default_factory=dict)


@dataclass
class Conversation:
    """A complete conversation between agents"""
    timestamp: datetime
    market_data: MarketSnapshot
    messages: List[AgentMessage] = field(default_factory=list)
    final_decision: Optional[str] = None
    consensus_reached: bool = False
    
    def add_message(self, msg: AgentMessage):
        self.messages.append(msg)
        
    def get_transcript(self) -> str:
        """Get human-readable transcript"""
        lines = [f"=== AGENT CONVERSATION @ {self.timestamp} ===\n"]
        lines.append(f"NIFTY: {self.market_data.close:.2f}\n")
        lines.append("-" * 50 + "\n")
        
        for msg in self.messages:
            resp = f" (responding to {msg.responding_to})" if msg.responding_to else ""
            lines.append(f"[{msg.agent_name}]{resp}:")
            lines.append(f"  Opinion: {msg.opinion.value} ({msg.confidence:.0%} confident)")
            lines.append(f"  \"{msg.message}\"")
            if msg.trade_recommendation:
                lines.append(f"  → Recommendation: {msg.trade_recommendation}")
                if msg.entry_price:
                    lines.append(f"     Entry: {msg.entry_price:.2f}, SL: {msg.stop_loss:.2f}, Target: {msg.target:.2f}")
            lines.append("")
            
        if self.final_decision:
            lines.append("-" * 50)
            lines.append(f"FINAL DECISION: {self.final_decision}")
            lines.append(f"CONSENSUS: {'Yes' if self.consensus_reached else 'No'}")
            
        return "\n".join(lines)


@dataclass
class TradeDecision:
    """Final trade decision from the conversation"""
    timestamp: datetime
    action: str  # "BUY_CE", "BUY_PE", "NO_TRADE"
    entry_price: float
    stop_loss: float
    target: float
    lots: int
    confidence: float
    consensus_score: float
    supporting_agents: List[str]
    opposing_agents: List[str]
    conversation: Conversation


# ==================== BASE AGENT ====================

class ConversationalAgent(ABC):
    """Base class for conversational agents"""
    
    def __init__(self, name: str, personality: str, expertise: str):
        self.name = name
        self.personality = personality
        self.expertise = expertise
        self.history: List[MarketSnapshot] = []
        self.last_opinion: Optional[Opinion] = None
        
    def update_history(self, data: MarketSnapshot):
        self.history.append(data)
        if len(self.history) > 100:
            self.history.pop(0)
            
    @abstractmethod
    def analyze(self, data: MarketSnapshot) -> AgentMessage:
        """Initial analysis of market data"""
        pass
    
    @abstractmethod
    def respond(self, data: MarketSnapshot, other_message: AgentMessage) -> AgentMessage:
        """Respond to another agent's message"""
        pass
    
    def _create_message(
        self, data: MarketSnapshot, opinion: Opinion, confidence: float,
        message: str, recommendation: str = None, entry: float = None,
        sl: float = None, target: float = None, responding_to: str = None,
        **metadata
    ) -> AgentMessage:
        self.last_opinion = opinion
        return AgentMessage(
            agent_name=self.name,
            timestamp=data.timestamp,
            opinion=opinion,
            confidence=confidence,
            message=message,
            trade_recommendation=recommendation,
            entry_price=entry,
            stop_loss=sl,
            target=target,
            responding_to=responding_to,
            metadata=metadata
        )


# ==================== SPECIALIZED AGENTS ====================

class TrendAnalyst(ConversationalAgent):
    """
    Analyzes overall market trend using EMAs and price structure.
    Personality: Methodical, data-driven, speaks in technical terms.
    """
    
    def __init__(self):
        super().__init__(
            name="TrendAnalyst",
            personality="Methodical and data-driven",
            expertise="EMA analysis, trend identification, market structure"
        )
        self.prev_ema_9 = None
        self.prev_ema_20 = None
        
    def analyze(self, data: MarketSnapshot) -> AgentMessage:
        if not all([data.ema_5, data.ema_9, data.ema_20, data.ema_50]):
            return self._create_message(
                data, Opinion.UNCERTAIN, 0.3,
                "Insufficient data for trend analysis. Need more candles to form EMAs."
            )
        
        # EMA alignment analysis
        full_bull = data.ema_5 > data.ema_9 > data.ema_20 > data.ema_50
        full_bear = data.ema_5 < data.ema_9 < data.ema_20 < data.ema_50
        partial_bull = data.ema_5 > data.ema_9 > data.ema_20
        partial_bear = data.ema_5 < data.ema_9 < data.ema_20
        
        # Crossover detection
        crossover = ""
        if self.prev_ema_9 and self.prev_ema_20:
            if self.prev_ema_9 <= self.prev_ema_20 and data.ema_9 > data.ema_20:
                crossover = "bullish_cross"
            elif self.prev_ema_9 >= self.prev_ema_20 and data.ema_9 < data.ema_20:
                crossover = "bearish_cross"
                
        self.prev_ema_9 = data.ema_9
        self.prev_ema_20 = data.ema_20
        
        # Price position
        price_above_all = data.close > data.ema_5
        price_below_all = data.close < data.ema_5
        
        # Determine opinion
        if full_bear or (partial_bear and crossover == "bearish_cross"):
            if crossover == "bearish_cross":
                msg = f"Fresh bearish EMA crossover detected! 9 EMA ({data.ema_9:.2f}) just crossed below 20 EMA ({data.ema_20:.2f}). Full EMA alignment is bearish. This is a high-probability short setup."
                opinion = Opinion.STRONGLY_BEARISH
                confidence = 0.88
                rec = "BUY_PE"
                sl = data.ema_20 + 20
                target = data.close - ((sl - data.close) * 3)
            elif full_bear:
                msg = f"Strong bearish trend intact. All EMAs aligned: 5({data.ema_5:.2f}) < 9({data.ema_9:.2f}) < 20({data.ema_20:.2f}) < 50({data.ema_50:.2f}). Price at {data.close:.2f} is below all EMAs. Trend continuation expected."
                opinion = Opinion.BEARISH
                confidence = 0.75
                rec = "BUY_PE"
                sl = data.ema_9 + 15
                target = data.close - ((sl - data.close) * 2.5)
            else:
                msg = f"Partial bearish alignment. EMAs showing weakness but 50 EMA not yet aligned. Cautiously bearish."
                opinion = Opinion.BEARISH
                confidence = 0.60
                rec = None
                sl = target = None
                
        elif full_bull or (partial_bull and crossover == "bullish_cross"):
            if crossover == "bullish_cross":
                msg = f"Bullish EMA crossover! 9 EMA crossed above 20 EMA. However, I want to see price hold above both EMAs before committing."
                opinion = Opinion.BULLISH
                confidence = 0.70
                rec = "BUY_CE"
                sl = data.ema_20 - 20
                target = data.close + ((data.close - sl) * 2.5)
            elif full_bull:
                msg = f"Uptrend confirmed with full EMA alignment. But in my experience, longs are riskier. I'd wait for a pullback to EMA 9 before entry."
                opinion = Opinion.BULLISH
                confidence = 0.65
                rec = None
                sl = target = None
            else:
                msg = f"Partial bullish alignment. Trend is developing but not confirmed. Would prefer to wait."
                opinion = Opinion.NEUTRAL
                confidence = 0.50
                rec = None
                sl = target = None
        else:
            msg = f"No clear trend. EMAs are choppy. Price at {data.close:.2f} is in a consolidation zone. Recommending to stay out until directional clarity."
            opinion = Opinion.NEUTRAL
            confidence = 0.55
            rec = "NO_TRADE"
            sl = target = None
            
        return self._create_message(
            data, opinion, confidence, msg,
            recommendation=rec, entry=data.close if rec else None,
            sl=sl, target=target,
            crossover=crossover
        )
        
    def respond(self, data: MarketSnapshot, other: AgentMessage) -> AgentMessage:
        # Respond based on disagreement level
        if other.opinion in [Opinion.STRONGLY_BULLISH, Opinion.BULLISH] and self.last_opinion in [Opinion.BEARISH, Opinion.STRONGLY_BEARISH]:
            msg = f"I disagree with {other.agent_name}. The EMA structure clearly shows bearish alignment. The 9 EMA at {data.ema_9:.2f} is below 20 EMA at {data.ema_20:.2f}. Until we see a crossover, I maintain my bearish stance."
            return self._create_message(
                data, self.last_opinion, 0.80, msg,
                responding_to=other.agent_name
            )
        elif other.opinion in [Opinion.BEARISH, Opinion.STRONGLY_BEARISH] and self.last_opinion in [Opinion.BULLISH, Opinion.STRONGLY_BULLISH]:
            msg = f"I hear {other.agent_name}'s concerns, but the trend structure still favors bulls. Let's see if price can hold above the 20 EMA."
            return self._create_message(
                data, self.last_opinion, 0.70, msg,
                responding_to=other.agent_name
            )
        else:
            msg = f"I agree with the overall assessment from {other.agent_name}. The technical picture supports their view."
            return self._create_message(
                data, other.opinion, other.confidence * 0.9, msg,
                responding_to=other.agent_name
            )


class MomentumTrader(ConversationalAgent):
    """
    Focuses on momentum, MACD, and RSI for entry timing.
    Personality: Aggressive, action-oriented, impatient with indecision.
    """
    
    def __init__(self):
        super().__init__(
            name="MomentumTrader",
            personality="Aggressive and action-oriented",
            expertise="MACD, RSI, momentum breakouts, entry timing"
        )
        
    def analyze(self, data: MarketSnapshot) -> AgentMessage:
        if not all([data.rsi, data.macd, data.macd_signal]):
            return self._create_message(
                data, Opinion.UNCERTAIN, 0.3,
                "Need RSI and MACD data to assess momentum. Can't make a call without it."
            )
        
        # MACD analysis
        macd_bullish = data.macd > data.macd_signal
        macd_bearish = data.macd < data.macd_signal
        macd_strong = abs(data.macd - data.macd_signal) > 5
        
        # RSI analysis
        rsi_overbought = data.rsi > 70
        rsi_oversold = data.rsi < 30
        rsi_bullish = 50 < data.rsi < 70
        rsi_bearish = 30 < data.rsi < 50
        
        # Volume
        volume_surge = data.volume_ratio and data.volume_ratio > 1.3
        
        # Candle momentum
        green_candle = data.close > data.open
        red_candle = data.close < data.open
        strong_candle = abs(data.close - data.open) > (data.high - data.low) * 0.6
        
        if macd_bearish and rsi_bearish and red_candle:
            if strong_candle and volume_surge:
                msg = f"STRONG BEARISH MOMENTUM! MACD histogram is negative, RSI at {data.rsi:.1f} showing weakness, and we just printed a strong red candle with volume surge ({data.volume_ratio:.1f}x avg). This is the entry we've been waiting for. BUY PE NOW!"
                opinion = Opinion.STRONGLY_BEARISH
                confidence = 0.90
                rec = "BUY_PE"
            else:
                msg = f"Momentum favors bears. MACD below signal, RSI at {data.rsi:.1f}. Waiting for stronger confirmation candle."
                opinion = Opinion.BEARISH
                confidence = 0.70
                rec = "BUY_PE"
            sl = data.high + 15
            target = data.close - ((sl - data.close) * 2.5)
            
        elif macd_bullish and rsi_bullish and green_candle:
            if strong_candle and volume_surge:
                msg = f"Bullish momentum building! MACD positive, RSI at {data.rsi:.1f}, strong green candle with volume. But I'm cautious on longs - they've been unreliable. Smaller position size recommended."
                opinion = Opinion.BULLISH
                confidence = 0.68
                rec = "BUY_CE"
            else:
                msg = f"Some bullish momentum but not convincing enough. MACD positive but RSI at {data.rsi:.1f} isn't screaming buy."
                opinion = Opinion.NEUTRAL
                confidence = 0.50
                rec = None
            sl = data.low - 15 if rec else None
            target = data.close + ((data.close - sl) * 2) if sl else None
            
        elif rsi_overbought:
            msg = f"RSI at {data.rsi:.1f} is OVERBOUGHT! This market is exhausted. Looking for reversal. Strong PUT opportunity if we get a red candle confirmation."
            opinion = Opinion.BEARISH
            confidence = 0.75
            rec = "BUY_PE" if red_candle else None
            sl = data.high + 15 if rec else None
            target = data.close - 50 if rec else None
            
        elif rsi_oversold:
            msg = f"RSI at {data.rsi:.1f} is oversold. Potential bounce setup, but I don't trust long trades in this market. Passing."
            opinion = Opinion.NEUTRAL
            confidence = 0.55
            rec = None
            sl = target = None
            
        else:
            msg = f"Momentum is neutral. MACD and RSI not giving clear signals. RSI at {data.rsi:.1f}. Let's wait for a better setup."
            opinion = Opinion.NEUTRAL
            confidence = 0.50
            rec = "NO_TRADE"
            sl = target = None
            
        return self._create_message(
            data, opinion, confidence, msg,
            recommendation=rec, entry=data.close if rec else None,
            sl=sl, target=target,
            rsi=data.rsi, macd=data.macd
        )
        
    def respond(self, data: MarketSnapshot, other: AgentMessage) -> AgentMessage:
        if other.trade_recommendation == "NO_TRADE":
            msg = f"Come on {other.agent_name}, we can't just sit on our hands all day! There's money to be made. Let's find an entry."
            return self._create_message(
                data, Opinion.UNCERTAIN, 0.50, msg,
                responding_to=other.agent_name
            )
        elif other.opinion == self.last_opinion:
            msg = f"Exactly what I'm seeing, {other.agent_name}! The momentum confirms your analysis. Let's do this."
            return self._create_message(
                data, self.last_opinion, min(0.95, self.last_opinion and 0.85 or 0.7), msg,
                responding_to=other.agent_name
            )
        else:
            msg = f"Interesting take, {other.agent_name}. But my momentum indicators are telling a different story. RSI at {data.rsi:.1f} and MACD suggest we should be more cautious."
            return self._create_message(
                data, self.last_opinion or Opinion.UNCERTAIN, 0.60, msg,
                responding_to=other.agent_name
            )


class RiskManager(ConversationalAgent):
    """
    Evaluates risk, position sizing, and trade viability.
    Personality: Conservative, cautious, always thinking about what could go wrong.
    """
    
    def __init__(self, capital: float = 500000):
        super().__init__(
            name="RiskManager",
            personality="Conservative and cautious",
            expertise="Risk assessment, position sizing, capital preservation"
        )
        self.capital = capital
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.max_daily_loss = capital * 0.04
        self.max_risk_per_trade = capital * 0.02
        
    def analyze(self, data: MarketSnapshot) -> AgentMessage:
        # Check daily limits
        if self.daily_pnl <= -self.max_daily_loss:
            msg = f"STOP! We've hit our daily loss limit of ₹{self.max_daily_loss:,.0f}. Current P&L: ₹{self.daily_pnl:,.0f}. NO MORE TRADES TODAY. Capital preservation is priority #1."
            return self._create_message(
                data, Opinion.NEUTRAL, 1.0, msg,
                recommendation="NO_TRADE"
            )
            
        if self.daily_trades >= 5:
            msg = f"We've taken {self.daily_trades} trades today. That's enough. Over-trading is the enemy of profits. Let's call it a day."
            return self._create_message(
                data, Opinion.NEUTRAL, 0.90, msg,
                recommendation="NO_TRADE"
            )
        
        # ATR-based risk assessment
        if data.atr:
            volatility = data.atr / data.close * 100
            if volatility > 1.5:
                msg = f"HIGH VOLATILITY ALERT! ATR-based volatility is {volatility:.2f}%. This increases our risk significantly. If we trade, position size should be REDUCED by 50%."
                opinion = Opinion.UNCERTAIN
                confidence = 0.70
            elif volatility < 0.5:
                msg = f"Very low volatility ({volatility:.2f}%). Market is quiet. Options premiums might be cheap, but moves may be limited."
                opinion = Opinion.NEUTRAL
                confidence = 0.60
            else:
                msg = f"Volatility at {volatility:.2f}% is within normal range. Standard position sizing applies."
                opinion = Opinion.NEUTRAL
                confidence = 0.70
        else:
            msg = "No ATR data available. Cannot assess volatility risk properly. Recommending smaller position size as precaution."
            opinion = Opinion.UNCERTAIN
            confidence = 0.50
            
        # Time-based risk
        current_time = data.timestamp.time()
        if current_time < time(9, 35):
            msg += f" Also, it's only {current_time}. First 20 minutes are volatile. Let's wait."
            opinion = Opinion.NEUTRAL
            return self._create_message(data, opinion, 0.80, msg, recommendation="NO_TRADE")
        elif current_time > time(14, 30):
            msg += f" It's {current_time}. Late in the day. Theta decay accelerates. I'd avoid new positions."
            return self._create_message(data, opinion, 0.75, msg, recommendation="NO_TRADE")
            
        return self._create_message(data, opinion, confidence, msg)
        
    def respond(self, data: MarketSnapshot, other: AgentMessage) -> AgentMessage:
        if other.trade_recommendation in ["BUY_CE", "BUY_PE"]:
            if other.stop_loss and other.entry_price:
                risk_points = abs(other.entry_price - other.stop_loss)
                risk_amount = risk_points * 50 * 2  # Assuming 2 lots
                
                if risk_amount > self.max_risk_per_trade:
                    msg = f"Hold on {other.agent_name}! Your stop loss implies a risk of ₹{risk_amount:,.0f} per 2 lots. That exceeds our ₹{self.max_risk_per_trade:,.0f} limit. Either tighten the SL or reduce lots to 1."
                    return self._create_message(
                        data, Opinion.UNCERTAIN, 0.85, msg,
                        responding_to=other.agent_name
                    )
                else:
                    lots = int(self.max_risk_per_trade / (risk_points * 50))
                    lots = max(1, min(lots, 3))
                    msg = f"Risk assessment for {other.agent_name}'s trade: Risk per trade ₹{risk_amount:,.0f} is acceptable. Recommended position size: {lots} lots. Risk:Reward looks reasonable. I approve with position sizing constraints."
                    return self._create_message(
                        data, other.opinion, other.confidence * 0.95, msg,
                        responding_to=other.agent_name,
                        approved_lots=lots
                    )
            else:
                msg = f"{other.agent_name}, I need a clear stop loss to assess risk. Can't approve without knowing our max loss."
                return self._create_message(
                    data, Opinion.UNCERTAIN, 0.50, msg,
                    responding_to=other.agent_name
                )
        else:
            msg = f"Agreed with {other.agent_name}'s caution. Preserving capital is always the right call when uncertain."
            return self._create_message(
                data, Opinion.NEUTRAL, 0.80, msg,
                responding_to=other.agent_name
            )
            
    def update_pnl(self, pnl: float):
        self.daily_pnl += pnl
        self.daily_trades += 1
        
    def reset_daily(self):
        self.daily_pnl = 0.0
        self.daily_trades = 0


class PatternRecognizer(ConversationalAgent):
    """
    Identifies chart patterns, support/resistance, and key levels.
    Personality: Visual thinker, pattern-focused, speaks in price action terms.
    """
    
    def __init__(self):
        super().__init__(
            name="PatternRecognizer",
            personality="Visual and pattern-focused",
            expertise="Chart patterns, support/resistance, candlestick analysis"
        )
        self.recent_highs: List[float] = []
        self.recent_lows: List[float] = []
        
    def analyze(self, data: MarketSnapshot) -> AgentMessage:
        self.recent_highs.append(data.high)
        self.recent_lows.append(data.low)
        if len(self.recent_highs) > 20:
            self.recent_highs.pop(0)
            self.recent_lows.pop(0)
            
        if len(self.recent_highs) < 10:
            return self._create_message(
                data, Opinion.UNCERTAIN, 0.30,
                "Building price history. Need more candles to identify patterns."
            )
        
        # Identify key levels
        resistance = max(self.recent_highs[-10:-1])
        support = min(self.recent_lows[-10:-1])
        
        # Candlestick analysis
        body = abs(data.close - data.open)
        upper_wick = data.high - max(data.open, data.close)
        lower_wick = min(data.open, data.close) - data.low
        total_range = data.high - data.low
        
        # Pattern detection
        is_doji = body < total_range * 0.1 if total_range > 0 else False
        is_hammer = lower_wick > body * 2 and upper_wick < body * 0.5 and data.close > data.open
        is_shooting_star = upper_wick > body * 2 and lower_wick < body * 0.5 and data.close < data.open
        is_engulfing_bull = len(self.history) > 0 and data.close > data.open and data.open < self.history[-1].close and data.close > self.history[-1].open
        is_engulfing_bear = len(self.history) > 0 and data.close < data.open and data.open > self.history[-1].close and data.close < self.history[-1].open
        
        # Near key levels
        near_resistance = abs(data.high - resistance) / resistance < 0.002
        near_support = abs(data.low - support) / support < 0.002
        broke_resistance = data.close > resistance
        broke_support = data.close < support
        
        if is_shooting_star and near_resistance:
            msg = f"SHOOTING STAR at resistance {resistance:.2f}! This is a classic reversal pattern. Upper wick shows sellers stepping in. High probability short setup."
            opinion = Opinion.STRONGLY_BEARISH
            confidence = 0.85
            rec = "BUY_PE"
            sl = data.high + 10
            target = support
            
        elif is_hammer and near_support:
            msg = f"HAMMER at support {support:.2f}! Buyers defended this level. Potential reversal, but I'm cautious on longs."
            opinion = Opinion.BULLISH
            confidence = 0.65
            rec = None  # Don't recommend long
            sl = target = None
            
        elif is_engulfing_bear:
            msg = f"BEARISH ENGULFING pattern! Current candle completely engulfed the previous candle's body. Strong reversal signal."
            opinion = Opinion.BEARISH
            confidence = 0.78
            rec = "BUY_PE"
            sl = data.high + 10
            target = data.close - ((sl - data.close) * 2.5)
            
        elif broke_support:
            msg = f"SUPPORT BROKEN at {support:.2f}! Price closed at {data.close:.2f}. This is a breakdown. Bears are in control."
            opinion = Opinion.STRONGLY_BEARISH
            confidence = 0.82
            rec = "BUY_PE"
            sl = support + 15
            target = data.close - (support - min(self.recent_lows))
            
        elif broke_resistance:
            msg = f"Resistance {resistance:.2f} broken. Breakout to upside. But I want to see follow-through before chasing."
            opinion = Opinion.BULLISH
            confidence = 0.60
            rec = None
            sl = target = None
            
        elif is_doji:
            msg = f"DOJI formed at {data.close:.2f}. Market is indecisive. This could mark a turning point. Wait for next candle confirmation."
            opinion = Opinion.UNCERTAIN
            confidence = 0.50
            rec = "NO_TRADE"
            sl = target = None
            
        else:
            msg = f"No clear pattern. Price at {data.close:.2f} between support {support:.2f} and resistance {resistance:.2f}. Waiting for setup."
            opinion = Opinion.NEUTRAL
            confidence = 0.50
            rec = None
            sl = target = None
            
        return self._create_message(
            data, opinion, confidence, msg,
            recommendation=rec, entry=data.close if rec else None,
            sl=sl, target=target,
            support=support, resistance=resistance
        )
        
    def respond(self, data: MarketSnapshot, other: AgentMessage) -> AgentMessage:
        support = min(self.recent_lows[-10:]) if self.recent_lows else data.low
        resistance = max(self.recent_highs[-10:]) if self.recent_highs else data.high
        
        if other.trade_recommendation == "BUY_PE" and other.target and other.target < support:
            msg = f"Good call {other.agent_name}. Your target aligns with our support level at {support:.2f}. Pattern structure supports the trade."
            return self._create_message(
                data, other.opinion, other.confidence, msg,
                responding_to=other.agent_name
            )
        elif other.trade_recommendation == "BUY_CE" and data.close > resistance:
            msg = f"I see the breakout above {resistance:.2f} that {other.agent_name} is targeting. But I'd wait for a retest of resistance-turned-support before entering."
            return self._create_message(
                data, Opinion.NEUTRAL, 0.55, msg,
                responding_to=other.agent_name
            )
        else:
            msg = f"From a pattern perspective, I neither confirm nor deny {other.agent_name}'s view. The chart is ambiguous here."
            return self._create_message(
                data, Opinion.NEUTRAL, 0.50, msg,
                responding_to=other.agent_name
            )


class Contrarian(ConversationalAgent):
    """
    Plays devil's advocate. Challenges the consensus to ensure thorough analysis.
    Personality: Skeptical, questions everything, looks for flaws in logic.
    """
    
    def __init__(self):
        super().__init__(
            name="Contrarian",
            personality="Skeptical devil's advocate",
            expertise="Identifying weaknesses in trade setups, risk scenarios"
        )
        
    def analyze(self, data: MarketSnapshot) -> AgentMessage:
        # Contrarian doesn't give initial analysis, waits for others
        msg = "I'll wait to hear what others think before I poke holes in their analysis."
        return self._create_message(
            data, Opinion.UNCERTAIN, 0.50, msg
        )
        
    def respond(self, data: MarketSnapshot, other: AgentMessage) -> AgentMessage:
        # Always challenge the prevailing view
        if other.opinion in [Opinion.STRONGLY_BULLISH, Opinion.BULLISH]:
            msg = f"Hold on {other.agent_name}. You're bullish, but consider this: What if this is a bull trap? Price could reverse at any moment. The market has been brutal to bulls lately. What's your plan if this goes against you?"
            return self._create_message(
                data, Opinion.BEARISH, 0.60, msg,
                responding_to=other.agent_name
            )
        elif other.opinion in [Opinion.STRONGLY_BEARISH, Opinion.BEARISH]:
            msg = f"I hear you {other.agent_name}, but what if we're at a bottom? Shorts are crowded. A squeeze could happen. Have we considered the possibility that this sell-off is overdone?"
            return self._create_message(
                data, Opinion.BULLISH, 0.55, msg,
                responding_to=other.agent_name
            )
        elif other.trade_recommendation == "NO_TRADE":
            msg = f"{other.agent_name} says no trade, but are we leaving money on the table? Sometimes the best trades are the uncomfortable ones. Let's not be paralyzed by fear."
            return self._create_message(
                data, Opinion.UNCERTAIN, 0.50, msg,
                responding_to=other.agent_name
            )
        else:
            msg = f"Fair point from {other.agent_name}. I couldn't find major flaws in the logic. Proceed with caution though."
            return self._create_message(
                data, other.opinion, other.confidence * 0.9, msg,
                responding_to=other.agent_name
            )


# ==================== MODERATOR ====================

class Moderator:
    """
    Facilitates the conversation and extracts final decision.
    Weighs opinions, builds consensus, and makes the final call.
    """
    
    def __init__(self):
        self.name = "Moderator"
        
    def facilitate_discussion(
        self, data: MarketSnapshot, agents: List[ConversationalAgent]
    ) -> Conversation:
        """Run a full discussion and return the conversation"""
        
        conversation = Conversation(
            timestamp=data.timestamp,
            market_data=data
        )
        
        # Round 1: Initial analysis from each agent
        for agent in agents:
            agent.update_history(data)
            msg = agent.analyze(data)
            conversation.add_message(msg)
            
        # Round 2: Agents respond to each other
        # TrendAnalyst responds to MomentumTrader
        trend_agent = next((a for a in agents if a.name == "TrendAnalyst"), None)
        momentum_agent = next((a for a in agents if a.name == "MomentumTrader"), None)
        
        if trend_agent and momentum_agent:
            momentum_msg = next((m for m in conversation.messages if m.agent_name == "MomentumTrader"), None)
            if momentum_msg:
                response = trend_agent.respond(data, momentum_msg)
                conversation.add_message(response)
                
        # RiskManager responds to whoever recommended a trade
        risk_agent = next((a for a in agents if a.name == "RiskManager"), None)
        if risk_agent:
            trade_rec_msg = next((m for m in conversation.messages if m.trade_recommendation in ["BUY_CE", "BUY_PE"]), None)
            if trade_rec_msg:
                response = risk_agent.respond(data, trade_rec_msg)
                conversation.add_message(response)
                
        # Contrarian challenges the majority view
        contrarian = next((a for a in agents if a.name == "Contrarian"), None)
        if contrarian:
            # Find the most confident message
            most_confident = max(conversation.messages, key=lambda m: m.confidence)
            if most_confident.agent_name != "Contrarian":
                response = contrarian.respond(data, most_confident)
                conversation.add_message(response)
        
        return conversation
        
    def extract_decision(self, conversation: Conversation, lot_size: int = 50) -> Optional[TradeDecision]:
        """Extract final trading decision from conversation"""
        
        # Count opinions
        bullish_votes = []
        bearish_votes = []
        neutral_votes = []
        
        for msg in conversation.messages:
            if msg.opinion in [Opinion.STRONGLY_BULLISH, Opinion.BULLISH]:
                bullish_votes.append((msg.agent_name, msg.confidence, msg))
            elif msg.opinion in [Opinion.STRONGLY_BEARISH, Opinion.BEARISH]:
                bearish_votes.append((msg.agent_name, msg.confidence, msg))
            else:
                neutral_votes.append((msg.agent_name, msg.confidence, msg))
                
        # Calculate weighted scores
        bullish_score = sum(conf for _, conf, _ in bullish_votes)
        bearish_score = sum(conf for _, conf, _ in bearish_votes)
        neutral_score = sum(conf for _, conf, _ in neutral_votes)
        
        total = bullish_score + bearish_score + neutral_score
        if total == 0:
            conversation.final_decision = "NO_TRADE (No opinions)"
            return None
            
        # Determine consensus
        consensus_threshold = 0.5  # Need 50%+ weighted agreement
        
        if bearish_score / total > consensus_threshold and len(bearish_votes) >= 2:
            action = "BUY_PE"
            supporting = [name for name, _, _ in bearish_votes]
            opposing = [name for name, _, _ in bullish_votes]
            consensus_score = bearish_score / total
            
            # Get best trade parameters
            trade_msg = next(
                (m for _, _, m in bearish_votes if m.trade_recommendation == "BUY_PE" and m.stop_loss),
                None
            )
            
        elif bullish_score / total > consensus_threshold and len(bullish_votes) >= 2:
            action = "BUY_CE"
            supporting = [name for name, _, _ in bullish_votes]
            opposing = [name for name, _, _ in bearish_votes]
            consensus_score = bullish_score / total
            
            trade_msg = next(
                (m for _, _, m in bullish_votes if m.trade_recommendation == "BUY_CE" and m.stop_loss),
                None
            )
        else:
            conversation.final_decision = f"NO_TRADE (No consensus: Bull {bullish_score/total:.0%}, Bear {bearish_score/total:.0%})"
            conversation.consensus_reached = False
            return None
            
        if not trade_msg or not trade_msg.stop_loss:
            conversation.final_decision = f"{action} suggested but no clear SL/Target"
            conversation.consensus_reached = False
            return None
            
        # Get approved lots from RiskManager
        risk_response = next(
            (m for m in conversation.messages if m.agent_name == "RiskManager" and m.metadata.get('approved_lots')),
            None
        )
        lots = risk_response.metadata['approved_lots'] if risk_response else 2
        
        conversation.final_decision = f"{action} @ {trade_msg.entry_price:.2f}"
        conversation.consensus_reached = True
        
        return TradeDecision(
            timestamp=conversation.timestamp,
            action=action,
            entry_price=trade_msg.entry_price,
            stop_loss=trade_msg.stop_loss,
            target=trade_msg.target,
            lots=lots,
            confidence=trade_msg.confidence,
            consensus_score=consensus_score,
            supporting_agents=supporting,
            opposing_agents=opposing,
            conversation=conversation
        )


# ==================== ORCHESTRATOR ====================

class ConversationalOrchestrator:
    """
    Main orchestrator that manages the multi-agent conversation system.
    """
    
    def __init__(self, capital: float = 500000, verbose: bool = True):
        self.capital = capital
        self.verbose = verbose
        
        # Initialize agents
        self.trend_analyst = TrendAnalyst()
        self.momentum_trader = MomentumTrader()
        self.risk_manager = RiskManager(capital)
        self.pattern_recognizer = PatternRecognizer()
        self.contrarian = Contrarian()
        
        self.agents = [
            self.trend_analyst,
            self.momentum_trader,
            self.risk_manager,
            self.pattern_recognizer,
            self.contrarian,
        ]
        
        self.moderator = Moderator()
        
        # State
        self.current_position: Optional[Dict] = None
        self.trade_history: List[Dict] = []
        self.conversations: List[Conversation] = []
        self.current_date: Optional[date] = None
        
    def reset_daily(self):
        self.risk_manager.reset_daily()
        
    def process_candle(self, data: MarketSnapshot) -> Optional[TradeDecision]:
        """Process a candle and return trade decision if any"""
        
        current_date = data.timestamp.date()
        current_time = data.timestamp.time()
        
        # Reset for new day
        if self.current_date != current_date:
            self.current_date = current_date
            self.reset_daily()
            
        # Check trading hours
        if not (time(9, 35) <= current_time <= time(14, 30)):
            return None
            
        # If we have a position, check exit
        if self.current_position:
            exit_result = self._check_exit(data)
            if exit_result:
                return exit_result
            return None
            
        # Facilitate agent discussion
        conversation = self.moderator.facilitate_discussion(data, self.agents)
        self.conversations.append(conversation)
        
        # Extract decision
        decision = self.moderator.extract_decision(conversation)
        
        if self.verbose and decision:
            print(conversation.get_transcript())
            print("\n" + "=" * 50 + "\n")
            
        if decision and decision.action in ["BUY_CE", "BUY_PE"]:
            self.current_position = {
                'entry_time': data.timestamp,
                'action': decision.action,
                'entry': decision.entry_price,
                'sl': decision.stop_loss,
                'target': decision.target,
                'lots': decision.lots,
                'supporting': decision.supporting_agents,
            }
            
        return decision
        
    def _check_exit(self, data: MarketSnapshot) -> Optional[TradeDecision]:
        """Check if current position should be exited"""
        if not self.current_position:
            return None
            
        pos = self.current_position
        entry = pos['entry']
        sl = pos['sl']
        target = pos['target']
        action = pos['action']
        
        exit_trade = False
        exit_reason = ""
        exit_price = data.close
        
        current_time = data.timestamp.time()
        
        if action == "BUY_CE":
            if data.low <= sl:
                exit_trade = True
                exit_reason = "Stop Loss"
                exit_price = sl
            elif data.high >= target:
                exit_trade = True
                exit_reason = "Target"
                exit_price = target
        else:  # BUY_PE
            if data.high >= sl:
                exit_trade = True
                exit_reason = "Stop Loss"
                exit_price = sl
            elif data.low <= target:
                exit_trade = True
                exit_reason = "Target"
                exit_price = target
                
        if current_time >= time(15, 10):
            exit_trade = True
            exit_reason = "EOD Exit"
            
        if exit_trade:
            if action == "BUY_CE":
                pnl_points = exit_price - entry
            else:
                pnl_points = entry - exit_price
                
            pnl_rupees = pnl_points * pos['lots'] * 50
            
            self.trade_history.append({
                'entry_time': pos['entry_time'],
                'exit_time': data.timestamp,
                'action': action,
                'entry': entry,
                'exit': exit_price,
                'pnl': pnl_rupees,
                'reason': exit_reason,
                'supporting': pos['supporting'],
            })
            
            self.risk_manager.update_pnl(pnl_rupees)
            self.current_position = None
            
            if self.verbose:
                sym = "🟢" if pnl_rupees > 0 else "🔴"
                print(f"\n{sym} EXIT ({exit_reason}): P&L ₹{pnl_rupees:,.2f}")
                
        return None
        
    def get_statistics(self) -> Dict:
        """Get performance statistics"""
        if not self.trade_history:
            return {"error": "No trades"}
            
        trades = self.trade_history
        winners = [t for t in trades if t['pnl'] > 0]
        losers = [t for t in trades if t['pnl'] < 0]
        
        total_pnl = sum(t['pnl'] for t in trades)
        gross_profit = sum(t['pnl'] for t in winners) if winners else 0
        gross_loss = abs(sum(t['pnl'] for t in losers)) if losers else 1
        
        return {
            "total_trades": len(trades),
            "winners": len(winners),
            "losers": len(losers),
            "win_rate": len(winners) / len(trades) * 100 if trades else 0,
            "profit_factor": gross_profit / gross_loss if gross_loss > 0 else float('inf'),
            "total_pnl": total_pnl,
            "avg_win": gross_profit / len(winners) if winners else 0,
            "avg_loss": sum(t['pnl'] for t in losers) / len(losers) if losers else 0,
        }


if __name__ == "__main__":
    print("=" * 60)
    print("CONVERSATIONAL MULTI-AGENT TRADING SYSTEM")
    print("=" * 60)
    
    orchestrator = ConversationalOrchestrator(verbose=True)
    
    print("\n🤖 Agents in the room:")
    for agent in orchestrator.agents:
        print(f"  • {agent.name}: {agent.personality}")
        print(f"    Expertise: {agent.expertise}")
    print(f"\n👨‍⚖️ Moderator: {orchestrator.moderator.name}")
    print("\nReady to process market data...")
