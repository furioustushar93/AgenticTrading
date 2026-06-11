"""
CONVERSATIONAL INDIAN TRADER AGENTS
====================================

Multi-agent system where each agent embodies a specific Indian trader's strategy:

1. SubhashishAgent - Implements 5 EMA Reversal (Power of Stocks)
2. StockBurnerAgent - Implements Big Bar + 9/20 EMA (Dinesh Kirola)
3. AnishAgent - Implements 10 AM ORB + Bull/Bear Traps (Booming Bulls)
4. RiskManagerAgent - Capital preservation and position sizing
5. ModeratorAgent - Facilitates discussion and final decision

All agents communicate, debate, and reach consensus based on their specific strategies.
"""

from dataclasses import dataclass, field
from datetime import datetime, date, time
from typing import Dict, List, Optional, Tuple, Literal
from enum import Enum
from abc import ABC, abstractmethod


# ==================== DATA STRUCTURES ====================

class Opinion(Enum):
    STRONGLY_BULLISH = "STRONGLY_BULLISH"
    BULLISH = "BULLISH"
    NEUTRAL = "NEUTRAL"
    BEARISH = "BEARISH"
    STRONGLY_BEARISH = "STRONGLY_BEARISH"
    NO_SETUP = "NO_SETUP"


class OptionType(Enum):
    CALL = "CE"
    PUT = "PE"


@dataclass
class MarketSnapshot:
    """Current market state"""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int
    
    ema_5: Optional[float] = None
    ema_9: Optional[float] = None
    ema_20: Optional[float] = None
    ema_50: Optional[float] = None
    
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
    """A message from an agent"""
    agent_name: str
    trader_style: str  # Which trader's style this agent uses
    timestamp: datetime
    opinion: Opinion
    confidence: float
    message: str
    setup_name: Optional[str] = None  # e.g., "5 EMA Reversal", "Big Bar", "ORB"
    trade_recommendation: Optional[str] = None
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    target: Optional[float] = None
    risk_reward: Optional[float] = None
    responding_to: Optional[str] = None
    metadata: Dict = field(default_factory=dict)


@dataclass
class Conversation:
    """Full conversation between agents"""
    timestamp: datetime
    market_data: MarketSnapshot
    messages: List[AgentMessage] = field(default_factory=list)
    final_decision: Optional[str] = None
    consensus_reached: bool = False
    winning_strategy: Optional[str] = None
    
    def add_message(self, msg: AgentMessage):
        self.messages.append(msg)
        
    def get_transcript(self) -> str:
        lines = [
            f"\n{'='*70}",
            f"AGENT DISCUSSION @ {self.timestamp}",
            f"NIFTY: {self.market_data.close:.2f}",
            f"{'='*70}\n"
        ]
        
        for msg in self.messages:
            style_tag = f"[{msg.trader_style}]" if msg.trader_style else ""
            resp = f" → responding to {msg.responding_to}" if msg.responding_to else ""
            
            lines.append(f"🎯 {msg.agent_name} {style_tag}{resp}")
            lines.append(f"   Opinion: {msg.opinion.value} ({msg.confidence:.0%} confident)")
            
            if msg.setup_name:
                lines.append(f"   Setup: {msg.setup_name}")
                
            lines.append(f"   \"{msg.message}\"")
            
            if msg.trade_recommendation:
                lines.append(f"   📊 Recommendation: {msg.trade_recommendation}")
                if msg.entry_price:
                    lines.append(f"      Entry: {msg.entry_price:.2f} | SL: {msg.stop_loss:.2f} | Target: {msg.target:.2f}")
                    if msg.risk_reward:
                        lines.append(f"      Risk:Reward = 1:{msg.risk_reward:.1f}")
            lines.append("")
            
        if self.final_decision:
            lines.append(f"{'='*70}")
            lines.append(f"🏆 FINAL DECISION: {self.final_decision}")
            lines.append(f"   Consensus: {'Yes' if self.consensus_reached else 'No'}")
            if self.winning_strategy:
                lines.append(f"   Winning Strategy: {self.winning_strategy}")
            lines.append(f"{'='*70}")
            
        return "\n".join(lines)


@dataclass
class TradeDecision:
    """Final trade decision"""
    timestamp: datetime
    action: str
    entry_price: float
    stop_loss: float
    target: float
    lots: int
    confidence: float
    strategy_used: str
    supporting_agents: List[str]
    opposing_agents: List[str]
    conversation: Conversation


# ==================== SUBHASHISH PANI AGENT (5 EMA) ====================

class SubhashishAgent:
    """
    Implements Subhashish Pani's 5 EMA Reversal Strategy (Power of Stocks)
    
    SELL Setup:
    1. Candle closes COMPLETELY ABOVE 5 EMA = Alert Candle
    2. When next candle breaks Alert Candle's LOW → Buy PUT
    3. SL = Alert Candle's HIGH
    4. Target = 1:3 R:R
    
    BUY Setup (mirror):
    1. Candle closes COMPLETELY BELOW 5 EMA = Alert Candle
    2. When candle breaks Alert HIGH → Buy CALL
    3. SL = Alert LOW, Target = 1:3
    
    Win Rate: 60%+
    """
    
    def __init__(self):
        self.name = "Subhashish_5EMA"
        self.trader_style = "Subhashish Pani (Power of Stocks)"
        self.alert_candle_sell: Optional[Dict] = None
        self.alert_candle_buy: Optional[Dict] = None
        self.history: List[MarketSnapshot] = []
        self.cooldown = 0
        
    def analyze(self, data: MarketSnapshot) -> AgentMessage:
        self.history.append(data)
        if len(self.history) > 50:
            self.history.pop(0)
            
        if self.cooldown > 0:
            self.cooldown -= 1
            
        if not data.ema_5:
            return self._create_message(data, Opinion.NO_SETUP, 0.3,
                "Waiting for 5 EMA data to form. My strategy needs clean EMA readings.")
        
        # Check for SELL alert candle (completely ABOVE 5 EMA)
        candle_above_ema = data.low > data.ema_5
        candle_below_ema = data.high < data.ema_5
        
        # Update sell alert candle
        if candle_above_ema:
            if self.alert_candle_sell is None:
                self.alert_candle_sell = {'high': data.high, 'low': data.low, 'time': data.timestamp}
                return self._create_message(data, Opinion.BEARISH, 0.60,
                    f"ALERT CANDLE formed for SELL setup! Candle closed completely above 5 EMA. "
                    f"Alert Low: {data.low:.2f}. Now watching for break of this low.",
                    setup_name="5 EMA Sell Alert")
            else:
                if data.low >= self.alert_candle_sell['low']:
                    self.alert_candle_sell = {'high': data.high, 'low': data.low, 'time': data.timestamp}
                    return self._create_message(data, Opinion.BEARISH, 0.55,
                        f"Shifting Alert Candle. New candle also above EMA without breaking previous low. "
                        f"New Alert Low: {data.low:.2f}",
                        setup_name="5 EMA Sell Alert (shifted)")
        
        # Update buy alert candle
        if candle_below_ema:
            if self.alert_candle_buy is None:
                self.alert_candle_buy = {'high': data.high, 'low': data.low, 'time': data.timestamp}
                return self._create_message(data, Opinion.BULLISH, 0.55,
                    f"ALERT CANDLE formed for BUY setup! Candle closed completely below 5 EMA. "
                    f"Alert High: {data.high:.2f}. Watching for break above.",
                    setup_name="5 EMA Buy Alert")
        
        # Check for SELL signal
        if self.alert_candle_sell and not candle_above_ema and self.cooldown == 0:
            if data.close < self.alert_candle_sell['low']:
                sl = self.alert_candle_sell['high'] + 5
                entry = data.close
                risk = sl - entry
                target = entry - (risk * 3)
                
                msg = (f"🔥 5 EMA SELL SIGNAL TRIGGERED! Alert candle low {self.alert_candle_sell['low']:.2f} "
                       f"has been broken. This is my bread-and-butter setup with 60%+ win rate. "
                       f"Entry at {entry:.2f}, SL at Alert High {sl:.2f}, Target {target:.2f} for 1:3 R:R.")
                
                self.alert_candle_sell = None
                self.cooldown = 5
                
                return self._create_message(data, Opinion.STRONGLY_BEARISH, 0.88, msg,
                    setup_name="5 EMA Reversal SELL",
                    recommendation="BUY_PE", entry=entry, sl=sl, target=target, rr=3.0)
        
        # Check for BUY signal
        if self.alert_candle_buy and not candle_below_ema and self.cooldown == 0:
            if data.close > self.alert_candle_buy['high']:
                sl = self.alert_candle_buy['low'] - 5
                entry = data.close
                risk = entry - sl
                target = entry + (risk * 3)
                
                msg = (f"5 EMA BUY SIGNAL! Alert candle high {self.alert_candle_buy['high']:.2f} broken. "
                       f"Entry {entry:.2f}, SL {sl:.2f}, Target {target:.2f}. "
                       f"But I'll be honest - I prefer sell setups. They work better in current market.")
                
                self.alert_candle_buy = None
                self.cooldown = 5
                
                return self._create_message(data, Opinion.BULLISH, 0.70, msg,
                    setup_name="5 EMA Reversal BUY",
                    recommendation="BUY_CE", entry=entry, sl=sl, target=target, rr=3.0)
        
        # No setup
        return self._create_message(data, Opinion.NO_SETUP, 0.40,
            f"No 5 EMA setup right now. Price at {data.close:.2f}, EMA at {data.ema_5:.2f}. "
            f"Waiting for candle to close completely above or below EMA to form Alert Candle.")
    
    def respond(self, data: MarketSnapshot, other: AgentMessage) -> AgentMessage:
        if other.trade_recommendation == "BUY_PE" and self.alert_candle_sell:
            return self._create_message(data, Opinion.BEARISH, 0.85,
                f"I agree with {other.agent_name}'s bearish view. My 5 EMA setup is also pointing down. "
                f"Alert candle low at {self.alert_candle_sell['low']:.2f} is key level to watch.",
                responding_to=other.agent_name)
        elif other.trade_recommendation == "BUY_CE":
            return self._create_message(data, Opinion.NEUTRAL, 0.50,
                f"I'm cautious on {other.agent_name}'s bullish call. In my experience, "
                f"buy setups are less reliable. I prefer to wait for my 5 EMA sell setup.",
                responding_to=other.agent_name)
        else:
            return self._create_message(data, Opinion.NEUTRAL, 0.50,
                f"Noted {other.agent_name}'s view. Let me check if my 5 EMA criteria aligns.",
                responding_to=other.agent_name)
    
    def _create_message(self, data, opinion, confidence, message, setup_name=None,
                       recommendation=None, entry=None, sl=None, target=None, rr=None,
                       responding_to=None) -> AgentMessage:
        return AgentMessage(
            agent_name=self.name,
            trader_style=self.trader_style,
            timestamp=data.timestamp,
            opinion=opinion,
            confidence=confidence,
            message=message,
            setup_name=setup_name,
            trade_recommendation=recommendation,
            entry_price=entry,
            stop_loss=sl,
            target=target,
            risk_reward=rr,
            responding_to=responding_to
        )
    
    def reset_daily(self):
        self.alert_candle_sell = None
        self.alert_candle_buy = None
        self.cooldown = 0


# ==================== STOCK BURNER AGENT (Big Bar + 9/20 EMA) ====================

class StockBurnerAgent:
    """
    Implements Stock Burner's (Dinesh Kirola) strategies:
    
    1. Big Bar Strategy:
       - Big Bar = candle body > 2x average body
       - Wait for RETEST of Big Bar edge
       - Enter on bounce confirmation
       - SL = 10% premium, Target = 10-15% premium
    
    2. 9/20 EMA Crossover:
       - 9 EMA cross above 20 EMA + price above both → BUY CE
       - 9 EMA cross below 20 EMA + price below both → BUY PE
       - SL below crossover candle
       - Target = 1:2 R:R
    """
    
    def __init__(self):
        self.name = "StockBurner_EMA"
        self.trader_style = "Stock Burner (Dinesh Kirola)"
        self.history: List[MarketSnapshot] = []
        self.big_bar: Optional[Dict] = None
        self.prev_ema_9: Optional[float] = None
        self.prev_ema_20: Optional[float] = None
        self.cooldown = 0
        
    def analyze(self, data: MarketSnapshot) -> AgentMessage:
        self.history.append(data)
        if len(self.history) > 50:
            self.history.pop(0)
            
        if self.cooldown > 0:
            self.cooldown -= 1
            
        messages = []
        
        # ===== BIG BAR DETECTION =====
        if len(self.history) >= 10:
            avg_body = sum(abs(h.close - h.open) for h in self.history[-20:]) / min(20, len(self.history))
            current_body = abs(data.close - data.open)
            
            if current_body > avg_body * 2:
                direction = "bullish" if data.close > data.open else "bearish"
                self.big_bar = {
                    'high': data.high, 'low': data.low,
                    'direction': direction, 'time': data.timestamp
                }
                messages.append(f"BIG BAR detected! {direction.upper()} candle with body {current_body:.2f} "
                              f"(2x+ average). NOT entering on Big Bar - waiting for retest.")
        
        # ===== 9/20 EMA CROSSOVER =====
        if data.ema_9 and data.ema_20:
            if self.prev_ema_9 and self.prev_ema_20 and self.cooldown == 0:
                # Bearish crossover
                if self.prev_ema_9 >= self.prev_ema_20 and data.ema_9 < data.ema_20:
                    if data.close < data.ema_9 and data.close < data.ema_20:
                        if data.close < data.open:  # Red candle confirmation
                            sl = data.high + 10
                            entry = data.close
                            risk = sl - entry
                            target = entry - (risk * 2)
                            
                            self.prev_ema_9 = data.ema_9
                            self.prev_ema_20 = data.ema_20
                            self.cooldown = 5
                            
                            return self._create_message(data, Opinion.STRONGLY_BEARISH, 0.85,
                                f"🔥 9/20 EMA BEARISH CROSSOVER! 9 EMA ({data.ema_9:.2f}) just crossed below "
                                f"20 EMA ({data.ema_20:.2f}). Price at {data.close:.2f} is below both EMAs "
                                f"with red candle confirmation. This is my go-to setup! "
                                f"SL above candle high, target 1:2 R:R.",
                                setup_name="9/20 EMA Bearish Cross",
                                recommendation="BUY_PE", entry=entry, sl=sl, target=target, rr=2.0)
                
                # Bullish crossover
                if self.prev_ema_9 <= self.prev_ema_20 and data.ema_9 > data.ema_20:
                    if data.close > data.ema_9 and data.close > data.ema_20:
                        if data.close > data.open:  # Green candle
                            sl = data.low - 10
                            entry = data.close
                            risk = entry - sl
                            target = entry + (risk * 2)
                            
                            self.prev_ema_9 = data.ema_9
                            self.prev_ema_20 = data.ema_20
                            self.cooldown = 5
                            
                            return self._create_message(data, Opinion.BULLISH, 0.75,
                                f"9/20 EMA BULLISH CROSSOVER! 9 EMA crossed above 20 EMA. "
                                f"Price above both EMAs with green candle. Entry {entry:.2f}. "
                                f"But remember - my philosophy is 10% SL, 10-15% target. Don't get greedy!",
                                setup_name="9/20 EMA Bullish Cross",
                                recommendation="BUY_CE", entry=entry, sl=sl, target=target, rr=2.0)
            
            self.prev_ema_9 = data.ema_9
            self.prev_ema_20 = data.ema_20
        
        # No clear setup
        if messages:
            return self._create_message(data, Opinion.NEUTRAL, 0.50, " ".join(messages))
        
        ema9_str = f"{data.ema_9:.2f}" if data.ema_9 else "N/A"
        ema20_str = f"{data.ema_20:.2f}" if data.ema_20 else "N/A"
        return self._create_message(data, Opinion.NO_SETUP, 0.40,
            f"No 9/20 EMA crossover detected. 9 EMA at {ema9_str}, "
            f"20 EMA at {ema20_str}. Waiting for crossover with confirmation.")
    
    def respond(self, data: MarketSnapshot, other: AgentMessage) -> AgentMessage:
        if other.opinion in [Opinion.STRONGLY_BEARISH, Opinion.BEARISH]:
            if data.ema_9 and data.ema_20 and data.ema_9 < data.ema_20:
                return self._create_message(data, Opinion.BEARISH, 0.80,
                    f"Supporting {other.agent_name}! My EMAs confirm bearish bias. "
                    f"9 EMA ({data.ema_9:.2f}) is below 20 EMA ({data.ema_20:.2f}). Let's take this PUT!",
                    responding_to=other.agent_name)
            else:
                return self._create_message(data, Opinion.NEUTRAL, 0.55,
                    f"I hear {other.agent_name}, but my 9/20 EMAs aren't confirming yet. "
                    f"I need to see clear crossover before committing.",
                    responding_to=other.agent_name)
        else:
            return self._create_message(data, Opinion.NEUTRAL, 0.50,
                f"Watching {other.agent_name}'s analysis. Let me check my EMA structure.",
                responding_to=other.agent_name)
    
    def _create_message(self, data, opinion, confidence, message, setup_name=None,
                       recommendation=None, entry=None, sl=None, target=None, rr=None,
                       responding_to=None) -> AgentMessage:
        return AgentMessage(
            agent_name=self.name,
            trader_style=self.trader_style,
            timestamp=data.timestamp,
            opinion=opinion,
            confidence=confidence,
            message=message,
            setup_name=setup_name,
            trade_recommendation=recommendation,
            entry_price=entry,
            stop_loss=sl,
            target=target,
            risk_reward=rr,
            responding_to=responding_to
        )
    
    def reset_daily(self):
        self.big_bar = None
        self.cooldown = 0


# ==================== ANISH SINGH THAKUR AGENT (ORB + Traps) ====================

class AnishAgent:
    """
    Implements Anish Singh Thakur's (Booming Bulls) strategies:
    
    1. 10 AM Opening Range Breakout (DBY Strategy):
       - Wait until 10:00 AM
       - Mark high/low of first 45 minutes
       - Breakout above ORB high → BUY CE
       - Breakdown below ORB low → BUY PE
       - Need volume confirmation
       - Target = 1:2 to 1:3 R:R
    
    2. Bull/Bear Trap:
       - Price breaks resistance but fails → SELL (Bear Trap = BUY)
       - Price breaks support but fails → BUY (Bull Trap = SELL)
    """
    
    def __init__(self):
        self.name = "Anish_ORB"
        self.trader_style = "Anish Singh Thakur (Booming Bulls)"
        self.orb_high: Optional[float] = None
        self.orb_low: Optional[float] = None
        self.orb_set: bool = False
        self.breakout_done: bool = False
        self.current_date: Optional[date] = None
        self.morning_candles: List[MarketSnapshot] = []
        self.recent_highs: List[float] = []
        self.recent_lows: List[float] = []
        self.history: List[MarketSnapshot] = []
        self.cooldown = 0
        
    def analyze(self, data: MarketSnapshot) -> AgentMessage:
        self.history.append(data)
        if len(self.history) > 50:
            self.history.pop(0)
            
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
        
        # Track highs/lows for trap detection
        self.recent_highs.append(data.high)
        self.recent_lows.append(data.low)
        if len(self.recent_highs) > 20:
            self.recent_highs.pop(0)
            self.recent_lows.pop(0)
        
        # ===== OPENING RANGE BREAKOUT =====
        
        # Collect morning candles (9:15 - 10:00)
        if time(9, 15) <= current_time < time(10, 0):
            self.morning_candles.append(data)
            return self._create_message(data, Opinion.NO_SETUP, 0.40,
                f"Building Opening Range. Current high: {max(c.high for c in self.morning_candles):.2f}, "
                f"low: {min(c.low for c in self.morning_candles):.2f}. Wait until 10 AM for breakout setup.")
        
        # Set ORB at 10:00
        if current_time >= time(10, 0) and not self.orb_set and self.morning_candles:
            self.orb_high = max(c.high for c in self.morning_candles)
            self.orb_low = min(c.low for c in self.morning_candles)
            self.orb_set = True
            return self._create_message(data, Opinion.NEUTRAL, 0.60,
                f"Opening Range SET! ORB High: {self.orb_high:.2f}, ORB Low: {self.orb_low:.2f}. "
                f"Now watching for breakout with volume confirmation.",
                setup_name="ORB Levels Set")
        
        # Check for ORB breakout
        if self.orb_set and not self.breakout_done and self.cooldown == 0:
            volume_ok = not data.volume_ratio or data.volume_ratio > 1.0
            
            # Breakout above ORB high
            if data.close > self.orb_high and volume_ok:
                entry = data.close
                sl = data.low - 10
                risk = entry - sl
                target = entry + (risk * 2.5)
                
                self.breakout_done = True
                self.cooldown = 5
                
                return self._create_message(data, Opinion.BULLISH, 0.75,
                    f"🚀 ORB BREAKOUT ABOVE {self.orb_high:.2f}! Price closed at {data.close:.2f} "
                    f"with volume confirmation. This is my DBY strategy - wait for 10 AM, "
                    f"then trade the breakout. Entry {entry:.2f}, SL below candle, target 1:2.5 R:R.",
                    setup_name="10 AM ORB Breakout UP",
                    recommendation="BUY_CE", entry=entry, sl=sl, target=target, rr=2.5)
            
            # Breakdown below ORB low
            if data.close < self.orb_low and volume_ok:
                entry = data.close
                sl = data.high + 10
                risk = sl - entry
                target = entry - (risk * 2.5)
                
                self.breakout_done = True
                self.cooldown = 5
                
                return self._create_message(data, Opinion.STRONGLY_BEARISH, 0.80,
                    f"📉 ORB BREAKDOWN BELOW {self.orb_low:.2f}! Price at {data.close:.2f}. "
                    f"Strong bearish move out of Opening Range with volume. "
                    f"Entry {entry:.2f}, SL above candle, targeting 1:2.5 R:R.",
                    setup_name="10 AM ORB Breakdown",
                    recommendation="BUY_PE", entry=entry, sl=sl, target=target, rr=2.5)
        
        # ===== BULL/BEAR TRAP DETECTION =====
        if len(self.recent_highs) >= 10 and len(self.history) >= 2:
            resistance = max(self.recent_highs[-10:-1])
            support = min(self.recent_lows[-10:-1])
            prev = self.history[-2]
            
            # Bull Trap: broke above resistance but failed
            if prev.high > resistance and prev.close > resistance:
                if data.close < resistance and data.close < data.open:
                    entry = data.close
                    sl = prev.high + 10
                    risk = sl - entry
                    target = entry - (risk * 2)
                    
                    self.cooldown = 5
                    
                    return self._create_message(data, Opinion.STRONGLY_BEARISH, 0.82,
                        f"🪤 BULL TRAP detected at {resistance:.2f}! Price broke above but failed to hold. "
                        f"This is a classic trap - retail buys the breakout, smart money sells. "
                        f"Entry {entry:.2f}, SL above trap high, target 1:2.",
                        setup_name="Bull Trap",
                        recommendation="BUY_PE", entry=entry, sl=sl, target=target, rr=2.0)
            
            # Bear Trap: broke below support but failed
            if prev.low < support and prev.close < support:
                if data.close > support and data.close > data.open:
                    entry = data.close
                    sl = prev.low - 10
                    risk = entry - sl
                    target = entry + (risk * 2)
                    
                    self.cooldown = 5
                    
                    return self._create_message(data, Opinion.BULLISH, 0.75,
                        f"🪤 BEAR TRAP at {support:.2f}! Price broke below but bounced back. "
                        f"Shorts are trapped. Entry {entry:.2f}, SL below trap low.",
                        setup_name="Bear Trap",
                        recommendation="BUY_CE", entry=entry, sl=sl, target=target, rr=2.0)
        
        # No setup
        orb_status = ""
        if self.orb_set:
            orb_status = f"ORB High: {self.orb_high:.2f}, Low: {self.orb_low:.2f}. Price within range."
        
        return self._create_message(data, Opinion.NO_SETUP, 0.40,
            f"No ORB breakout or trap setup. {orb_status} Waiting for price to break ORB levels "
            f"or form a trap pattern.")
    
    def respond(self, data: MarketSnapshot, other: AgentMessage) -> AgentMessage:
        if other.opinion in [Opinion.STRONGLY_BEARISH, Opinion.BEARISH]:
            if self.orb_set and data.close < self.orb_low:
                return self._create_message(data, Opinion.BEARISH, 0.85,
                    f"Confirming {other.agent_name}'s bearish view! Price is below my ORB low "
                    f"at {self.orb_low:.2f}. Bearish momentum confirmed.",
                    responding_to=other.agent_name)
        
        return self._create_message(data, Opinion.NEUTRAL, 0.50,
            f"Watching {other.agent_name}'s call. Let me cross-check with my ORB levels and trap patterns.",
            responding_to=other.agent_name)
    
    def _create_message(self, data, opinion, confidence, message, setup_name=None,
                       recommendation=None, entry=None, sl=None, target=None, rr=None,
                       responding_to=None) -> AgentMessage:
        return AgentMessage(
            agent_name=self.name,
            trader_style=self.trader_style,
            timestamp=data.timestamp,
            opinion=opinion,
            confidence=confidence,
            message=message,
            setup_name=setup_name,
            trade_recommendation=recommendation,
            entry_price=entry,
            stop_loss=sl,
            target=target,
            risk_reward=rr,
            responding_to=responding_to
        )
    
    def reset_daily(self):
        self.orb_high = None
        self.orb_low = None
        self.orb_set = False
        self.breakout_done = False
        self.morning_candles = []
        self.cooldown = 0


# ==================== RISK MANAGER AGENT ====================

class RiskManagerAgent:
    """
    Risk management and position sizing.
    Conservative, always thinking about capital preservation.
    """
    
    def __init__(self, capital: float = 500000):
        self.name = "RiskManager"
        self.trader_style = "Risk Management"
        self.capital = capital
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.max_risk_per_trade = capital * 0.02
        self.max_daily_loss = capital * 0.04
        
    def analyze(self, data: MarketSnapshot) -> AgentMessage:
        current_time = data.timestamp.time()
        
        # Check daily limits
        if self.daily_pnl <= -self.max_daily_loss:
            return self._create_message(data, Opinion.NO_SETUP, 1.0,
                f"🛑 DAILY LOSS LIMIT HIT! P&L: ₹{self.daily_pnl:,.0f}. "
                f"No more trades today. Capital preservation is #1 priority.")
        
        if self.daily_trades >= 5:
            return self._create_message(data, Opinion.NO_SETUP, 0.90,
                f"Max trades ({self.daily_trades}) for today reached. "
                f"Overtrading is the enemy of profits.")
        
        # Time checks
        if current_time < time(9, 35):
            return self._create_message(data, Opinion.NO_SETUP, 0.85,
                f"Too early - first 20 minutes are volatile. Wait for market to settle.")
        
        if current_time > time(14, 30):
            return self._create_message(data, Opinion.NO_SETUP, 0.80,
                f"Late in day. Theta decay accelerates. Avoid new positions.")
        
        # Volatility check
        if data.atr:
            vol = data.atr / data.close * 100
            if vol > 1.5:
                return self._create_message(data, Opinion.NEUTRAL, 0.70,
                    f"⚠️ High volatility ({vol:.2f}%). Reduce position size by 50%.")
        
        return self._create_message(data, Opinion.NEUTRAL, 0.70,
            f"Risk checks passed. Daily P&L: ₹{self.daily_pnl:,.0f}, Trades: {self.daily_trades}/5.")
    
    def respond(self, data: MarketSnapshot, other: AgentMessage) -> AgentMessage:
        if other.trade_recommendation in ["BUY_CE", "BUY_PE"] and other.stop_loss:
            risk_points = abs(other.entry_price - other.stop_loss)
            risk_per_lot = risk_points * 50
            max_lots = int(self.max_risk_per_trade / risk_per_lot) if risk_per_lot > 0 else 1
            max_lots = max(1, min(max_lots, 3))
            risk_amount = risk_per_lot * max_lots
            
            if risk_amount <= self.max_risk_per_trade:
                return self._create_message(data, other.opinion, other.confidence * 0.95,
                    f"✅ APPROVED! {other.agent_name}'s trade passes risk check. "
                    f"Risk: ₹{risk_amount:,.0f} for {max_lots} lots. Within limits. "
                    f"R:R of 1:{other.risk_reward:.1f} is acceptable. Execute with {max_lots} lots.",
                    responding_to=other.agent_name,
                    metadata={'approved_lots': max_lots})
            else:
                return self._create_message(data, Opinion.NEUTRAL, 0.60,
                    f"⚠️ Risk too high on {other.agent_name}'s trade. "
                    f"Reduce to 1 lot or tighten stop loss.",
                    responding_to=other.agent_name,
                    metadata={'approved_lots': 1})
        
        return self._create_message(data, Opinion.NEUTRAL, 0.60,
            f"No trade to evaluate from {other.agent_name}.",
            responding_to=other.agent_name)
    
    def _create_message(self, data, opinion, confidence, message, responding_to=None, metadata=None):
        return AgentMessage(
            agent_name=self.name,
            trader_style=self.trader_style,
            timestamp=data.timestamp,
            opinion=opinion,
            confidence=confidence,
            message=message,
            responding_to=responding_to,
            metadata=metadata or {}
        )
    
    def update_pnl(self, pnl: float):
        self.daily_pnl += pnl
        self.daily_trades += 1
    
    def reset_daily(self):
        self.daily_pnl = 0.0
        self.daily_trades = 0


# ==================== MODERATOR ====================

class IndianTraderModerator:
    """
    Facilitates discussion between Indian trader agents and extracts decision.
    """
    
    def __init__(self):
        self.name = "Moderator"
        
    def facilitate(self, data: MarketSnapshot, agents: List) -> Conversation:
        conversation = Conversation(timestamp=data.timestamp, market_data=data)
        
        # Round 1: Each agent analyzes
        for agent in agents:
            msg = agent.analyze(data)
            conversation.add_message(msg)
        
        # Round 2: Agents respond to trade recommendations
        trade_msgs = [m for m in conversation.messages 
                     if m.trade_recommendation in ["BUY_CE", "BUY_PE"]]
        
        if trade_msgs:
            best_signal = max(trade_msgs, key=lambda m: m.confidence)
            
            # Other agents respond
            for agent in agents:
                if agent.name != best_signal.agent_name and hasattr(agent, 'respond'):
                    response = agent.respond(data, best_signal)
                    conversation.add_message(response)
        
        return conversation
    
    def extract_decision(self, conversation: Conversation) -> Optional[TradeDecision]:
        # Collect votes
        bullish = []
        bearish = []
        
        for msg in conversation.messages:
            if msg.opinion in [Opinion.STRONGLY_BULLISH, Opinion.BULLISH]:
                bullish.append((msg.agent_name, msg.confidence, msg))
            elif msg.opinion in [Opinion.STRONGLY_BEARISH, Opinion.BEARISH]:
                bearish.append((msg.agent_name, msg.confidence, msg))
        
        bull_score = sum(c for _, c, _ in bullish)
        bear_score = sum(c for _, c, _ in bearish)
        total = bull_score + bear_score
        
        if total == 0:
            conversation.final_decision = "NO_TRADE (No consensus)"
            return None
        
        # Need majority consensus
        if bear_score / total > 0.5 and len(bearish) >= 2:
            action = "BUY_PE"
            supporting = [n for n, _, _ in bearish]
            opposing = [n for n, _, _ in bullish]
            trade_msg = next((m for _, _, m in bearish if m.trade_recommendation == "BUY_PE" and m.stop_loss), None)
        elif bull_score / total > 0.5 and len(bullish) >= 2:
            action = "BUY_CE"
            supporting = [n for n, _, _ in bullish]
            opposing = [n for n, _, _ in bearish]
            trade_msg = next((m for _, _, m in bullish if m.trade_recommendation == "BUY_CE" and m.stop_loss), None)
        else:
            conversation.final_decision = f"NO_TRADE (Split: Bull {bull_score/total:.0%}, Bear {bear_score/total:.0%})"
            return None
        
        if not trade_msg:
            conversation.final_decision = f"{action} but no clear parameters"
            return None
        
        # Get lots from RiskManager
        risk_msg = next((m for m in conversation.messages 
                        if m.agent_name == "RiskManager" and m.metadata.get('approved_lots')), None)
        lots = risk_msg.metadata['approved_lots'] if risk_msg else 2
        
        conversation.final_decision = f"{action} @ {trade_msg.entry_price:.2f}"
        conversation.consensus_reached = True
        conversation.winning_strategy = trade_msg.setup_name
        
        return TradeDecision(
            timestamp=conversation.timestamp,
            action=action,
            entry_price=trade_msg.entry_price,
            stop_loss=trade_msg.stop_loss,
            target=trade_msg.target,
            lots=lots,
            confidence=trade_msg.confidence,
            strategy_used=trade_msg.setup_name or "Unknown",
            supporting_agents=supporting,
            opposing_agents=opposing,
            conversation=conversation
        )


# ==================== ORCHESTRATOR ====================

class IndianTraderOrchestrator:
    """
    Main orchestrator for conversational Indian trader agents.
    """
    
    def __init__(self, capital: float = 500000, verbose: bool = True):
        self.capital = capital
        self.verbose = verbose
        
        # Initialize agents based on Indian traders (Anish removed - ORB underperformed)
        self.subhashish = SubhashishAgent()
        self.stock_burner = StockBurnerAgent()
        self.risk_manager = RiskManagerAgent(capital)
        
        self.agents = [
            self.subhashish,
            self.stock_burner,
            self.risk_manager,
        ]
        
        self.moderator = IndianTraderModerator()
        
        # State
        self.current_position: Optional[Dict] = None
        self.trade_history: List[Dict] = []
        self.conversations: List[Conversation] = []
        self.current_date: Optional[date] = None
        
    def reset_daily(self):
        self.risk_manager.reset_daily()
        self.subhashish.reset_daily()
        self.stock_burner.reset_daily()
        
    def process_candle(self, data: MarketSnapshot) -> Optional[TradeDecision]:
        current_date = data.timestamp.date()
        current_time = data.timestamp.time()
        
        if self.current_date != current_date:
            self.current_date = current_date
            self.reset_daily()
        
        if not (time(9, 20) <= current_time <= time(14, 45)):
            return None
        
        if self.current_position:
            self._check_exit(data)
            return None
        
        # Facilitate agent discussion
        conversation = self.moderator.facilitate(data, self.agents)
        self.conversations.append(conversation)
        
        # Extract decision
        decision = self.moderator.extract_decision(conversation)
        
        if self.verbose and decision:
            print(conversation.get_transcript())
        
        if decision and decision.action in ["BUY_CE", "BUY_PE"]:
            self.current_position = {
                'entry_time': data.timestamp,
                'action': decision.action,
                'entry': decision.entry_price,
                'sl': decision.stop_loss,
                'target': decision.target,
                'lots': decision.lots,
                'strategy': decision.strategy_used,
            }
        
        return decision
    
    def _check_exit(self, data: MarketSnapshot):
        if not self.current_position:
            return
        
        pos = self.current_position
        entry = pos['entry']
        sl = pos['sl']
        target = pos['target']
        action = pos['action']
        
        exit_trade = False
        exit_reason = ""
        exit_price = data.close
        
        if action == "BUY_CE":
            if data.low <= sl:
                exit_trade, exit_reason, exit_price = True, "Stop Loss", sl
            elif data.high >= target:
                exit_trade, exit_reason, exit_price = True, "Target", target
        else:
            if data.high >= sl:
                exit_trade, exit_reason, exit_price = True, "Stop Loss", sl
            elif data.low <= target:
                exit_trade, exit_reason, exit_price = True, "Target", target
        
        if data.timestamp.time() >= time(15, 10):
            exit_trade, exit_reason = True, "EOD Exit"
        
        if exit_trade:
            pnl_points = (exit_price - entry) if action == "BUY_CE" else (entry - exit_price)
            pnl_rupees = pnl_points * pos['lots'] * 50
            
            self.trade_history.append({
                'entry_time': pos['entry_time'],
                'exit_time': data.timestamp,
                'action': action,
                'entry': entry,
                'exit': exit_price,
                'pnl': pnl_rupees,
                'reason': exit_reason,
                'strategy': pos['strategy'],
            })
            
            self.risk_manager.update_pnl(pnl_rupees)
            self.current_position = None
            
            if self.verbose:
                sym = "🟢" if pnl_rupees > 0 else "🔴"
                print(f"\n{sym} EXIT ({exit_reason}): P&L ₹{pnl_rupees:,.2f} [{pos['strategy']}]")
    
    def get_statistics(self) -> Dict:
        if not self.trade_history:
            return {"error": "No trades"}
        
        trades = self.trade_history
        winners = [t for t in trades if t['pnl'] > 0]
        losers = [t for t in trades if t['pnl'] < 0]
        
        total_pnl = sum(t['pnl'] for t in trades)
        gross_profit = sum(t['pnl'] for t in winners) if winners else 0
        gross_loss = abs(sum(t['pnl'] for t in losers)) if losers else 1
        
        # By strategy
        strategy_stats = {}
        for t in trades:
            s = t['strategy']
            if s not in strategy_stats:
                strategy_stats[s] = {'trades': 0, 'pnl': 0, 'wins': 0}
            strategy_stats[s]['trades'] += 1
            strategy_stats[s]['pnl'] += t['pnl']
            if t['pnl'] > 0:
                strategy_stats[s]['wins'] += 1
        
        return {
            "total_trades": len(trades),
            "winners": len(winners),
            "losers": len(losers),
            "win_rate": len(winners) / len(trades) * 100 if trades else 0,
            "profit_factor": gross_profit / gross_loss if gross_loss > 0 else float('inf'),
            "total_pnl": total_pnl,
            "avg_win": gross_profit / len(winners) if winners else 0,
            "avg_loss": sum(t['pnl'] for t in losers) / len(losers) if losers else 0,
            "strategy_breakdown": strategy_stats,
        }


if __name__ == "__main__":
    print("=" * 70)
    print("CONVERSATIONAL INDIAN TRADER AGENTS")
    print("Subhashish Pani | Stock Burner | Anish Singh Thakur")
    print("=" * 70)
    
    orchestrator = IndianTraderOrchestrator(verbose=True)
    
    print("\n🎯 Agents & Their Strategies:")
    for agent in orchestrator.agents:
        print(f"   • {agent.name}: {agent.trader_style}")
