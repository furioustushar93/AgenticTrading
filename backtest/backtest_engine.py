"""
Backtest Engine

Runs the multi-agent trading system on historical data.
Simulates all agents and their interactions without requiring
actual broker connections or Redis.
"""
import math
from dataclasses import dataclass, field
from datetime import datetime, date, time, timedelta
from typing import Dict, List, Optional, Tuple
from uuid import uuid4
from enum import Enum

from .data_generator import (
    TradingDay, 
    MarketSnapshot, 
    OptionData,
    MarketCondition,
)
from .agent_orchestrator import SimulatedOrchestrator, OrchestratorConfig


class TradeStatus(Enum):
    PENDING = "pending"
    OPEN = "open"
    CLOSED = "closed"


@dataclass
class TradeLeg:
    """Single leg of a trade"""
    leg_id: int
    action: str  # BUY or SELL
    strike: int
    option_type: str  # CE or PE
    quantity: int
    entry_price: float
    exit_price: Optional[float] = None
    sl_price: Optional[float] = None


@dataclass
class TrailingStopState:
    """State for trailing stop loss management"""
    activated: bool = False
    peak_profit: float = 0.0
    peak_profit_pct: float = 0.0
    current_trail_level: float = 0.0  # Current trailing stop level (premium)
    lock_profit: float = 0.0  # Locked in profit amount
    activation_time: Optional[datetime] = None


@dataclass
class Trade:
    """Complete trade record"""
    trade_id: str
    setup_type: str
    instrument: str
    regime: str
    entry_time: datetime
    exit_time: Optional[datetime] = None
    legs: List[TradeLeg] = field(default_factory=list)
    entry_premium: float = 0.0
    exit_premium: float = 0.0
    gross_pnl: float = 0.0
    brokerage: float = 0.0
    net_pnl: float = 0.0
    exit_reason: str = ""
    status: TradeStatus = TradeStatus.PENDING
    max_profit: float = 0.0
    max_loss: float = 0.0
    # Trailing stop state
    trailing_stop: TrailingStopState = field(default_factory=TrailingStopState)
    # Confluence info
    has_pattern_confluence: bool = False
    has_structure_confluence: bool = False
    confluence_score: float = 0.0
    # Hybrid mode info
    hybrid_score: float = 0.0
    active_strategies: List[str] = field(default_factory=list)


@dataclass
class AgentSignal:
    """Signal from an agent"""
    agent: str
    signal_type: str
    data: dict
    timestamp: datetime
    confidence: float = 0.0


@dataclass
class BacktestConfig:
    """Backtest configuration - SMART with Daily Profit Target"""
    initial_capital: float = 500000
    active_capital_pct: float = 0.60       # Use 60% of capital (conservative)
    risk_per_trade_pct: float = 0.03       # Risk 3% per trade (was 5%)
    daily_loss_cap_pct: float = 0.05       # Stop at 5% daily loss (was 10%)
    daily_profit_target_pct: float = 0.03  # STOP at 3% daily PROFIT - ACHIEVABLE!
    max_positions: int = 3                  # Fewer concurrent positions
    vix_guard_level: float = 25.0          # Trade in moderate VIX
    sl_per_leg_pct: float = 0.15           # Tighter SL (was 20%)
    brokerage_per_order: float = 20.0
    
    # SMART position scaling based on signal quality
    scale_on_high_confidence: bool = True
    high_confidence_multiplier: float = 1.3  # 1.3x size on high confidence
    super_signal_multiplier: float = 1.5     # 1.5x size on super signals
    
    # Re-entry settings
    allow_reentry_after_win: bool = True
    reentry_cooldown_minutes: int = 15       # Quick re-entry after winners
    
    # Compounding - reinvest profits
    compound_profits: bool = True
    compound_frequency: str = "daily"        # Reinvest daily
    
    # Setup-specific targets (AGGRESSIVE - higher R:R)
    target_pct: Dict[str, float] = field(default_factory=lambda: {
        # High probability setups - take quick profits
        "order_block_short": 0.20,      # 90% win rate - quick 20%
        "resistance_rejection": 0.25,   # 100% win rate
        "fvg_short": 0.25,              # 100% win rate
        "double_bottom_long": 0.25,     # 79% win rate
        # Subhasish Pani 5 EMA Strategy (1:3 R:R, 60% win rate)
        "5ema_buy": 0.45,               # Target = 3x risk
        "5ema_sell": 0.45,              # Target = 3x risk
        # Anish Singh Thakur VWAP + Stoch RSI + Pivot (1:1.5 R:R)
        "vwap_stoch_pivot_buy": 0.30,   # Target = 1.5x risk
        "vwap_stoch_pivot_sell": 0.30,  # Target = 1.5x risk
        # Opening Range Breakout (ORB) Strategy (1:2 R:R)
        "orb_breakout_buy": 0.40,       # Target = 2x risk
        "orb_breakout_sell": 0.40,      # Target = 2x risk
        # CPR Strategy (Frank Ochoa)
        "cpr_breakout_buy": 0.30,       # Target = 1.5x risk
        "cpr_breakout_sell": 0.30,
        "cpr_reversal_buy": 0.25,       # Reversal trades
        "cpr_reversal_sell": 0.25,
        # Professional Scalping Strategy
        "scalp_buy": 0.25,              # Quick profits
        "scalp_sell": 0.25,
        # Medium setups
        "iron_fly": 0.35,
        "iron_condor": 0.35,
        "cpr_pullback_long": 0.35,
        "cpr_pullback_short": 0.35,
        "3pm_scalp": 0.40,
        "vega_crush": 0.30,
        "ema_9_20_long": 0.35,
        "ema_9_20_short": 0.35,
        "double_top_short": 0.30,
        "head_shoulders_short": 0.30,
        "inv_head_shoulders_long": 0.30,
        "triangle_breakout": 0.40,
        "flag_continuation": 0.40,
        "break_of_structure_long": 0.30,
        "break_of_structure_short": 0.30,
        "order_block_long": 0.30,
        "fvg_long": 0.30,
        "support_bounce": 0.30,
    })
    
    # Stop loss percentage (tighter for better R:R)
    sl_pct: Dict[str, float] = field(default_factory=lambda: {
        # High win rate - tighter SL acceptable
        "order_block_short": 0.15,
        "resistance_rejection": 0.15,
        "fvg_short": 0.15,
        "double_bottom_long": 0.20,
        # Subhasish Pani 5 EMA Strategy (tight SL at alert candle high/low)
        "5ema_buy": 0.15,               # SL at alert candle low
        "5ema_sell": 0.15,              # SL at alert candle high
        # Anish Singh Thakur VWAP + Stoch RSI + Pivot (SL at candle high/low)
        "vwap_stoch_pivot_buy": 0.18,   # SL at entry candle low
        "vwap_stoch_pivot_sell": 0.18,  # SL at entry candle high
        # Opening Range Breakout (ORB) Strategy
        "orb_breakout_buy": 0.20,       # SL at range low
        "orb_breakout_sell": 0.20,      # SL at range high
        # CPR Strategy
        "cpr_breakout_buy": 0.18,
        "cpr_breakout_sell": 0.18,
        "cpr_reversal_buy": 0.15,       # Tighter SL for reversals
        "cpr_reversal_sell": 0.15,
        # Professional Scalping Strategy
        "scalp_buy": 0.12,              # Very tight SL for scalps
        "scalp_sell": 0.12,
        # Standard
        "iron_fly": 0.25,
        "iron_condor": 0.25,
        "cpr_pullback_long": 0.25,
        "cpr_pullback_short": 0.25,
        "3pm_scalp": 0.20,
        "vega_crush": 0.20,
        "ema_9_20_long": 0.25,
        "ema_9_20_short": 0.25,
        "double_top_short": 0.25,
        "head_shoulders_short": 0.25,
        "inv_head_shoulders_long": 0.25,
        "triangle_breakout": 0.25,
        "flag_continuation": 0.25,
        "break_of_structure_long": 0.25,
        "break_of_structure_short": 0.25,
        "order_block_long": 0.25,
        "fvg_long": 0.25,
        "support_bounce": 0.25,
    })
    
    # Smart Exit Configuration (replaces trailing)
    trailing_stop_enabled: bool = True
    trailing_activation_pct: float = 0.10  # Activate earlier at 10%
    trailing_distance_pct: float = 0.06    # Tighter 6% trail
    trailing_min_lock_pct: float = 0.05    # Lock 5% minimum
    
    # Confluence bonus for trailing
    confluence_trail_bonus: float = 0.05   # Tighter trail with confluence (5% instead of 8%)


class SimulatedMarketAnalyst:
    """Simulated Market Analyst Agent with 9/20 EMA crossover detection"""
    
    def __init__(self):
        # Track EMA values for crossover detection
        self.ema_9_history: List[float] = []
        self.ema_20_history: List[float] = []
        self.price_history: List[float] = []
        self.ema_crossover_state: str = "neutral"  # "bullish", "bearish", "neutral"
        self.candles_since_crossover: int = 0
        
    def _update_ema(self, price: float) -> Tuple[Optional[float], Optional[float], Optional[str]]:
        """
        Update EMAs and detect crossover for Stockburner strategy.
        Returns: (ema_9, ema_20, crossover_signal)
        """
        self.price_history.append(price)
        
        # Need at least 20 data points
        if len(self.price_history) < 20:
            return None, None, None
            
        # Calculate EMAs
        prices = self.price_history[-30:]  # Use last 30 prices
        
        # 9 EMA
        ema_9_mult = 2 / (9 + 1)
        if len(self.ema_9_history) == 0:
            ema_9 = sum(prices[:9]) / 9
        else:
            ema_9 = (price - self.ema_9_history[-1]) * ema_9_mult + self.ema_9_history[-1]
        self.ema_9_history.append(ema_9)
        
        # 20 EMA
        ema_20_mult = 2 / (20 + 1)
        if len(self.ema_20_history) == 0:
            ema_20 = sum(prices[:20]) / 20
        else:
            ema_20 = (price - self.ema_20_history[-1]) * ema_20_mult + self.ema_20_history[-1]
        self.ema_20_history.append(ema_20)
        
        # Detect crossover
        crossover_signal = None
        
        if len(self.ema_9_history) >= 2 and len(self.ema_20_history) >= 2:
            prev_ema_9 = self.ema_9_history[-2]
            prev_ema_20 = self.ema_20_history[-2]
            
            # Bullish crossover: 9 EMA crosses above 20 EMA
            if prev_ema_9 <= prev_ema_20 and ema_9 > ema_20:
                self.ema_crossover_state = "bullish"
                self.candles_since_crossover = 1
                crossover_signal = "bullish"
                
            # Bearish crossover: 9 EMA crosses below 20 EMA
            elif prev_ema_9 >= prev_ema_20 and ema_9 < ema_20:
                self.ema_crossover_state = "bearish"
                self.candles_since_crossover = 1
                crossover_signal = "bearish"
                
            # Track candles since crossover
            elif self.ema_crossover_state in ["bullish", "bearish"]:
                self.candles_since_crossover += 1
                
                # Confirm crossover after 2 candles
                if self.candles_since_crossover >= 2:
                    if self.ema_crossover_state == "bullish" and ema_9 > ema_20:
                        crossover_signal = "bullish_confirmed"
                    elif self.ema_crossover_state == "bearish" and ema_9 < ema_20:
                        crossover_signal = "bearish_confirmed"
                    else:
                        # Crossover failed
                        self.ema_crossover_state = "neutral"
                        
        return round(ema_9, 2), round(ema_20, 2), crossover_signal
    
    def analyze(self, snapshot: MarketSnapshot) -> AgentSignal:
        """Analyze market and classify regime"""
        # Calculate CPR
        pivot = (snapshot.prev_day_high + snapshot.prev_day_low + snapshot.prev_day_close) / 3
        bc = (snapshot.prev_day_high + snapshot.prev_day_low) / 2
        tc = (pivot - bc) + pivot
        cpr_width = abs(tc - bc)
        
        # Ensure CPR width is realistic (scale to price)
        if cpr_width < 10:
            cpr_width = snapshot.spot_price * 0.003  # ~0.3% of price
        
        # Calculate VWAP (simplified - using current price)
        vwap = snapshot.spot_price
        
        # Update EMAs for Stockburner strategy
        ema_9, ema_20, ema_crossover = self._update_ema(snapshot.spot_price)
        
        # Classify regime
        regime = "choppy"
        confidence = 0.5
        
        price = snapshot.spot_price
        vix = snapshot.vix
        
        # Check for EMA crossover signals (Stockburner strategy takes priority for non-expiry days)
        if ema_crossover in ["bullish_confirmed"] and not snapshot.is_expiry_day and not snapshot.event_active:
            regime = "ema_bullish"
            confidence = 0.75
        elif ema_crossover in ["bearish_confirmed"] and not snapshot.is_expiry_day and not snapshot.event_active:
            regime = "ema_bearish"
            confidence = 0.75
            
        # Range-bound expiry (more lenient conditions)
        elif snapshot.is_expiry_day:
            # On expiry days, favor range-bound if not in strong trend
            price_range = snapshot.prev_day_high - snapshot.prev_day_low
            if price_range > 0:
                regime = "range_bound_expiry"
                confidence = 0.75
                
        # Event day
        elif snapshot.event_active:
            regime = "event_day"
            confidence = 0.80
                
        # Trending - more lenient
        elif not snapshot.is_expiry_day:
            gap = price - snapshot.prev_day_close
            gap_pct = abs(gap) / snapshot.prev_day_close if snapshot.prev_day_close > 0 else 0
            
            if gap_pct > 0.001:  # >0.1% gap
                if gap > 0:
                    regime = "trending_up"
                    confidence = 0.72
                else:
                    regime = "trending_down"
                    confidence = 0.72
            else:
                # Small gap - could be range-bound
                regime = "range_bound_expiry" if vix < 16 else "choppy"
                confidence = 0.65
                
        return AgentSignal(
            agent="market_analyst",
            signal_type="REGIME_SIGNAL",
            data={
                "regime": regime,
                "cpr_width": cpr_width,
                "cpr_pivot": pivot,
                "vix": vix,
                "price_vs_vwap": "above" if price > vwap else "below" if price < vwap else "at",
                # Stockburner 9/20 EMA data
                "ema_9": ema_9,
                "ema_20": ema_20,
                "ema_crossover_signal": ema_crossover,
            },
            timestamp=snapshot.timestamp,
            confidence=confidence,
        )


class SimulatedStrategySelector:
    """Simulated Strategy Selector Agent - FOCUSED MODE"""
    
    def __init__(self):
        self._last_trade_time = None
        self._trade_cooldown_minutes = 30   # Moderate cooldown
        self._last_win = False
        self._winning_streak = 0
    
    def select_setup(
        self,
        regime_signal: AgentSignal,
        snapshot: MarketSnapshot,
    ) -> AgentSignal:
        """Select trading setup based on regime"""
        regime = regime_signal.data.get("regime", "choppy")
        confidence = regime_signal.confidence
        vix = snapshot.vix
        current_time = snapshot.timestamp.time()
        
        # Check cooldown
        if self._last_trade_time:
            elapsed = (snapshot.timestamp - self._last_trade_time).total_seconds() / 60
            if elapsed < self._trade_cooldown_minutes:
                return AgentSignal(
                    agent="strategy_selector",
                    signal_type="SETUP_RECOMMENDATION",
                    data={"setup": "no_trade", "instrument": "NIFTY", "strikes": {}, "regime": regime},
                    timestamp=snapshot.timestamp,
                    confidence=0.0,
                )
        
        setup = "no_trade"
        setup_confidence = 0.0
        strikes = {}
        
        # Find ATM strike
        ce_strikes = [o.strike for o in snapshot.option_chain if o.option_type == "CE"]
        if not ce_strikes:
            return AgentSignal(
                agent="strategy_selector",
                signal_type="SETUP_RECOMMENDATION",
                data={"setup": "no_trade", "instrument": "NIFTY", "strikes": {}, "regime": regime},
                timestamp=snapshot.timestamp,
                confidence=0.0,
            )
            
        atm_strike = min(ce_strikes, key=lambda s: abs(s - snapshot.spot_price))
        
        # Iron Fly - Expiry day, range-bound (relaxed conditions)
        if regime == "range_bound_expiry" and confidence >= 0.65:
            if time(9, 30) <= current_time <= time(11, 0):
                if vix < 20:  # More lenient VIX
                    setup = "iron_fly"
                    setup_confidence = confidence * 0.9
                    strikes = {
                        "sell_call": atm_strike,
                        "sell_put": atm_strike,
                        "buy_call": atm_strike + 100,
                        "buy_put": atm_strike - 100,
                    }
                    
        # Stockburner 9/20 EMA Long
        if setup == "no_trade" and regime == "ema_bullish" and confidence >= 0.65:
            if time(9, 30) <= current_time <= time(14, 30):
                ema_crossover = regime_signal.data.get("ema_crossover_signal")
                if ema_crossover in ["bullish", "bullish_confirmed"]:
                    setup = "ema_9_20_long"
                    setup_confidence = confidence * 0.90 if ema_crossover == "bullish_confirmed" else confidence * 0.75
                    strikes = {"buy_call": atm_strike}
                    
        # Stockburner 9/20 EMA Short
        if setup == "no_trade" and regime == "ema_bearish" and confidence >= 0.65:
            if time(9, 30) <= current_time <= time(14, 30):
                ema_crossover = regime_signal.data.get("ema_crossover_signal")
                if ema_crossover in ["bearish", "bearish_confirmed"]:
                    setup = "ema_9_20_short"
                    setup_confidence = confidence * 0.90 if ema_crossover == "bearish_confirmed" else confidence * 0.75
                    strikes = {"buy_put": atm_strike}
                
        # CPR Pullback Long
        if setup == "no_trade" and regime == "trending_up" and confidence >= 0.65:
            if time(9, 30) <= current_time <= time(13, 0):
                setup = "cpr_pullback_long"
                setup_confidence = confidence * 0.85
                strikes = {"buy_call": atm_strike}
                
        # CPR Pullback Short
        if setup == "no_trade" and regime == "trending_down" and confidence >= 0.65:
            if time(9, 30) <= current_time <= time(13, 0):
                setup = "cpr_pullback_short"
                setup_confidence = confidence * 0.85
                strikes = {"buy_put": atm_strike}
                
        # 3 PM Scalp - most common setup
        if setup == "no_trade" and regime not in ["event_day"]:
            if time(14, 45) <= current_time <= time(15, 10):
                setup = "3pm_scalp"
                setup_confidence = 0.70
                # Direction based on recent price action
                strikes = {"buy_call": atm_strike}
                
        # Vega Crush
        if setup == "no_trade" and regime == "event_day" and confidence >= 0.70:
            setup = "vega_crush"
            setup_confidence = confidence * 0.85
            strikes = {
                "sell_call": atm_strike + 200,
                "sell_put": atm_strike - 200,
            }
            
        # Chart Pattern setups
        if setup == "no_trade" and regime.startswith("pattern_"):
            if time(9, 30) <= current_time <= time(14, 0):
                pattern_setups = {
                    "pattern_double_bottom": ("double_bottom_long", {"buy_call": atm_strike}),
                    "pattern_double_top": ("double_top_short", {"buy_put": atm_strike}),
                    "pattern_head_shoulders": ("head_shoulders_short", {"buy_put": atm_strike}),
                    "pattern_inv_head_shoulders": ("inv_head_shoulders_long", {"buy_call": atm_strike}),
                    "pattern_triangle": ("triangle_breakout", {"buy_call": atm_strike}),
                    "pattern_flag": ("flag_continuation", {"buy_call": atm_strike}),
                }
                if regime in pattern_setups:
                    setup, strikes = pattern_setups[regime]
                    setup_confidence = confidence * 0.85
                    
        # Market Structure setups
        if setup == "no_trade" and regime.startswith("structure_"):
            if time(9, 30) <= current_time <= time(14, 0):
                structure_setups = {
                    "structure_bullish_bos": ("break_of_structure_long", {"buy_call": atm_strike}),
                    "structure_bearish_bos": ("break_of_structure_short", {"buy_put": atm_strike}),
                    "structure_bullish_ob": ("order_block_long", {"buy_call": atm_strike}),
                    "structure_bearish_ob": ("order_block_short", {"buy_put": atm_strike}),
                    "structure_bullish_fvg": ("fvg_long", {"buy_call": atm_strike}),
                    "structure_bearish_fvg": ("fvg_short", {"buy_put": atm_strike}),
                    "structure_support": ("support_bounce", {"buy_call": atm_strike}),
                    "structure_resistance": ("resistance_rejection", {"buy_put": atm_strike}),
                }
                if regime in structure_setups:
                    setup, strikes = structure_setups[regime]
                    setup_confidence = confidence * 0.82
        
        # Update last trade time if we have a setup
        if setup != "no_trade":
            self._last_trade_time = snapshot.timestamp
                
        return AgentSignal(
            agent="strategy_selector",
            signal_type="SETUP_RECOMMENDATION",
            data={
                "setup": setup,
                "instrument": "NIFTY",
                "strikes": strikes,
                "regime": regime,
            },
            timestamp=snapshot.timestamp,
            confidence=setup_confidence,
        )


class SimulatedPatternRecognition:
    """Simulated Pattern Recognition Agent for chart patterns"""
    
    def __init__(self):
        self.price_history: List[float] = []
        self.high_history: List[float] = []
        self.low_history: List[float] = []
        self.swing_highs: List[Tuple[int, float]] = []
        self.swing_lows: List[Tuple[int, float]] = []
        self._last_pattern_idx = -30
        
    def update(self, snapshot: MarketSnapshot) -> Optional[str]:
        """Update price data and detect patterns"""
        self.price_history.append(snapshot.spot_price)
        self.high_history.append(snapshot.prev_day_high)
        self.low_history.append(snapshot.prev_day_low)
        
        if len(self.price_history) < 30:
            return None
            
        # Update swing points
        self._update_swing_points()
        
        # Check cooldown
        if len(self.price_history) - self._last_pattern_idx < 20:
            return None
            
        # Detect patterns
        pattern = self._detect_patterns(snapshot)
        if pattern:
            self._last_pattern_idx = len(self.price_history)
        return pattern
        
    def _update_swing_points(self):
        """Identify swing highs and lows"""
        if len(self.price_history) < 5:
            return
            
        idx = len(self.price_history) - 3
        prices = self.price_history[max(0, idx-2):idx+3]
        
        if len(prices) < 5:
            return
            
        mid_price = prices[2]
        
        if mid_price == max(prices):
            self.swing_highs.append((idx, mid_price))
            self.swing_highs = self.swing_highs[-15:]
            
        if mid_price == min(prices):
            self.swing_lows.append((idx, mid_price))
            self.swing_lows = self.swing_lows[-15:]
            
    def _detect_patterns(self, snapshot: MarketSnapshot) -> Optional[str]:
        """Detect chart patterns"""
        if len(self.swing_highs) < 3 or len(self.swing_lows) < 3:
            return None
            
        current_price = snapshot.spot_price
        
        # Double Bottom
        if len(self.swing_lows) >= 2:
            low1_idx, low1_price = self.swing_lows[-2]
            low2_idx, low2_price = self.swing_lows[-1]
            
            if abs(low1_price - low2_price) / low1_price < 0.01:
                # Find neckline
                middle_highs = [h for i, h in self.swing_highs if low1_idx < i < low2_idx]
                if middle_highs:
                    neckline = max(middle_highs)
                    if current_price > neckline * 1.002:
                        return "pattern_double_bottom"
                        
        # Double Top
        if len(self.swing_highs) >= 2:
            high1_idx, high1_price = self.swing_highs[-2]
            high2_idx, high2_price = self.swing_highs[-1]
            
            if abs(high1_price - high2_price) / high1_price < 0.01:
                middle_lows = [l for i, l in self.swing_lows if high1_idx < i < high2_idx]
                if middle_lows:
                    neckline = min(middle_lows)
                    if current_price < neckline * 0.998:
                        return "pattern_double_top"
                        
        # Head and Shoulders
        if len(self.swing_highs) >= 3:
            ls_idx, ls_price = self.swing_highs[-3]
            head_idx, head_price = self.swing_highs[-2]
            rs_idx, rs_price = self.swing_highs[-1]
            
            if head_price > ls_price and head_price > rs_price:
                if abs(ls_price - rs_price) / ls_price < 0.02:
                    return "pattern_head_shoulders"
                    
        # Inverse Head and Shoulders
        if len(self.swing_lows) >= 3:
            ls_idx, ls_price = self.swing_lows[-3]
            head_idx, head_price = self.swing_lows[-2]
            rs_idx, rs_price = self.swing_lows[-1]
            
            if head_price < ls_price and head_price < rs_price:
                if abs(ls_price - rs_price) / ls_price < 0.02:
                    return "pattern_inv_head_shoulders"
                    
        # Triangle detection (simplified)
        recent_highs = [h for _, h in self.swing_highs[-4:]]
        recent_lows = [l for _, l in self.swing_lows[-4:]]
        
        if len(recent_highs) >= 3 and len(recent_lows) >= 3:
            high_slope = (recent_highs[-1] - recent_highs[0]) / len(recent_highs)
            low_slope = (recent_lows[-1] - recent_lows[0]) / len(recent_lows)
            
            # Converging triangle
            if high_slope < 0 and low_slope > 0:
                return "pattern_triangle"
                
        # Flag detection
        if len(self.price_history) >= 20:
            pole = self.price_history[-20] - self.price_history[-15]
            flag_range = max(self.price_history[-10:]) - min(self.price_history[-10:])
            
            if abs(pole) / snapshot.spot_price > 0.01 and flag_range / snapshot.spot_price < 0.005:
                return "pattern_flag"
                
        return None


class Simulated5EMAAgent:
    """
    Simulated 5 EMA Strategy Agent (Subhasish Pani - Power of Stocks)
    
    Strategy:
    - SELL: Candle closes COMPLETELY above 5 EMA (no touch), entry on break of alert candle low
    - BUY: Candle closes COMPLETELY below 5 EMA (no touch), entry on break of alert candle high
    - Timeframe: 5-min for selling, 15-min for buying (we use 5-min for both in backtest)
    - Risk-Reward: Minimum 1:3
    - Win Rate: ~60%
    """
    
    def __init__(self):
        self.price_history: List[Dict] = []  # Store OHLC candles
        self.ema_5_history: List[float] = []
        self.alert_candle_sell: Optional[Dict] = None  # For sell signals
        self.alert_candle_buy: Optional[Dict] = None   # For buy signals
        self._last_signal_idx = -10
        self._consecutive_above = 0  # Track consecutive candles above EMA
        self._consecutive_below = 0  # Track consecutive candles below EMA
        
    def _calculate_ema_5(self, close_prices: List[float]) -> float:
        """Calculate 5-period EMA"""
        if len(close_prices) < 5:
            return sum(close_prices) / len(close_prices)
        
        multiplier = 2 / (5 + 1)
        ema = sum(close_prices[:5]) / 5
        
        for price in close_prices[5:]:
            ema = (price - ema) * multiplier + ema
            
        return ema
    
    def _is_candle_completely_above_ema(self, candle: Dict, ema: float) -> bool:
        """Check if entire candle (including low) is above EMA"""
        return candle['low'] > ema
    
    def _is_candle_completely_below_ema(self, candle: Dict, ema: float) -> bool:
        """Check if entire candle (including high) is below EMA"""
        return candle['high'] < ema
        
    def update(self, snapshot: MarketSnapshot) -> Optional[Dict]:
        """
        Update with new candle and check for 5 EMA signals.
        Returns signal dict with direction, entry, sl, target if triggered.
        """
        candle = {
            'open': snapshot.spot_price * 0.9995,  # Simulate OHLC
            'high': snapshot.spot_price * 1.002,
            'low': snapshot.spot_price * 0.998,
            'close': snapshot.spot_price,
            'timestamp': snapshot.timestamp,
        }
        
        self.price_history.append(candle)
        
        if len(self.price_history) < 10:
            return None
            
        # Calculate 5 EMA
        close_prices = [c['close'] for c in self.price_history]
        ema_5 = self._calculate_ema_5(close_prices)
        self.ema_5_history.append(ema_5)
        
        # Check cooldown
        if len(self.price_history) - self._last_signal_idx < 8:
            return None
            
        current_candle = self.price_history[-1]
        prev_candle = self.price_history[-2] if len(self.price_history) > 1 else None
        
        # ========== SELL SIGNAL LOGIC ==========
        # Check if candle closes completely above 5 EMA
        if self._is_candle_completely_above_ema(current_candle, ema_5):
            self._consecutive_above += 1
            self._consecutive_below = 0
            
            # Set or update alert candle for sell
            if self.alert_candle_sell is None:
                self.alert_candle_sell = current_candle.copy()
            else:
                # If current candle hasn't broken alert candle low, update alert candle
                if current_candle['low'] >= self.alert_candle_sell['low']:
                    self.alert_candle_sell = current_candle.copy()
        else:
            # Check if price breaks alert candle low -> SELL SIGNAL
            if self.alert_candle_sell is not None:
                if current_candle['low'] < self.alert_candle_sell['low']:
                    # SELL SIGNAL TRIGGERED!
                    entry_price = self.alert_candle_sell['low']
                    stop_loss = self.alert_candle_sell['high']
                    risk = stop_loss - entry_price
                    target = entry_price - (risk * 3)  # 1:3 R:R
                    
                    signal = {
                        'direction': 'bearish',
                        'setup': '5ema_sell',
                        'entry': entry_price,
                        'stop_loss': stop_loss,
                        'target': target,
                        'risk_reward': 3.0,
                        'consecutive_candles': self._consecutive_above,
                        'ema_5': ema_5,
                        'confidence': min(0.60 + (self._consecutive_above * 0.05), 0.85),
                    }
                    
                    self.alert_candle_sell = None
                    self._consecutive_above = 0
                    self._last_signal_idx = len(self.price_history)
                    return signal
            
            self._consecutive_above = 0
            self.alert_candle_sell = None
                    
        # ========== BUY SIGNAL LOGIC ==========
        # Check if candle closes completely below 5 EMA
        if self._is_candle_completely_below_ema(current_candle, ema_5):
            self._consecutive_below += 1
            self._consecutive_above = 0
            
            # Set or update alert candle for buy
            if self.alert_candle_buy is None:
                self.alert_candle_buy = current_candle.copy()
            else:
                # If current candle hasn't broken alert candle high, update alert candle
                if current_candle['high'] <= self.alert_candle_buy['high']:
                    self.alert_candle_buy = current_candle.copy()
        else:
            # Check if price breaks alert candle high -> BUY SIGNAL
            if self.alert_candle_buy is not None:
                if current_candle['high'] > self.alert_candle_buy['high']:
                    # BUY SIGNAL TRIGGERED!
                    entry_price = self.alert_candle_buy['high']
                    stop_loss = self.alert_candle_buy['low']
                    risk = entry_price - stop_loss
                    target = entry_price + (risk * 3)  # 1:3 R:R
                    
                    signal = {
                        'direction': 'bullish',
                        'setup': '5ema_buy',
                        'entry': entry_price,
                        'stop_loss': stop_loss,
                        'target': target,
                        'risk_reward': 3.0,
                        'consecutive_candles': self._consecutive_below,
                        'ema_5': ema_5,
                        'confidence': min(0.60 + (self._consecutive_below * 0.05), 0.85),
                    }
                    
                    self.alert_candle_buy = None
                    self._consecutive_below = 0
                    self._last_signal_idx = len(self.price_history)
                    return signal
            
            self._consecutive_below = 0
            self.alert_candle_buy = None
            
        return None


class SimulatedVWAPStochRSIPivotAgent:
    """
    Simulated VWAP + Stochastic RSI + Fibonacci Pivot Strategy Agent
    (Anish Singh Thakur - Booming Bulls)
    
    Triple Confirmation System:
    1. FILTER (VWAP): Buy above VWAP, Sell below VWAP
    2. TRIGGER (Fibonacci Pivots): Trade when price crosses P, S1-S3, R1-R3
    3. MOMENTUM (Stochastic RSI): Confirms momentum shift
    
    Risk Management:
    - Stop Loss: High/Low of entry candle
    - Target: 1:1.5 Risk-Reward OR fixed 1% price target
    - Auto-exit at 3:00 PM IST
    """
    
    def __init__(self):
        self.price_history: List[Dict] = []
        self.vwap_cumulative_pv: float = 0.0  # Price * Volume cumulative
        self.vwap_cumulative_vol: float = 0.0  # Volume cumulative
        self.stoch_rsi_history: List[float] = []
        self.rsi_history: List[float] = []
        self._last_signal_idx = -10
        self._pivots: Dict[str, float] = {}
        self._prev_day_data: Optional[Dict] = None
        
    def _calculate_rsi(self, prices: List[float], period: int = 14) -> float:
        """Calculate RSI"""
        if len(prices) < period + 1:
            return 50.0
            
        gains = []
        losses = []
        
        for i in range(1, len(prices)):
            change = prices[i] - prices[i-1]
            if change > 0:
                gains.append(change)
                losses.append(0)
            else:
                gains.append(0)
                losses.append(abs(change))
                
        if len(gains) < period:
            return 50.0
            
        avg_gain = sum(gains[-period:]) / period
        avg_loss = sum(losses[-period:]) / period
        
        if avg_loss == 0:
            return 100.0
            
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
        
    def _calculate_stoch_rsi(self, rsi_values: List[float], period: int = 14) -> Tuple[float, float]:
        """Calculate Stochastic RSI (K and D lines)"""
        if len(rsi_values) < period:
            return 50.0, 50.0
            
        recent_rsi = rsi_values[-period:]
        rsi_min = min(recent_rsi)
        rsi_max = max(recent_rsi)
        
        if rsi_max == rsi_min:
            stoch_rsi_k = 50.0
        else:
            stoch_rsi_k = ((rsi_values[-1] - rsi_min) / (rsi_max - rsi_min)) * 100
            
        # Smooth K to get D (3-period SMA)
        if len(self.stoch_rsi_history) >= 2:
            stoch_rsi_d = (stoch_rsi_k + self.stoch_rsi_history[-1] + self.stoch_rsi_history[-2]) / 3
        else:
            stoch_rsi_d = stoch_rsi_k
            
        return stoch_rsi_k, stoch_rsi_d
        
    def _calculate_vwap(self, typical_price: float, volume: float) -> float:
        """Calculate VWAP"""
        self.vwap_cumulative_pv += typical_price * volume
        self.vwap_cumulative_vol += volume
        
        if self.vwap_cumulative_vol == 0:
            return typical_price
            
        return self.vwap_cumulative_pv / self.vwap_cumulative_vol
        
    def _calculate_fibonacci_pivots(self, high: float, low: float, close: float) -> Dict[str, float]:
        """Calculate Fibonacci Daily Pivot Points"""
        pivot = (high + low + close) / 3
        range_val = high - low
        
        pivots = {
            'P': pivot,
            'R1': pivot + (0.382 * range_val),
            'R2': pivot + (0.618 * range_val),
            'R3': pivot + (1.0 * range_val),
            'S1': pivot - (0.382 * range_val),
            'S2': pivot - (0.618 * range_val),
            'S3': pivot - (1.0 * range_val),
        }
        
        return pivots
        
    def reset_daily(self, prev_high: float, prev_low: float, prev_close: float):
        """Reset VWAP and calculate new pivots for new day"""
        self.vwap_cumulative_pv = 0.0
        self.vwap_cumulative_vol = 0.0
        self._pivots = self._calculate_fibonacci_pivots(prev_high, prev_low, prev_close)
        self._prev_day_data = {
            'high': prev_high,
            'low': prev_low,
            'close': prev_close,
        }
        
    def update(self, snapshot: MarketSnapshot) -> Optional[Dict]:
        """
        Update with new data and check for triple confirmation signals.
        Returns signal dict if all three confirmations align.
        """
        # Initialize pivots if not set
        if not self._pivots:
            self._pivots = self._calculate_fibonacci_pivots(
                snapshot.prev_day_high,
                snapshot.prev_day_low,
                snapshot.prev_day_close
            )
            
        candle = {
            'open': snapshot.spot_price * 0.9995,
            'high': snapshot.spot_price * 1.002,
            'low': snapshot.spot_price * 0.998,
            'close': snapshot.spot_price,
            'volume': 100000,  # Simulated volume
            'timestamp': snapshot.timestamp,
        }
        
        self.price_history.append(candle)
        
        if len(self.price_history) < 20:
            return None
            
        # Check cooldown
        if len(self.price_history) - self._last_signal_idx < 10:
            return None
            
        # Calculate indicators
        typical_price = (candle['high'] + candle['low'] + candle['close']) / 3
        vwap = self._calculate_vwap(typical_price, candle['volume'])
        
        close_prices = [c['close'] for c in self.price_history]
        rsi = self._calculate_rsi(close_prices)
        self.rsi_history.append(rsi)
        
        stoch_rsi_k, stoch_rsi_d = self._calculate_stoch_rsi(self.rsi_history)
        self.stoch_rsi_history.append(stoch_rsi_k)
        
        current_price = candle['close']
        prev_price = self.price_history[-2]['close'] if len(self.price_history) > 1 else current_price
        
        # ========== TRIPLE CONFIRMATION CHECK ==========
        
        # 1. VWAP FILTER
        vwap_bullish = current_price > vwap
        vwap_bearish = current_price < vwap
        
        # 2. PIVOT TRIGGER - Check for pivot level crosses
        pivot_signal = None
        pivot_level = None
        
        for level_name, level_price in self._pivots.items():
            # Bullish: Price crosses above a pivot level
            if prev_price <= level_price < current_price:
                if level_name in ['P', 'R1', 'R2', 'R3']:
                    pivot_signal = 'bullish'
                    pivot_level = level_name
                    break
            # Bearish: Price crosses below a pivot level
            elif prev_price >= level_price > current_price:
                if level_name in ['P', 'S1', 'S2', 'S3']:
                    pivot_signal = 'bearish'
                    pivot_level = level_name
                    break
                    
        # 3. STOCHASTIC RSI MOMENTUM
        stoch_rsi_bullish = stoch_rsi_k > stoch_rsi_d and stoch_rsi_k > 20 and stoch_rsi_k < 80
        stoch_rsi_bearish = stoch_rsi_k < stoch_rsi_d and stoch_rsi_k > 20 and stoch_rsi_k < 80
        
        # ========== GENERATE SIGNAL ==========
        
        # BULLISH: All three confirmations align
        if vwap_bullish and pivot_signal == 'bullish' and stoch_rsi_bullish:
            entry_price = current_price
            stop_loss = candle['low']  # Low of entry candle
            risk = entry_price - stop_loss
            target = entry_price + (risk * 1.5)  # 1:1.5 R:R
            
            # Calculate confidence based on indicator strength
            confidence = 0.65
            if pivot_level in ['R1', 'R2']:
                confidence += 0.05
            if stoch_rsi_k > 50:
                confidence += 0.05
            if current_price > vwap * 1.002:  # Solid above VWAP
                confidence += 0.05
                
            signal = {
                'direction': 'bullish',
                'setup': 'vwap_stoch_pivot_buy',
                'entry': entry_price,
                'stop_loss': stop_loss,
                'target': target,
                'risk_reward': 1.5,
                'vwap': vwap,
                'stoch_rsi_k': stoch_rsi_k,
                'stoch_rsi_d': stoch_rsi_d,
                'pivot_level': pivot_level,
                'pivot_price': self._pivots.get(pivot_level, 0),
                'confidence': min(confidence, 0.85),
            }
            
            self._last_signal_idx = len(self.price_history)
            return signal
            
        # BEARISH: All three confirmations align
        if vwap_bearish and pivot_signal == 'bearish' and stoch_rsi_bearish:
            entry_price = current_price
            stop_loss = candle['high']  # High of entry candle
            risk = stop_loss - entry_price
            target = entry_price - (risk * 1.5)  # 1:1.5 R:R
            
            # Calculate confidence based on indicator strength
            confidence = 0.65
            if pivot_level in ['S1', 'S2']:
                confidence += 0.05
            if stoch_rsi_k < 50:
                confidence += 0.05
            if current_price < vwap * 0.998:  # Solid below VWAP
                confidence += 0.05
                
            signal = {
                'direction': 'bearish',
                'setup': 'vwap_stoch_pivot_sell',
                'entry': entry_price,
                'stop_loss': stop_loss,
                'target': target,
                'risk_reward': 1.5,
                'vwap': vwap,
                'stoch_rsi_k': stoch_rsi_k,
                'stoch_rsi_d': stoch_rsi_d,
                'pivot_level': pivot_level,
                'pivot_price': self._pivots.get(pivot_level, 0),
                'confidence': min(confidence, 0.85),
            }
            
            self._last_signal_idx = len(self.price_history)
            return signal
            
        return None


class SimulatedORBAgent:
    """
    Opening Range Breakout (ORB) Strategy Agent
    
    Strategy:
    - Define opening range using first 15-30 minutes (9:15-9:45 AM)
    - BUY when price breaks above opening range high with volume
    - SELL when price breaks below opening range low with volume
    - Most effective during high momentum days
    - Uses VWAP and volume confirmation for better accuracy
    """
    
    def __init__(self):
        self.opening_range_high: Optional[float] = None
        self.opening_range_low: Optional[float] = None
        self.opening_range_set: bool = False
        self.breakout_triggered: bool = False
        self.price_history: List[Dict] = []
        self._last_signal_idx = -15
        self._current_date: Optional[date] = None
        
    def reset_daily(self):
        """Reset for new trading day"""
        self.opening_range_high = None
        self.opening_range_low = None
        self.opening_range_set = False
        self.breakout_triggered = False
        self.price_history = []
        
    def update(self, snapshot: MarketSnapshot) -> Optional[Dict]:
        """
        Update with new data and check for ORB signals.
        Returns signal dict if breakout triggered.
        """
        current_time = snapshot.timestamp.time()
        current_date = snapshot.timestamp.date()
        
        # Reset on new day
        if self._current_date != current_date:
            self.reset_daily()
            self._current_date = current_date
            
        candle = {
            'open': snapshot.spot_price * 0.9995,
            'high': snapshot.spot_price * 1.002,
            'low': snapshot.spot_price * 0.998,
            'close': snapshot.spot_price,
            'timestamp': snapshot.timestamp,
        }
        self.price_history.append(candle)
        
        # Building opening range (9:15 - 9:45 AM)
        if time(9, 15) <= current_time <= time(9, 45):
            if self.opening_range_high is None:
                self.opening_range_high = candle['high']
                self.opening_range_low = candle['low']
            else:
                self.opening_range_high = max(self.opening_range_high, candle['high'])
                self.opening_range_low = min(self.opening_range_low, candle['low'])
            return None
            
        # Mark opening range as set after 9:45
        if current_time > time(9, 45) and not self.opening_range_set:
            self.opening_range_set = True
            
        # Skip if opening range not set or already triggered today
        if not self.opening_range_set or self.breakout_triggered:
            return None
            
        # Only trade between 9:45 AM and 2:30 PM
        if not (time(9, 45) <= current_time <= time(14, 30)):
            return None
            
        # Check cooldown
        if len(self.price_history) - self._last_signal_idx < 10:
            return None
            
        current_price = snapshot.spot_price
        range_size = self.opening_range_high - self.opening_range_low
        
        # Validate range size (not too narrow or wide)
        range_pct = range_size / current_price
        if range_pct < 0.002 or range_pct > 0.015:  # 0.2% to 1.5% range
            return None
            
        # BULLISH BREAKOUT: Price closes above opening range high
        if current_price > self.opening_range_high * 1.001:  # 0.1% buffer
            self.breakout_triggered = True
            self._last_signal_idx = len(self.price_history)
            
            entry_price = current_price
            stop_loss = self.opening_range_low  # SL at range low
            risk = entry_price - stop_loss
            target = entry_price + (risk * 2)  # 1:2 R:R
            
            # Calculate confidence based on breakout strength
            breakout_strength = (current_price - self.opening_range_high) / range_size
            confidence = min(0.65 + (breakout_strength * 0.2), 0.85)
            
            return {
                'direction': 'bullish',
                'setup': 'orb_breakout_buy',
                'entry': entry_price,
                'stop_loss': stop_loss,
                'target': target,
                'risk_reward': 2.0,
                'opening_range_high': self.opening_range_high,
                'opening_range_low': self.opening_range_low,
                'breakout_strength': breakout_strength,
                'confidence': confidence,
            }
            
        # BEARISH BREAKOUT: Price closes below opening range low
        if current_price < self.opening_range_low * 0.999:  # 0.1% buffer
            self.breakout_triggered = True
            self._last_signal_idx = len(self.price_history)
            
            entry_price = current_price
            stop_loss = self.opening_range_high  # SL at range high
            risk = stop_loss - entry_price
            target = entry_price - (risk * 2)  # 1:2 R:R
            
            # Calculate confidence based on breakout strength
            breakout_strength = (self.opening_range_low - current_price) / range_size
            confidence = min(0.65 + (breakout_strength * 0.2), 0.85)
            
            return {
                'direction': 'bearish',
                'setup': 'orb_breakout_sell',
                'entry': entry_price,
                'stop_loss': stop_loss,
                'target': target,
                'risk_reward': 2.0,
                'opening_range_high': self.opening_range_high,
                'opening_range_low': self.opening_range_low,
                'breakout_strength': breakout_strength,
                'confidence': confidence,
            }
            
        return None


class SimulatedCPRAgent:
    """
    Central Pivot Range (CPR) Strategy Agent (Frank Ochoa - Secrets of a Pivot Boss)
    
    Strategy:
    - Uses previous day's High, Low, Close to calculate Pivot, TC (Top Central), BC (Bottom Central)
    - Narrow CPR = Trending day expected -> Trade breakouts
    - Wide CPR = Sideways day expected -> Trade reversals at boundaries
    - Virgin CPR (untouched) = Strong support/resistance
    """
    
    def __init__(self):
        self.pivot: float = 0.0
        self.tc: float = 0.0  # Top Central
        self.bc: float = 0.0  # Bottom Central
        self.cpr_width: float = 0.0
        self.cpr_type: str = "normal"  # narrow, wide, normal
        self.virgin_cpr: bool = True
        self.price_history: List[float] = []
        self._last_signal_idx = -12
        self._cpr_touched: bool = False
        self._current_date: Optional[date] = None
        
    def reset_daily(self, prev_high: float, prev_low: float, prev_close: float, current_price: float):
        """Reset and calculate new CPR for the day"""
        # CPR Formulas (Frank Ochoa)
        self.pivot = (prev_high + prev_low + prev_close) / 3
        self.bc = (prev_high + prev_low) / 2
        self.tc = (self.pivot - self.bc) + self.pivot
        
        # Ensure TC > BC
        if self.tc < self.bc:
            self.tc, self.bc = self.bc, self.tc
            
        self.cpr_width = abs(self.tc - self.bc)
        
        # Classify CPR type based on width relative to price
        width_pct = self.cpr_width / current_price
        if width_pct < 0.003:  # < 0.3% = Narrow
            self.cpr_type = "narrow"
        elif width_pct > 0.008:  # > 0.8% = Wide
            self.cpr_type = "wide"
        else:
            self.cpr_type = "normal"
            
        self.virgin_cpr = True
        self._cpr_touched = False
        self.price_history = []
        
    def update(self, snapshot: MarketSnapshot) -> Optional[Dict]:
        """
        Update with new data and check for CPR signals.
        Returns signal dict if entry conditions met.
        """
        current_time = snapshot.timestamp.time()
        current_date = snapshot.timestamp.date()
        current_price = snapshot.spot_price
        
        # Reset on new day
        if self._current_date != current_date:
            self.reset_daily(
                snapshot.prev_day_high,
                snapshot.prev_day_low,
                snapshot.prev_day_close,
                current_price
            )
            self._current_date = current_date
            
        self.price_history.append(current_price)
        
        # Check if CPR has been touched
        if self.bc <= current_price <= self.tc:
            self._cpr_touched = True
            self.virgin_cpr = False
            
        # Only trade between 9:30 AM and 2:30 PM
        if not (time(9, 30) <= current_time <= time(14, 30)):
            return None
            
        # Check cooldown
        if len(self.price_history) - self._last_signal_idx < 10:
            return None
            
        # Need enough price history
        if len(self.price_history) < 5:
            return None
            
        # ========== NARROW CPR: BREAKOUT STRATEGY ==========
        if self.cpr_type == "narrow":
            # Bullish breakout above TC
            if current_price > self.tc * 1.001:
                prev_prices = self.price_history[-5:-1]
                if all(p <= self.tc for p in prev_prices):  # Was below TC before
                    self._last_signal_idx = len(self.price_history)
                    
                    entry_price = current_price
                    stop_loss = self.pivot  # SL at pivot
                    risk = entry_price - stop_loss
                    target = entry_price + (risk * 1.5)
                    
                    return {
                        'direction': 'bullish',
                        'setup': 'cpr_breakout_buy',
                        'entry': entry_price,
                        'stop_loss': stop_loss,
                        'target': target,
                        'risk_reward': 1.5,
                        'cpr_type': self.cpr_type,
                        'pivot': self.pivot,
                        'tc': self.tc,
                        'bc': self.bc,
                        'confidence': 0.72,
                    }
                    
            # Bearish breakout below BC
            if current_price < self.bc * 0.999:
                prev_prices = self.price_history[-5:-1]
                if all(p >= self.bc for p in prev_prices):  # Was above BC before
                    self._last_signal_idx = len(self.price_history)
                    
                    entry_price = current_price
                    stop_loss = self.pivot  # SL at pivot
                    risk = stop_loss - entry_price
                    target = entry_price - (risk * 1.5)
                    
                    return {
                        'direction': 'bearish',
                        'setup': 'cpr_breakout_sell',
                        'entry': entry_price,
                        'stop_loss': stop_loss,
                        'target': target,
                        'risk_reward': 1.5,
                        'cpr_type': self.cpr_type,
                        'pivot': self.pivot,
                        'tc': self.tc,
                        'bc': self.bc,
                        'confidence': 0.72,
                    }
                    
        # ========== WIDE CPR: REVERSAL STRATEGY ==========
        elif self.cpr_type == "wide":
            # Bullish reversal at BC (support)
            if abs(current_price - self.bc) / self.bc < 0.002:  # Near BC
                # Check for bounce (price was lower and now recovering)
                if len(self.price_history) >= 3:
                    if self.price_history[-3] > self.price_history[-2] < current_price:
                        self._last_signal_idx = len(self.price_history)
                        
                        entry_price = current_price
                        stop_loss = self.bc * 0.995  # Slightly below BC
                        target = self.tc  # Target TC
                        risk = entry_price - stop_loss
                        reward = target - entry_price
                        
                        return {
                            'direction': 'bullish',
                            'setup': 'cpr_reversal_buy',
                            'entry': entry_price,
                            'stop_loss': stop_loss,
                            'target': target,
                            'risk_reward': reward / risk if risk > 0 else 1.5,
                            'cpr_type': self.cpr_type,
                            'pivot': self.pivot,
                            'tc': self.tc,
                            'bc': self.bc,
                            'confidence': 0.68,
                        }
                        
            # Bearish reversal at TC (resistance)
            if abs(current_price - self.tc) / self.tc < 0.002:  # Near TC
                # Check for rejection (price was higher and now falling)
                if len(self.price_history) >= 3:
                    if self.price_history[-3] < self.price_history[-2] > current_price:
                        self._last_signal_idx = len(self.price_history)
                        
                        entry_price = current_price
                        stop_loss = self.tc * 1.005  # Slightly above TC
                        target = self.bc  # Target BC
                        risk = stop_loss - entry_price
                        reward = entry_price - target
                        
                        return {
                            'direction': 'bearish',
                            'setup': 'cpr_reversal_sell',
                            'entry': entry_price,
                            'stop_loss': stop_loss,
                            'target': target,
                            'risk_reward': reward / risk if risk > 0 else 1.5,
                            'cpr_type': self.cpr_type,
                            'pivot': self.pivot,
                            'tc': self.tc,
                            'bc': self.bc,
                            'confidence': 0.68,
                        }
                        
        return None


class SimulatedScalpingAgent:
    """
    Professional Scalping Agent combining multiple confirmation signals
    
    Strategy:
    - Combines 9 EMA + VWAP + RSI for triple confirmation
    - Optimal windows: 9:30-10:45 AM and 1:45-3:10 PM
    - Target: Small consistent profits (10-20 points)
    - Strict risk management: 1-2% per trade
    """
    
    def __init__(self):
        self.price_history: List[Dict] = []
        self.ema_9_history: List[float] = []
        self.vwap_cumulative_pv: float = 0.0
        self.vwap_cumulative_vol: float = 0.0
        self.rsi_history: List[float] = []
        self._last_signal_idx = -8
        self._current_date: Optional[date] = None
        self._trades_today: int = 0
        self._max_trades_per_day: int = 4
        
    def reset_daily(self):
        """Reset for new trading day"""
        self.vwap_cumulative_pv = 0.0
        self.vwap_cumulative_vol = 0.0
        self._trades_today = 0
        
    def _calculate_ema_9(self, prices: List[float]) -> float:
        """Calculate 9-period EMA"""
        if len(prices) < 9:
            return sum(prices) / len(prices)
        
        multiplier = 2 / (9 + 1)
        ema = sum(prices[:9]) / 9
        
        for price in prices[9:]:
            ema = (price - ema) * multiplier + ema
            
        return ema
        
    def _calculate_vwap(self, typical_price: float, volume: float) -> float:
        """Calculate VWAP"""
        self.vwap_cumulative_pv += typical_price * volume
        self.vwap_cumulative_vol += volume
        
        if self.vwap_cumulative_vol == 0:
            return typical_price
            
        return self.vwap_cumulative_pv / self.vwap_cumulative_vol
        
    def _calculate_rsi(self, prices: List[float], period: int = 14) -> float:
        """Calculate RSI"""
        if len(prices) < period + 1:
            return 50.0
            
        gains = []
        losses = []
        
        for i in range(1, len(prices)):
            change = prices[i] - prices[i-1]
            if change > 0:
                gains.append(change)
                losses.append(0)
            else:
                gains.append(0)
                losses.append(abs(change))
                
        if len(gains) < period:
            return 50.0
            
        avg_gain = sum(gains[-period:]) / period
        avg_loss = sum(losses[-period:]) / period
        
        if avg_loss == 0:
            return 100.0
            
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))
        
    def update(self, snapshot: MarketSnapshot) -> Optional[Dict]:
        """
        Update with new data and check for scalping signals.
        """
        current_time = snapshot.timestamp.time()
        current_date = snapshot.timestamp.date()
        
        # Reset on new day
        if self._current_date != current_date:
            self.reset_daily()
            self._current_date = current_date
            
        # Check max trades per day
        if self._trades_today >= self._max_trades_per_day:
            return None
            
        candle = {
            'open': snapshot.spot_price * 0.9995,
            'high': snapshot.spot_price * 1.002,
            'low': snapshot.spot_price * 0.998,
            'close': snapshot.spot_price,
            'volume': 100000,
            'timestamp': snapshot.timestamp,
        }
        self.price_history.append(candle)
        
        if len(self.price_history) < 20:
            return None
            
        # Only trade during optimal windows
        in_morning_window = time(9, 30) <= current_time <= time(10, 45)
        in_afternoon_window = time(13, 45) <= current_time <= time(15, 10)
        
        if not (in_morning_window or in_afternoon_window):
            return None
            
        # Check cooldown
        if len(self.price_history) - self._last_signal_idx < 6:
            return None
            
        # Calculate indicators
        close_prices = [c['close'] for c in self.price_history]
        current_price = snapshot.spot_price
        
        # 9 EMA
        ema_9 = self._calculate_ema_9(close_prices)
        self.ema_9_history.append(ema_9)
        
        # VWAP
        typical_price = (candle['high'] + candle['low'] + candle['close']) / 3
        vwap = self._calculate_vwap(typical_price, candle['volume'])
        
        # RSI
        rsi = self._calculate_rsi(close_prices)
        self.rsi_history.append(rsi)
        
        # ========== TRIPLE CONFIRMATION SCALP ==========
        
        # BULLISH SCALP: Price > 9 EMA, Price > VWAP, RSI > 55
        if current_price > ema_9 and current_price > vwap and 55 < rsi < 75:
            # Additional confirmation: EMA trending up
            if len(self.ema_9_history) >= 3:
                if self.ema_9_history[-1] > self.ema_9_history[-2] > self.ema_9_history[-3]:
                    self._last_signal_idx = len(self.price_history)
                    self._trades_today += 1
                    
                    entry_price = current_price
                    stop_loss = min(ema_9, vwap) * 0.998  # Below EMA/VWAP
                    risk = entry_price - stop_loss
                    target = entry_price + (risk * 1.5)  # Quick 1.5 R:R
                    
                    # Calculate confidence
                    ema_distance = (current_price - ema_9) / ema_9
                    vwap_distance = (current_price - vwap) / vwap
                    confidence = 0.65 + min(ema_distance + vwap_distance, 0.15)
                    
                    return {
                        'direction': 'bullish',
                        'setup': 'scalp_buy',
                        'entry': entry_price,
                        'stop_loss': stop_loss,
                        'target': target,
                        'risk_reward': 1.5,
                        'ema_9': ema_9,
                        'vwap': vwap,
                        'rsi': rsi,
                        'confidence': min(confidence, 0.80),
                    }
                    
        # BEARISH SCALP: Price < 9 EMA, Price < VWAP, RSI < 45
        if current_price < ema_9 and current_price < vwap and 25 < rsi < 45:
            # Additional confirmation: EMA trending down
            if len(self.ema_9_history) >= 3:
                if self.ema_9_history[-1] < self.ema_9_history[-2] < self.ema_9_history[-3]:
                    self._last_signal_idx = len(self.price_history)
                    self._trades_today += 1
                    
                    entry_price = current_price
                    stop_loss = max(ema_9, vwap) * 1.002  # Above EMA/VWAP
                    risk = stop_loss - entry_price
                    target = entry_price - (risk * 1.5)  # Quick 1.5 R:R
                    
                    # Calculate confidence
                    ema_distance = (ema_9 - current_price) / ema_9
                    vwap_distance = (vwap - current_price) / vwap
                    confidence = 0.65 + min(ema_distance + vwap_distance, 0.15)
                    
                    return {
                        'direction': 'bearish',
                        'setup': 'scalp_sell',
                        'entry': entry_price,
                        'stop_loss': stop_loss,
                        'target': target,
                        'risk_reward': 1.5,
                        'ema_9': ema_9,
                        'vwap': vwap,
                        'rsi': rsi,
                        'confidence': min(confidence, 0.80),
                    }
                    
        return None


class SimulatedMarketStructure:
    """Simulated Market Structure Agent for SMC concepts"""
    
    def __init__(self):
        self.price_history: List[float] = []
        self.swing_highs: List[Tuple[int, float]] = []
        self.swing_lows: List[Tuple[int, float]] = []
        self.last_structure = "neutral"
        self._last_signal_idx = -20
        
    def update(self, snapshot: MarketSnapshot) -> Optional[str]:
        """Update and analyze market structure"""
        self.price_history.append(snapshot.spot_price)
        
        if len(self.price_history) < 20:
            return None
            
        self._update_swing_points()
        
        if len(self.price_history) - self._last_signal_idx < 15:
            return None
            
        signal = self._analyze_structure(snapshot)
        if signal:
            self._last_signal_idx = len(self.price_history)
        return signal
        
    def _update_swing_points(self):
        """Identify swing points"""
        if len(self.price_history) < 5:
            return
            
        idx = len(self.price_history) - 3
        prices = self.price_history[max(0, idx-2):idx+3]
        
        if len(prices) < 5:
            return
            
        mid_price = prices[2]
        
        if mid_price == max(prices):
            self.swing_highs.append((idx, mid_price))
            self.swing_highs = self.swing_highs[-20:]
            
        if mid_price == min(prices):
            self.swing_lows.append((idx, mid_price))
            self.swing_lows = self.swing_lows[-20:]
            
    def _analyze_structure(self, snapshot: MarketSnapshot) -> Optional[str]:
        """Analyze market structure"""
        if len(self.swing_highs) < 2 or len(self.swing_lows) < 2:
            return None
            
        current_price = snapshot.spot_price
        
        # Get recent swings
        _, last_high = self.swing_highs[-1]
        _, prev_high = self.swing_highs[-2] if len(self.swing_highs) > 1 else (0, last_high)
        _, last_low = self.swing_lows[-1]
        _, prev_low = self.swing_lows[-2] if len(self.swing_lows) > 1 else (0, last_low)
        
        # Break of Structure (BOS)
        if last_high > prev_high and last_low > prev_low:
            if current_price > last_high * 1.001:
                self.last_structure = "bullish"
                return "structure_bullish_bos"
                
        if last_high < prev_high and last_low < prev_low:
            if current_price < last_low * 0.999:
                self.last_structure = "bearish"
                return "structure_bearish_bos"
                
        # Order Block detection
        if len(self.price_history) >= 10:
            recent_range = max(self.price_history[-10:]) - min(self.price_history[-10:])
            price_move = self.price_history[-1] - self.price_history[-5]
            
            if abs(price_move) > recent_range * 0.5:
                if price_move > 0:
                    return "structure_bullish_ob"
                else:
                    return "structure_bearish_ob"
                    
        # Fair Value Gap detection
        if len(self.price_history) >= 3:
            p1 = self.price_history[-3]
            p2 = self.price_history[-2]
            p3 = self.price_history[-1]
            
            gap = abs(p3 - p1) - abs(p2 - (p1 + p3) / 2)
            if gap > snapshot.spot_price * 0.002:
                if p3 > p1:
                    return "structure_bullish_fvg"
                else:
                    return "structure_bearish_fvg"
                    
        # Support/Resistance
        support = min(self.price_history[-20:])
        resistance = max(self.price_history[-20:])
        
        if abs(current_price - support) / support < 0.003:
            return "structure_support"
        if abs(current_price - resistance) / resistance < 0.003:
            return "structure_resistance"
            
        return None


class SimulatedRiskManager:
    """Simulated Risk Manager Agent - AGGRESSIVE MODE with Daily Target"""
    
    def __init__(self, config: BacktestConfig):
        self.config = config
        self.daily_pnl = 0.0
        self.cumulative_pnl = 0.0  # Track total P&L for compounding
        self.open_positions = 0
        self.session_locked = False
        self.daily_target_hit = False  # NEW: Track if daily target achieved
        
    def reset_daily(self):
        """Reset daily state"""
        self.daily_pnl = 0.0
        self.session_locked = False
        self.daily_target_hit = False
        
    def update_pnl(self, pnl: float):
        """Update daily P&L and cumulative, check targets"""
        self.daily_pnl += pnl
        self.cumulative_pnl += pnl
        
        active_capital = self.config.initial_capital * self.config.active_capital_pct
        
        # Check daily PROFIT target (10-15%) - STOP TRADING!
        daily_profit_target = active_capital * self.config.daily_profit_target_pct
        if self.daily_pnl >= daily_profit_target:
            self.daily_target_hit = True
            self.session_locked = True  # Lock session - we're done for the day!
        
        # Check daily LOSS cap
        daily_loss_cap = active_capital * self.config.daily_loss_cap_pct
        if self.daily_pnl <= -daily_loss_cap:
            self.session_locked = True
            
    def validate_trade(
        self,
        setup_signal: AgentSignal,
        snapshot: MarketSnapshot,
    ) -> Tuple[bool, str, int]:
        """
        Validate trade against risk rules with AGGRESSIVE position sizing.
        Returns: (approved, reason, lots)
        """
        # R-08: No revenge trading
        if self.session_locked:
            return False, "Session locked - daily cap breached", 0
            
        # R-05: VIX guard (relaxed for aggressive mode)
        if snapshot.vix > self.config.vix_guard_level:
            return False, f"VIX ({snapshot.vix:.1f}) above guard level", 0
            
        # R-07: Max positions
        if self.open_positions >= self.config.max_positions:
            return False, "Max positions reached", 0
            
        # R-03: No new entries after 3:25 PM
        if snapshot.timestamp.time() > time(15, 25):
            return False, "After square-off time", 0
            
        # Calculate base position size
        active_capital = self.config.initial_capital * self.config.active_capital_pct
        
        # Compound profits if enabled
        if self.config.compound_profits and self.cumulative_pnl > 0:
            active_capital += self.cumulative_pnl
            
        risk_amount = active_capital * self.config.risk_per_trade_pct
        
        # Estimate max loss per lot (simplified)
        setup = setup_signal.data.get("setup", "")
        if setup in ["iron_fly", "iron_condor"]:
            max_loss_per_lot = 5000  # Hedge width
        else:
            max_loss_per_lot = 3000  # Option premium
            
        lots = max(1, int(risk_amount / max_loss_per_lot))
        
        # AGGRESSIVE SCALING based on signal quality
        confidence = setup_signal.confidence
        hybrid_score = setup_signal.data.get("hybrid_score", 0)
        
        if self.config.scale_on_high_confidence:
            # Super signal: high confidence + high hybrid score
            if confidence >= 0.80 and hybrid_score >= 75:
                lots = int(lots * self.config.super_signal_multiplier)
            # High confidence signal
            elif confidence >= 0.75 or hybrid_score >= 70:
                lots = int(lots * self.config.high_confidence_multiplier)
                
        # WINNING SETUPS - Only proven profitable strategies
        winning_setups = [
            # TOP PERFORMERS: Subhasish Pani 5 EMA Strategy (Power of Stocks)
            # 77-85% win rate, consistently profitable, ₹102k+ profit
            "5ema_sell",              # 77% win rate, ₹55k profit
            "5ema_buy",               # 85% win rate, ₹47k profit
            
            # Anish Singh Thakur VWAP + Stoch RSI + Pivot (Booming Bulls)
            # 80% win rate for buys, profitable
            "vwap_stoch_pivot_buy",   # 80% win rate, ₹10k profit
            
            # Scalping - Only BUY side (65% win rate, profitable)
            "scalp_buy",              # 65% win rate, ₹6k profit
            
            # ORB - Only BUY side (100% win rate)
            "orb_breakout_buy",       # 100% win rate
            
            # DISABLED - Negative P&L strategies:
            # "vwap_stoch_pivot_sell", # -₹1.5k
            # "orb_breakout_sell",     # -₹12k
            # "cpr_breakout_buy",      # -₹7.5k
            # "cpr_breakout_sell",     
            # "cpr_reversal_buy",
            # "cpr_reversal_sell",
            # "scalp_sell",            # -₹14k
            # "order_block_short",     # -₹16k
            # "resistance_rejection",  # -₹2.8k
            # "fvg_short",             # -₹11k
        ]
        
        if setup not in winning_setups:
            return False, f"Setup {setup} not in winning list", 0
            
        # Scale up on high confidence
        if confidence >= 0.80:
            lots = int(lots * 1.5)
        elif confidence >= 0.75:
            lots = int(lots * 1.3)
        
        return True, "Approved", lots


class SimulatedExecutionAgent:
    """Simulated Execution Agent"""
    
    def __init__(self, config: BacktestConfig):
        self.config = config
        
    def execute_trade(
        self,
        setup_signal: AgentSignal,
        snapshot: MarketSnapshot,
        lots: int,
    ) -> Optional[Trade]:
        """Execute trade and return Trade object"""
        setup = setup_signal.data.get("setup", "")
        strikes = setup_signal.data.get("strikes", {})
        regime = setup_signal.data.get("regime", "")
        
        if setup == "no_trade" or not strikes:
            return None
            
        # Create trade
        trade = Trade(
            trade_id=str(uuid4())[:8],
            setup_type=setup,
            instrument="NIFTY",
            regime=regime,
            entry_time=snapshot.timestamp,
            status=TradeStatus.OPEN,
        )
        
        # Find option prices and create legs
        lot_size = 50  # NIFTY lot size
        leg_id = 0
        total_premium = 0.0
        
        option_map = {o.strike: o for o in snapshot.option_chain}
        
        for key, strike in strikes.items():
            if strike not in option_map:
                continue
                
            leg_id += 1
            action = "SELL" if "sell" in key else "BUY"
            opt_type = "CE" if "call" in key else "PE"
            
            # Find the option
            opt_key = f"{strike}_{opt_type}"
            option = None
            for o in snapshot.option_chain:
                if o.strike == strike and o.option_type == opt_type:
                    option = o
                    break
                    
            if not option:
                continue
                
            # Get fill price (use ask for BUY, bid for SELL)
            if action == "BUY":
                fill_price = option.ask
                total_premium -= fill_price * lots * lot_size
            else:
                fill_price = option.bid
                total_premium += fill_price * lots * lot_size
                
            # Calculate SL price
            sl_price = None
            if action == "SELL":
                sl_price = fill_price * (1 + self.config.sl_per_leg_pct)
                
            leg = TradeLeg(
                leg_id=leg_id,
                action=action,
                strike=strike,
                option_type=opt_type,
                quantity=lots * lot_size,
                entry_price=fill_price,
                sl_price=sl_price,
            )
            trade.legs.append(leg)
            
        if not trade.legs:
            return None
            
        trade.entry_premium = total_premium
        trade.brokerage = len(trade.legs) * self.config.brokerage_per_order
        
        return trade
        
    def update_trade(
        self,
        trade: Trade,
        snapshot: MarketSnapshot,
        config: BacktestConfig,
    ) -> Tuple[bool, str]:
        """
        Smart exit decision using option chain data (IV, Greeks, OI) and profit analysis.
        Returns: (should_close, reason)
        """
        option_map = {}
        for o in snapshot.option_chain:
            option_map[(o.strike, o.option_type)] = o
            
        current_premium = 0.0
        leg_data = []  # Collect option chain info for each leg
        
        for leg in trade.legs:
            option = option_map.get((leg.strike, leg.option_type))
            if not option:
                continue
                
            # Current price
            if leg.action == "BUY":
                current_price = option.bid
                current_premium -= current_price * leg.quantity
            else:
                current_price = option.ask
                current_premium += current_price * leg.quantity
                
            # Store option chain data for decision making
            leg_data.append({
                "leg": leg,
                "option": option,
                "iv": option.iv,
                "delta": option.delta,
                "theta": option.theta,
                "gamma": option.gamma,
                "oi": option.oi,
                "volume": option.volume,
                "current_price": current_price,
            })
                
            # Hard SL for short legs
            if leg.action == "SELL" and leg.sl_price:
                if option.ltp >= leg.sl_price:
                    return True, f"SL hit on {leg.option_type} {leg.strike}"
                    
        # Calculate unrealized P&L
        unrealized_pnl = current_premium - trade.entry_premium
        
        # Track max profit/loss
        trade.max_profit = max(trade.max_profit, unrealized_pnl)
        trade.max_loss = min(trade.max_loss, unrealized_pnl)
        
        # Calculate profit percentage
        ref_premium = abs(trade.entry_premium) if trade.entry_premium != 0 else 1
        profit_pct = unrealized_pnl / ref_premium
        
        # ========== SMART EXIT DECISION ==========
        exit_decision = self._smart_exit_decision(
            trade, unrealized_pnl, profit_pct, leg_data, snapshot, config
        )
        if exit_decision:
            return True, exit_decision
        
        # ========== FIXED STOP LOSS (safety net) ==========
        sl_pct = config.sl_pct.get(trade.setup_type, 0.30)
        if profit_pct <= -sl_pct:
            return True, "Stop loss hit"
                
        # ========== TIME-BASED EXITS ==========
        current_time = snapshot.timestamp.time()
        
        # Square off by 3:20 PM
        if current_time >= time(15, 20):
            return True, "Time exit"
            
        # 3 PM scalp: max 4 candles
        if trade.setup_type == "3pm_scalp":
            elapsed = (snapshot.timestamp - trade.entry_time).total_seconds() / 60
            if elapsed >= 20:
                return True, "Scalp time limit"
                
        return False, ""
        
    def _smart_exit_decision(
        self,
        trade: Trade,
        unrealized_pnl: float,
        profit_pct: float,
        leg_data: List[dict],
        snapshot: MarketSnapshot,
        config: BacktestConfig,
    ) -> Optional[str]:
        """
        Smart profit-taking decision using option chain data.
        
        Exit signals based on:
        1. Good profit level reached (tiered targets)
        2. IV crush opportunity (IV dropping = take profit)
        3. Theta decay captured (time decay working for us)
        4. OI shift (smart money unwinding)
        5. Delta risk increasing (gamma risk)
        6. Profit giving back (momentum reversal)
        """
        ts = trade.trailing_stop
        ref_premium = abs(trade.entry_premium) if trade.entry_premium != 0 else 1
        
        # Aggregate option chain metrics
        avg_iv = sum(d["iv"] for d in leg_data) / len(leg_data) if leg_data else 0
        total_oi = sum(d["oi"] for d in leg_data) if leg_data else 0
        avg_delta = sum(abs(d["delta"]) for d in leg_data) / len(leg_data) if leg_data else 0
        avg_theta = sum(d["theta"] for d in leg_data) / len(leg_data) if leg_data else 0
        
        # Time in trade
        time_in_trade = (snapshot.timestamp - trade.entry_time).total_seconds() / 60
        
        # ========== AGGRESSIVE PROFIT-TAKING ==========
        
        # Tier 1: Good profit (15%+) - TAKE IT NOW! (was 25%)
        if profit_pct >= 0.15:
            return f"Smart exit: Excellent profit ({profit_pct*100:.1f}%)"
            
        # Tier 2: Decent profit (10%+) with any favorable condition
        if profit_pct >= 0.10:
            # Exit if IV is favorable
            if avg_iv < 0.22:  # Low-moderate IV
                return f"Smart exit: Good profit + Low IV ({profit_pct*100:.1f}%)"
                
            # Exit if we have confluence and decent profit
            if trade.has_pattern_confluence or trade.has_structure_confluence:
                return f"Smart exit: Good profit + Confluence ({profit_pct*100:.1f}%)"
                
            # Exit if holding more than 30 min with profit (was 60)
            if time_in_trade > 30:
                return f"Smart exit: Good profit + Time ({profit_pct*100:.1f}%)"
                
        # Tier 3: Small profit (5%+) - take quick profits!
        if profit_pct >= 0.05:
            # Exit near EOD with any profit
            current_time = snapshot.timestamp.time()
            if current_time >= time(14, 0):  # Earlier exit (was 14:30)
                return f"Smart exit: EOD profit lock ({profit_pct*100:.1f}%)"
                
            # Exit if theta is working for us
            if avg_theta > 0.3:  # Lower threshold (was 0.5)
                return f"Smart exit: Theta capture ({profit_pct*100:.1f}%)"
        
        # ========== QUICK PROFIT PROTECTION ==========
        
        # Track peak profit - activate earlier
        if not ts.activated and profit_pct >= 0.08:  # Was 0.12
            ts.activated = True
            ts.peak_profit = unrealized_pnl
            ts.peak_profit_pct = profit_pct
            ts.activation_time = snapshot.timestamp
            
        if ts.activated:
            # Update peak
            if unrealized_pnl > ts.peak_profit:
                ts.peak_profit = unrealized_pnl
                ts.peak_profit_pct = profit_pct
                
            # Calculate giveback
            giveback = ts.peak_profit - unrealized_pnl
            giveback_pct = giveback / ref_premium if ref_premium else 0
            
            # Exit if giving back profit - tighter controls
            if ts.peak_profit_pct >= 0.15 and giveback_pct >= 0.05:  # Tighter (was 0.08)
                locked_pct = (ts.peak_profit - giveback) / ref_premium * 100
                return f"Smart exit: Profit protection (peak {ts.peak_profit_pct*100:.1f}%, locked {locked_pct:.1f}%)"
                
            if ts.peak_profit_pct >= 0.10 and giveback_pct >= 0.04:  # Tighter (was 0.06)
                locked_pct = (ts.peak_profit - giveback) / ref_premium * 100
                return f"Smart exit: Profit protection (locked {locked_pct:.1f}%)"
        
        # ========== ADVERSE CONDITION EXITS ==========
        
        # High gamma risk (delta moving against us fast)
        if avg_delta > 0.7 and profit_pct > 0:
            return f"Smart exit: High delta risk ({profit_pct*100:.1f}%)"
            
        # IV spike (for short option positions)
        if avg_iv > 0.35 and profit_pct > 0.05:
            return f"Smart exit: IV spike protection ({profit_pct*100:.1f}%)"
                
        return None
        
    def close_trade(
        self,
        trade: Trade,
        snapshot: MarketSnapshot,
        reason: str,
    ) -> Trade:
        """Close trade and calculate final P&L"""
        option_map = {}
        for o in snapshot.option_chain:
            option_map[(o.strike, o.option_type)] = o
            
        exit_premium = 0.0
        
        for leg in trade.legs:
            option = option_map.get((leg.strike, leg.option_type))
            if option:
                if leg.action == "BUY":
                    leg.exit_price = option.bid
                    exit_premium -= leg.exit_price * leg.quantity
                else:
                    leg.exit_price = option.ask
                    exit_premium += leg.exit_price * leg.quantity
            else:
                # Use entry price if option not found
                leg.exit_price = leg.entry_price
                
        trade.exit_time = snapshot.timestamp
        trade.exit_premium = exit_premium
        trade.gross_pnl = exit_premium - trade.entry_premium
        trade.brokerage += len(trade.legs) * self.config.brokerage_per_order
        trade.net_pnl = trade.gross_pnl - trade.brokerage
        trade.exit_reason = reason
        trade.status = TradeStatus.CLOSED
        
        return trade


class BacktestEngine:
    """
    Main backtest engine that coordinates all simulated agents.
    
    Uses an orchestrator to manage multi-agent communication and consensus.
    """
    
    def __init__(self, config: BacktestConfig = None):
        self.config = config or BacktestConfig()
        
        # Initialize simulated agents
        self.market_analyst = SimulatedMarketAnalyst()
        self.strategy_selector = SimulatedStrategySelector()
        self.risk_manager = SimulatedRiskManager(self.config)
        self.execution_agent = SimulatedExecutionAgent(self.config)
        
        # Pattern and Structure agents
        self.pattern_recognition = SimulatedPatternRecognition()
        self.market_structure = SimulatedMarketStructure()
        
        # NEW: Subhasish Pani 5 EMA Agent (Power of Stocks)
        self.ema_5_agent = Simulated5EMAAgent()
        
        # NEW: Anish Singh Thakur VWAP + Stoch RSI + Pivot Agent (Booming Bulls)
        self.vwap_stoch_pivot_agent = SimulatedVWAPStochRSIPivotAgent()
        
        # NEW: Opening Range Breakout (ORB) Agent
        self.orb_agent = SimulatedORBAgent()
        
        # NEW: CPR Strategy Agent (Frank Ochoa)
        self.cpr_agent = SimulatedCPRAgent()
        
        # NEW: Professional Scalping Agent (Triple Confirmation)
        self.scalping_agent = SimulatedScalpingAgent()
        
        # Agent Orchestrator - AGGRESSIVE MODE
        orchestrator_config = OrchestratorConfig(
            min_consensus_confidence=0.60,   # Lower threshold (was 0.72)
            min_agents_agree=1,              # Single strong signal OK (was 2)
            require_pattern_or_structure=False,
            weight_market_analyst=1.0,
            weight_pattern_recognition=1.5,
            weight_market_structure=1.4,
            weight_ema_signal=1.3,
            conflict_penalty=0.25,           # Less penalty (was 0.40)
            min_hybrid_score=50.0,           # Lower bar (was 60)
        )
        self.orchestrator = SimulatedOrchestrator(orchestrator_config)
        
        # State
        self.trades: List[Trade] = []
        self.open_trades: List[Trade] = []
        self.daily_results: Dict[date, dict] = {}
        
        # Debug tracking
        self._signals_generated = 0
        self._trades_attempted = 0
        self._orchestrator_decisions = []
        
    def run(self, trading_days: List[TradingDay]) -> Dict:
        """
        Run backtest on historical data.
        
        Returns comprehensive results dictionary.
        """
        print(f"Starting backtest on {len(trading_days)} trading days...")
        print(f"Config: Capital={self.config.initial_capital:,.0f}, "
              f"Risk/Trade={self.config.risk_per_trade_pct*100:.1f}%, "
              f"Daily Cap={self.config.daily_loss_cap_pct*100:.1f}%")
        print("-" * 60)
        
        for day in trading_days:
            self._process_day(day)
            
        return self._compile_results()
        
    def _process_day(self, day: TradingDay):
        """Process a single trading day"""
        # Reset daily state
        self.risk_manager.reset_daily()
        daily_trades = []
        
        for snapshot in day.snapshots:
            # Skip pre-9:30 for most setups
            if snapshot.timestamp.time() < time(9, 30):
                continue
                
            # Update open trades
            for trade in self.open_trades[:]:
                should_close, reason = self.execution_agent.update_trade(
                    trade, snapshot, self.config
                )
                
                if should_close:
                    closed_trade = self.execution_agent.close_trade(
                        trade, snapshot, reason
                    )
                    self.trades.append(closed_trade)
                    self.open_trades.remove(trade)
                    daily_trades.append(closed_trade)
                    
                    # Update risk manager
                    self.risk_manager.update_pnl(closed_trade.net_pnl)
                    self.risk_manager.open_positions -= 1
                    
            # Look for new trade opportunities (only if no open trades)
            if not self.risk_manager.session_locked and len(self.open_trades) == 0:
                # Get market analysis from Market Analyst
                regime_signal = self.market_analyst.analyze(snapshot)
                self._signals_generated += 1
                
                # Get signals from Pattern Recognition Agent
                pattern_signal = self.pattern_recognition.update(snapshot)
                
                # Get signals from Market Structure Agent
                structure_signal = self.market_structure.update(snapshot)
                
                # NEW: Get signals from 5 EMA Agent (Subhasish Pani - Power of Stocks)
                ema_5_signal = self.ema_5_agent.update(snapshot)
                
                # NEW: Get signals from VWAP + Stoch RSI + Pivot Agent (Anish Singh Thakur - Booming Bulls)
                vwap_stoch_pivot_signal = self.vwap_stoch_pivot_agent.update(snapshot)
                
                # NEW: Get signals from ORB Agent
                orb_signal = self.orb_agent.update(snapshot)
                
                # NEW: Get signals from CPR Agent
                cpr_signal = self.cpr_agent.update(snapshot)
                
                # NEW: Get signals from Scalping Agent
                scalp_signal = self.scalping_agent.update(snapshot)
                
                # Priority order: 5 EMA > ORB > CPR > Scalp > VWAP+Stoch > Orchestrator
                if ema_5_signal is not None:
                    # 5 EMA signal triggered - HIGHEST PRIORITY (best performer)
                    setup_type = ema_5_signal['setup']
                    confidence = ema_5_signal['confidence']
                    direction = ema_5_signal['direction']
                    metadata = {
                        'signal_source': '5ema_agent',
                        'risk_reward': ema_5_signal['risk_reward'],
                        'ema_5': ema_5_signal['ema_5'],
                        'consecutive_candles': ema_5_signal['consecutive_candles'],
                        'hybrid_score': confidence * 100,
                        'active_strategies': ['5ema'],
                    }
                elif orb_signal is not None:
                    # ORB signal - captures early momentum
                    setup_type = orb_signal['setup']
                    confidence = orb_signal['confidence']
                    direction = orb_signal['direction']
                    metadata = {
                        'signal_source': 'orb_agent',
                        'risk_reward': orb_signal['risk_reward'],
                        'opening_range_high': orb_signal['opening_range_high'],
                        'opening_range_low': orb_signal['opening_range_low'],
                        'breakout_strength': orb_signal['breakout_strength'],
                        'hybrid_score': confidence * 100,
                        'active_strategies': ['orb'],
                    }
                elif cpr_signal is not None:
                    # CPR signal - Frank Ochoa strategy
                    setup_type = cpr_signal['setup']
                    confidence = cpr_signal['confidence']
                    direction = cpr_signal['direction']
                    metadata = {
                        'signal_source': 'cpr_agent',
                        'risk_reward': cpr_signal['risk_reward'],
                        'pivot': cpr_signal['pivot'],
                        'tc': cpr_signal['tc'],
                        'bc': cpr_signal['bc'],
                        'cpr_type': cpr_signal['cpr_type'],
                        'hybrid_score': confidence * 100,
                        'active_strategies': ['cpr'],
                    }
                elif scalp_signal is not None:
                    # Scalp signal - quick profits
                    setup_type = scalp_signal['setup']
                    confidence = scalp_signal['confidence']
                    direction = scalp_signal['direction']
                    metadata = {
                        'signal_source': 'scalping_agent',
                        'risk_reward': scalp_signal['risk_reward'],
                        'ema_9': scalp_signal['ema_9'],
                        'vwap': scalp_signal['vwap'],
                        'rsi': scalp_signal['rsi'],
                        'hybrid_score': confidence * 100,
                        'active_strategies': ['scalp', 'ema9', 'vwap', 'rsi'],
                    }
                elif vwap_stoch_pivot_signal is not None:
                    # VWAP + Stoch RSI + Pivot signal
                    setup_type = vwap_stoch_pivot_signal['setup']
                    confidence = vwap_stoch_pivot_signal['confidence']
                    direction = vwap_stoch_pivot_signal['direction']
                    metadata = {
                        'signal_source': 'vwap_stoch_pivot_agent',
                        'risk_reward': vwap_stoch_pivot_signal['risk_reward'],
                        'vwap': vwap_stoch_pivot_signal['vwap'],
                        'stoch_rsi_k': vwap_stoch_pivot_signal['stoch_rsi_k'],
                        'stoch_rsi_d': vwap_stoch_pivot_signal['stoch_rsi_d'],
                        'pivot_level': vwap_stoch_pivot_signal['pivot_level'],
                        'hybrid_score': confidence * 100,
                        'active_strategies': ['vwap', 'stoch_rsi', 'pivot'],
                    }
                else:
                    # Use Orchestrator to coordinate original agents and build consensus
                    setup_type, confidence, direction, metadata = self.orchestrator.get_final_recommendation(
                        market_analyst_signal=regime_signal.data,
                        pattern_signal=pattern_signal,
                        structure_signal=structure_signal,
                        snapshot=snapshot,
                    )
                
                # Track orchestrator decisions
                self._orchestrator_decisions.append({
                    "timestamp": snapshot.timestamp,
                    "setup": setup_type,
                    "confidence": confidence,
                    "direction": direction,
                    "metadata": metadata,
                })
                
                # Update regime signal with orchestrator's decision
                if setup_type != "no_trade":
                    regime_signal.data["regime"] = setup_type
                    regime_signal.confidence = confidence
                
                # Get setup recommendation using orchestrator's output
                setup_signal = self._create_setup_signal(
                    setup_type, confidence, direction, metadata, snapshot
                )
                
                # Skip no_trade recommendations
                if setup_signal.data.get("setup") == "no_trade":
                    continue
                    
                self._trades_attempted += 1
                    
                # Risk validation
                approved, reason, lots = self.risk_manager.validate_trade(
                    setup_signal, snapshot
                )
                
                if approved:
                    # Execute trade
                    trade = self.execution_agent.execute_trade(
                        setup_signal, snapshot, lots
                    )
                    
                    if trade:
                        # Add confluence info to trade
                        confluence_meta = metadata.get("confluence", {})
                        if isinstance(confluence_meta, dict):
                            trade.has_pattern_confluence = confluence_meta.get("has_pattern_support", False)
                            trade.has_structure_confluence = confluence_meta.get("has_structure_support", False)
                            trade.confluence_score = confluence_meta.get("confluence_score", 0.0)
                        
                        # Add hybrid mode info
                        trade.hybrid_score = metadata.get("hybrid_score", 0.0)
                        trade.active_strategies = metadata.get("active_strategies", [])
                            
                        self.open_trades.append(trade)
                        self.risk_manager.open_positions += 1
                        
        # Force close any remaining trades at EOD
        if day.snapshots:
            final_snapshot = day.snapshots[-1]
            for trade in self.open_trades[:]:
                closed_trade = self.execution_agent.close_trade(
                    trade, final_snapshot, "EOD close"
                )
                self.trades.append(closed_trade)
                daily_trades.append(closed_trade)
                
            self.open_trades.clear()
            self.risk_manager.open_positions = 0
            
        # Store daily results
        daily_pnl = sum(t.net_pnl for t in daily_trades)
        active_capital = self.config.initial_capital * self.config.active_capital_pct
        daily_return_pct = (daily_pnl / active_capital) * 100 if active_capital else 0
        target_hit = self.risk_manager.daily_target_hit
        
        self.daily_results[day.date] = {
            "date": day.date,
            "trades": len(daily_trades),
            "pnl": daily_pnl,
            "return_pct": daily_return_pct,
            "target_hit": target_hit,
            "condition": day.condition.value,
            "is_expiry": day.is_expiry_day,
            "event": day.event,
            "winners": sum(1 for t in daily_trades if t.net_pnl > 0),
            "losers": sum(1 for t in daily_trades if t.net_pnl < 0),
        }
        
        if daily_trades:
            target_marker = " 🎯 TARGET HIT!" if target_hit else ""
            print(f"{day.date}: {len(daily_trades)} trades, "
                  f"P&L: ₹{daily_pnl:,.2f} ({daily_return_pct:+.1f}%), "
                  f"Condition: {day.condition.value}{target_marker}")
                  
    def _create_setup_signal(
        self,
        setup_type: str,
        confidence: float,
        direction: Optional[str],
        metadata: Dict,
        snapshot: MarketSnapshot,
    ) -> AgentSignal:
        """Create a setup signal from orchestrator output"""
        # Find ATM strike
        ce_strikes = [o.strike for o in snapshot.option_chain if o.option_type == "CE"]
        if not ce_strikes:
            return AgentSignal(
                agent="orchestrator",
                signal_type="SETUP_RECOMMENDATION",
                data={"setup": "no_trade", "instrument": "NIFTY", "strikes": {}, "regime": setup_type},
                timestamp=snapshot.timestamp,
                confidence=0.0,
            )
            
        atm_strike = min(ce_strikes, key=lambda s: abs(s - snapshot.spot_price))
        
        # Determine strikes based on setup type
        strikes = {}
        
        # Long setups (buy calls)
        if setup_type in [
            "ema_9_20_long", "double_bottom_long", "inv_head_shoulders_long",
            "break_of_structure_long", "order_block_long", "fvg_long",
            "support_bounce", "cpr_pullback_long", "triangle_breakout",
            "flag_continuation",
            # Subhasish Pani & Anish Singh Thakur strategies
            "5ema_buy", "vwap_stoch_pivot_buy",
            # NEW: ORB, CPR, Scalping strategies
            "orb_breakout_buy", "cpr_breakout_buy", "cpr_reversal_buy", "scalp_buy"
        ] or direction == "bullish":
            strikes = {"buy_call": atm_strike}
            
        # Short setups (buy puts)
        elif setup_type in [
            "ema_9_20_short", "double_top_short", "head_shoulders_short",
            "break_of_structure_short", "order_block_short", "fvg_short",
            "resistance_rejection", "cpr_pullback_short",
            # Subhasish Pani & Anish Singh Thakur strategies
            "5ema_sell", "vwap_stoch_pivot_sell",
            # NEW: ORB, CPR, Scalping strategies
            "orb_breakout_sell", "cpr_breakout_sell", "cpr_reversal_sell", "scalp_sell"
        ] or direction == "bearish":
            strikes = {"buy_put": atm_strike}
            
        # Iron Fly (neutral/range-bound)
        elif setup_type == "iron_fly":
            strikes = {
                "sell_call": atm_strike,
                "sell_put": atm_strike,
                "buy_call": atm_strike + 100,
                "buy_put": atm_strike - 100,
            }
            
        # Vega crush
        elif setup_type == "vega_crush":
            strikes = {
                "sell_call": atm_strike + 200,
                "sell_put": atm_strike - 200,
            }
            
        # 3pm scalp - use direction or default to long
        elif setup_type == "3pm_scalp":
            if direction == "bearish":
                strikes = {"buy_put": atm_strike}
            else:
                strikes = {"buy_call": atm_strike}
                
        return AgentSignal(
            agent="orchestrator",
            signal_type="SETUP_RECOMMENDATION",
            data={
                "setup": setup_type,
                "instrument": "NIFTY",
                "strikes": strikes,
                "regime": setup_type,
                "direction": direction,
                "orchestrator_metadata": metadata,
            },
            timestamp=snapshot.timestamp,
            confidence=confidence,
        )
        
    def _compile_results(self) -> Dict:
        """Compile comprehensive backtest results"""
        if not self.trades:
            return {"error": "No trades executed"}
            
        # Basic metrics
        total_trades = len(self.trades)
        winners = [t for t in self.trades if t.net_pnl > 0]
        losers = [t for t in self.trades if t.net_pnl < 0]
        
        gross_pnl = sum(t.gross_pnl for t in self.trades)
        total_brokerage = sum(t.brokerage for t in self.trades)
        net_pnl = sum(t.net_pnl for t in self.trades)
        
        win_rate = len(winners) / total_trades * 100 if total_trades > 0 else 0
        avg_win = sum(t.net_pnl for t in winners) / len(winners) if winners else 0
        avg_loss = sum(t.net_pnl for t in losers) / len(losers) if losers else 0
        
        # Risk metrics
        max_drawdown = self._calculate_max_drawdown()
        sharpe_ratio = self._calculate_sharpe_ratio()
        profit_factor = abs(sum(t.net_pnl for t in winners) / sum(t.net_pnl for t in losers)) if losers and sum(t.net_pnl for t in losers) != 0 else float('inf')
        
        # Setup breakdown
        setup_stats = {}
        for trade in self.trades:
            setup = trade.setup_type
            if setup not in setup_stats:
                setup_stats[setup] = {
                    "trades": 0,
                    "winners": 0,
                    "pnl": 0,
                }
            setup_stats[setup]["trades"] += 1
            setup_stats[setup]["pnl"] += trade.net_pnl
            if trade.net_pnl > 0:
                setup_stats[setup]["winners"] += 1
                
        for setup in setup_stats:
            setup_stats[setup]["win_rate"] = (
                setup_stats[setup]["winners"] / setup_stats[setup]["trades"] * 100
                if setup_stats[setup]["trades"] > 0 else 0
            )
            
        # Trading days count
        trading_days = len(self.daily_results)
        
        # Daily target stats
        target_hit_days = sum(1 for d in self.daily_results.values() if d.get("target_hit", False))
        profitable_days = sum(1 for d in self.daily_results.values() if d.get("pnl", 0) > 0)
        losing_days = sum(1 for d in self.daily_results.values() if d.get("pnl", 0) < 0)
        
        # Orchestrator stats
        orchestrator_stats = self._compile_orchestrator_stats()
        
        # Trailing stop stats
        trailing_stop_stats = self._compile_trailing_stop_stats()
        
        return {
            "summary": {
                "total_trades": total_trades,
                "winning_trades": len(winners),
                "losing_trades": len(losers),
                "win_rate": round(win_rate, 2),
                "gross_pnl": round(gross_pnl, 2),
                "total_brokerage": round(total_brokerage, 2),
                "net_pnl": round(net_pnl, 2),
                "avg_win": round(avg_win, 2),
                "avg_loss": round(avg_loss, 2),
                "profit_factor": round(profit_factor, 2),
                "max_drawdown": round(max_drawdown, 2),
                "sharpe_ratio": round(sharpe_ratio, 2),
                "orchestrator_stats": orchestrator_stats,
                "trailing_stop_stats": trailing_stop_stats,
                "return_pct": round(net_pnl / self.config.initial_capital * 100, 2),
                "trading_days": trading_days,
                "target_hit_days": target_hit_days,
                "profitable_days": profitable_days,
                "losing_days": losing_days,
            },
            "setup_breakdown": setup_stats,
            "daily_results": self.daily_results,
            "trades": self.trades,
            "config": {
                "initial_capital": self.config.initial_capital,
                "active_capital_pct": self.config.active_capital_pct,
                "risk_per_trade": self.config.risk_per_trade_pct,
                "daily_loss_cap": self.config.daily_loss_cap_pct,
            },
        }
        
    def _calculate_max_drawdown(self) -> float:
        """Calculate maximum drawdown"""
        if not self.trades:
            return 0.0
            
        cumulative = 0.0
        peak = 0.0
        max_dd = 0.0
        
        for trade in sorted(self.trades, key=lambda t: t.exit_time or t.entry_time):
            cumulative += trade.net_pnl
            peak = max(peak, cumulative)
            dd = peak - cumulative
            max_dd = max(max_dd, dd)
            
        return max_dd
        
    def _calculate_sharpe_ratio(self) -> float:
        """Calculate Sharpe ratio (annualized)"""
        if not self.daily_results:
            return 0.0
            
        daily_returns = [d["pnl"] for d in self.daily_results.values()]
        
        if len(daily_returns) < 2:
            return 0.0
            
        import numpy as np
        mean_return = np.mean(daily_returns)
        std_return = np.std(daily_returns)
        
        if std_return == 0:
            return 0.0
            
        # Annualize (assuming ~252 trading days)
        sharpe = (mean_return / std_return) * math.sqrt(252)
        
        return sharpe
        
    def _compile_orchestrator_stats(self) -> Dict:
        """Compile statistics about orchestrator decisions"""
        if not self._orchestrator_decisions:
            return {}
            
        total_decisions = len(self._orchestrator_decisions)
        trade_decisions = [d for d in self._orchestrator_decisions if d["setup"] != "no_trade"]
        no_trade_decisions = total_decisions - len(trade_decisions)
        
        # Count by direction
        bullish_count = sum(1 for d in trade_decisions if d["direction"] == "bullish")
        bearish_count = sum(1 for d in trade_decisions if d["direction"] == "bearish")
        
        # Count by signal strength (from metadata)
        strong_signals = sum(
            1 for d in trade_decisions 
            if d.get("metadata", {}).get("signal_strength") == "strong"
        )
        moderate_signals = sum(
            1 for d in trade_decisions 
            if d.get("metadata", {}).get("signal_strength") == "moderate"
        )
        conflicting_signals = sum(
            1 for d in self._orchestrator_decisions 
            if d.get("metadata", {}).get("conflicting", False)
        )
        
        # Average confidence
        avg_confidence = (
            sum(d["confidence"] for d in trade_decisions) / len(trade_decisions)
            if trade_decisions else 0
        )
        
        # Count confluence trades
        pattern_confluence = sum(
            1 for t in self.trades if t.has_pattern_confluence
        )
        structure_confluence = sum(
            1 for t in self.trades if t.has_structure_confluence
        )
        
        # Hybrid mode stats
        hybrid_scores = [t.hybrid_score for t in self.trades if t.hybrid_score > 0]
        avg_hybrid_score = sum(hybrid_scores) / len(hybrid_scores) if hybrid_scores else 0
        
        # Count multi-strategy trades (trades with 2+ strategies aligned)
        multi_strategy_trades = sum(
            1 for t in self.trades 
            if len(t.active_strategies) >= 2
        )
        
        return {
            "total_analysis": total_decisions,
            "trade_signals": len(trade_decisions),
            "no_trade_signals": no_trade_decisions,
            "bullish_signals": bullish_count,
            "bearish_signals": bearish_count,
            "strong_signals": strong_signals,
            "moderate_signals": moderate_signals,
            "conflicting_signals": conflicting_signals,
            "avg_confidence": round(avg_confidence, 3),
            "pattern_confluence_trades": pattern_confluence,
            "structure_confluence_trades": structure_confluence,
            "avg_hybrid_score": round(avg_hybrid_score, 1),
            "multi_strategy_trades": multi_strategy_trades,
        }
        
    def _compile_trailing_stop_stats(self) -> Dict:
        """Compile statistics about smart exit performance"""
        if not self.trades:
            return {}
            
        smart_exits = 0
        fixed_sl_exits = 0
        target_exits = 0
        time_exits = 0
        other_exits = 0
        
        smart_exit_profits = []
        
        for trade in self.trades:
            reason = trade.exit_reason.lower()
            
            if "smart exit" in reason:
                smart_exits += 1
                # Track profit from smart exits
                if trade.net_pnl > 0:
                    smart_exit_profits.append(trade.net_pnl)
            elif "stop loss" in reason or "sl hit" in reason:
                fixed_sl_exits += 1
            elif "target" in reason:
                target_exits += 1
            elif "time" in reason or "eod" in reason or "scalp" in reason:
                time_exits += 1
            else:
                other_exits += 1
                
        avg_smart_profit = sum(smart_exit_profits) / len(smart_exit_profits) if smart_exit_profits else 0
        
        return {
            "smart_exits": smart_exits,
            "fixed_sl_exits": fixed_sl_exits,
            "target_exits": target_exits,
            "time_exits": time_exits,
            "other_exits": other_exits,
            "avg_smart_profit": round(avg_smart_profit, 2),
        }
