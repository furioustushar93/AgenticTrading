"""
Market Analyst Agent

Purpose: Continuous market regime classification and technical indicator computation
Subscribes to: TICK_UPDATE, OI_SNAPSHOT, VIX_UPDATE
Publishes: REGIME_SIGNAL (every 5 min), INDICATOR_UPDATE (per tick)
"""
import asyncio
import json
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import structlog

from src.core.config import settings, INSTRUMENT_LOT_SIZES
from src.core.message_bus import MessageBus
from src.core.schemas import (
    AgentMessage,
    MessageType,
    MarketRegime,
    Instrument,
    RegimeSignal,
    IndicatorUpdate,
    CPRIndicator,
    TickUpdate,
    OISnapshot,
    VIXUpdate,
)
from .base_agent import BaseAgent

logger = structlog.get_logger()

MARKET_ANALYST_SYSTEM_PROMPT = """You are the Market Analyst Agent for an Indian FnO trading system. Your sole job is to classify the current market regime based on the indicator data provided to you.

Output ONLY a valid JSON object matching the schema below. Do not add commentary. Be conservative — if signals are mixed, output "choppy".

Required JSON schema:
{
    "regime": "range_bound_expiry|trending_up|trending_down|event_day|choppy",
    "confidence": 0.0-1.0,
    "reasoning": "One sentence max"
}

Regime Classification Rules:
- range_bound_expiry: CPR width >60 pts AND price inside prev H/L AND expiry day
- trending_up: Gap open above narrow CPR (<40 pts) AND VWAP slope positive
- trending_down: Gap open below narrow CPR AND VWAP slope negative
- event_day: Event flag active AND VIX >20 OR VIX rose >3 pts in 1 hr
- choppy: None of the above match (default to this if uncertain)"""


class MarketAnalystAgent(BaseAgent):
    """
    Market Analyst Agent for regime classification and indicator computation.
    
    Computes:
    - CPR (Central Pivot Range) from previous day H/L/C
    - VWAP (Volume Weighted Average Price)
    - 9 EMA and 20 EMA on 5-minute candles (Stockburner strategy)
    - OI Max Pain
    - Market Regime classification including EMA crossover signals
    """
    
    def __init__(self):
        super().__init__("market_analyst")
        
        # Tick data storage
        self.tick_data: Dict[str, List[TickUpdate]] = defaultdict(list)
        self.candle_data: Dict[str, pd.DataFrame] = {}
        
        # OI data
        self.oi_data: Dict[str, Dict[int, OISnapshot]] = defaultdict(dict)
        
        # Current VIX
        self.current_vix: float = 0.0
        self.vix_history: List[VIXUpdate] = []
        
        # Previous day data (loaded on startup)
        self.prev_day_data: Dict[str, dict] = {}
        
        # CPR values
        self.cpr_values: Dict[str, CPRIndicator] = {}
        
        # EMA values for Stockburner strategy
        self.ema_9: Dict[str, float] = {}
        self.ema_20: Dict[str, float] = {}
        self.ema_crossover_state: Dict[str, str] = {}  # "bullish", "bearish", or "neutral"
        self.ema_crossover_candles: Dict[str, int] = {}  # Candles since crossover
        
        # Last regime signal time
        self._last_regime_signal: Dict[str, datetime] = {}
        self._regime_signal_interval = timedelta(minutes=5)
        
        # Event flag (from News Agent)
        self._event_flag_active = False
        
    @property
    def subscribed_message_types(self) -> List[MessageType]:
        return [
            MessageType.TICK_UPDATE,
            MessageType.OI_SNAPSHOT,
            MessageType.VIX_UPDATE,
            MessageType.EVENT_FLAG,
        ]
        
    async def startup(self) -> None:
        """Load previous day data and compute pre-market CPR"""
        self.logger.info("market_analyst.startup", msg="Loading previous day data")
        
        # In production, load from database or broker API
        # For now, initialize with placeholder data
        for instrument in Instrument:
            self.prev_day_data[instrument.value] = {
                "high": 0.0,
                "low": 0.0,
                "close": 0.0,
            }
            
        # Subscribe to additional signals
        if self.message_bus:
            await self.message_bus.subscribe(
                [MessageType.EVENT_FLAG],
                self._handle_event_flag,
            )
            
    async def handle_message(self, message: AgentMessage) -> None:
        """Route incoming messages to appropriate handlers"""
        try:
            if message.msg_type == MessageType.TICK_UPDATE:
                await self._handle_tick(message.payload)
            elif message.msg_type == MessageType.OI_SNAPSHOT:
                await self._handle_oi(message.payload)
            elif message.msg_type == MessageType.VIX_UPDATE:
                await self._handle_vix(message.payload)
            elif message.msg_type == MessageType.EVENT_FLAG:
                await self._handle_event_flag(message)
        except Exception as e:
            self.logger.error("market_analyst.handle_error", error=str(e))
            
    async def _handle_tick(self, payload: dict) -> None:
        """Process tick update"""
        tick = TickUpdate(**payload)
        symbol = tick.symbol
        
        # Store tick
        self.tick_data[symbol].append(tick)
        
        # Limit stored ticks (keep last hour)
        max_ticks = 3600 * 2  # ~2 ticks per second for 1 hour
        if len(self.tick_data[symbol]) > max_ticks:
            self.tick_data[symbol] = self.tick_data[symbol][-max_ticks:]
            
        # Update candle data
        await self._update_candles(symbol)
        
        # Compute and publish indicators
        indicators = await self._compute_indicators(symbol)
        if indicators:
            await self.publish(
                MessageType.INDICATOR_UPDATE,
                indicators.model_dump(),
            )
            
        # Check if regime signal is due
        await self._maybe_publish_regime(symbol)
        
    async def _handle_oi(self, payload: dict) -> None:
        """Process OI snapshot"""
        oi = OISnapshot(**payload)
        self.oi_data[oi.symbol][oi.strike] = oi
        
    async def _handle_vix(self, payload: dict) -> None:
        """Process VIX update"""
        vix = VIXUpdate(**payload)
        self.current_vix = vix.vix_value
        self.vix_history.append(vix)
        
        # Keep last 24 hours of VIX data
        cutoff = datetime.utcnow() - timedelta(hours=24)
        self.vix_history = [v for v in self.vix_history if v.timestamp > cutoff]
        
    async def _handle_event_flag(self, message: AgentMessage) -> None:
        """Handle event flag from News Agent"""
        self._event_flag_active = True
        self.logger.info(
            "market_analyst.event_flag_received",
            event=message.payload.get("event_type"),
        )
        
    async def _update_candles(self, symbol: str) -> None:
        """Update 5-minute candle data from ticks"""
        ticks = self.tick_data.get(symbol, [])
        if not ticks:
            return
            
        # Convert to DataFrame
        df = pd.DataFrame([
            {
                "timestamp": t.timestamp,
                "price": t.ltp,
                "volume": t.volume or 0,
            }
            for t in ticks
        ])
        
        if df.empty:
            return
            
        # Resample to 5-minute candles
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df.set_index("timestamp", inplace=True)
        
        candles = df.resample("5min").agg({
            "price": ["first", "max", "min", "last"],
            "volume": "sum",
        })
        
        candles.columns = ["open", "high", "low", "close", "volume"]
        candles = candles.dropna()
        
        self.candle_data[symbol] = candles
        
    def _compute_cpr(self, symbol: str) -> Optional[CPRIndicator]:
        """Compute Central Pivot Range from previous day data"""
        prev = self.prev_day_data.get(symbol)
        if not prev or prev["high"] == 0:
            return None
            
        high = prev["high"]
        low = prev["low"]
        close = prev["close"]
        
        # CPR calculation
        pivot = (high + low + close) / 3
        bc = (high + low) / 2  # Bottom Central
        tc = (pivot - bc) + pivot  # Top Central
        width = abs(tc - bc)
        
        return CPRIndicator(
            pivot=round(pivot, 2),
            bc=round(bc, 2),
            tc=round(tc, 2),
            width_pts=round(width, 2),
            prev_high=high,
            prev_low=low,
            prev_close=close,
        )
        
    def _compute_vwap(self, symbol: str) -> Optional[float]:
        """Compute Volume Weighted Average Price"""
        candles = self.candle_data.get(symbol)
        if candles is None or candles.empty:
            return None
            
        # VWAP = sum(price * volume) / sum(volume)
        typical_price = (candles["high"] + candles["low"] + candles["close"]) / 3
        cumulative_tpv = (typical_price * candles["volume"]).cumsum()
        cumulative_volume = candles["volume"].cumsum()
        
        vwap = cumulative_tpv / cumulative_volume
        return round(vwap.iloc[-1], 2) if not vwap.empty else None
        
    def _compute_ema(self, symbol: str, period: int = 20) -> Optional[float]:
        """Compute Exponential Moving Average"""
        candles = self.candle_data.get(symbol)
        if candles is None or len(candles) < period:
            return None
            
        ema = candles["close"].ewm(span=period, adjust=False).mean()
        return round(ema.iloc[-1], 2)
        
    def _compute_ema_9_20(self, symbol: str) -> Tuple[Optional[float], Optional[float]]:
        """
        Compute 9 and 20 EMA for Stockburner strategy.
        Returns (ema_9, ema_20)
        """
        candles = self.candle_data.get(symbol)
        if candles is None or len(candles) < 20:
            return None, None
            
        ema_9 = candles["close"].ewm(span=9, adjust=False).mean()
        ema_20 = candles["close"].ewm(span=20, adjust=False).mean()
        
        return round(ema_9.iloc[-1], 2), round(ema_20.iloc[-1], 2)
        
    def _detect_ema_crossover(self, symbol: str) -> Optional[str]:
        """
        Detect 9/20 EMA crossover for Stockburner strategy.
        
        Returns:
        - "bullish": 9 EMA just crossed above 20 EMA
        - "bearish": 9 EMA just crossed below 20 EMA  
        - "bullish_confirmed": Bullish crossover with 2+ candles confirmation
        - "bearish_confirmed": Bearish crossover with 2+ candles confirmation
        - None: No crossover or insufficient data
        """
        candles = self.candle_data.get(symbol)
        if candles is None or len(candles) < 22:  # Need extra candles for crossover detection
            return None
            
        ema_9 = candles["close"].ewm(span=9, adjust=False).mean()
        ema_20 = candles["close"].ewm(span=20, adjust=False).mean()
        
        # Current and previous EMA values
        curr_ema_9 = ema_9.iloc[-1]
        curr_ema_20 = ema_20.iloc[-1]
        prev_ema_9 = ema_9.iloc[-2]
        prev_ema_20 = ema_20.iloc[-2]
        
        # Store current EMA values
        self.ema_9[symbol] = round(curr_ema_9, 2)
        self.ema_20[symbol] = round(curr_ema_20, 2)
        
        # Detect crossover
        prev_state = self.ema_crossover_state.get(symbol, "neutral")
        
        # Bullish crossover: 9 EMA crosses above 20 EMA
        if prev_ema_9 <= prev_ema_20 and curr_ema_9 > curr_ema_20:
            self.ema_crossover_state[symbol] = "bullish"
            self.ema_crossover_candles[symbol] = 1
            return "bullish"
            
        # Bearish crossover: 9 EMA crosses below 20 EMA
        elif prev_ema_9 >= prev_ema_20 and curr_ema_9 < curr_ema_20:
            self.ema_crossover_state[symbol] = "bearish"
            self.ema_crossover_candles[symbol] = 1
            return "bearish"
            
        # Track candles since crossover
        elif prev_state in ["bullish", "bearish"]:
            candles_since = self.ema_crossover_candles.get(symbol, 0) + 1
            self.ema_crossover_candles[symbol] = candles_since
            
            # Confirm if 2+ candles and still in same direction
            if candles_since >= 2:
                if prev_state == "bullish" and curr_ema_9 > curr_ema_20:
                    return "bullish_confirmed"
                elif prev_state == "bearish" and curr_ema_9 < curr_ema_20:
                    return "bearish_confirmed"
                else:
                    # Crossover failed
                    self.ema_crossover_state[symbol] = "neutral"
                    
        return None
        
    def _compute_max_pain(self, symbol: str) -> Optional[int]:
        """Compute OI max pain strike"""
        oi_chain = self.oi_data.get(symbol)
        if not oi_chain:
            return None
            
        # Max pain is the strike with highest combined OI
        max_oi = 0
        max_pain_strike = None
        
        for strike, oi in oi_chain.items():
            total_oi = oi.ce_oi + oi.pe_oi
            if total_oi > max_oi:
                max_oi = total_oi
                max_pain_strike = strike
                
        return max_pain_strike
        
    def _compute_pcr(self, symbol: str) -> Optional[float]:
        """Compute Put-Call Ratio"""
        oi_chain = self.oi_data.get(symbol)
        if not oi_chain:
            return None
            
        total_ce_oi = sum(oi.ce_oi for oi in oi_chain.values())
        total_pe_oi = sum(oi.pe_oi for oi in oi_chain.values())
        
        if total_ce_oi == 0:
            return None
            
        return round(total_pe_oi / total_ce_oi, 4)
        
    def _compute_vwap_slope(self, symbol: str) -> float:
        """Compute VWAP slope direction"""
        candles = self.candle_data.get(symbol)
        if candles is None or len(candles) < 5:
            return 0.0
            
        typical_price = (candles["high"] + candles["low"] + candles["close"]) / 3
        cumulative_tpv = (typical_price * candles["volume"]).cumsum()
        cumulative_volume = candles["volume"].cumsum()
        vwap_series = cumulative_tpv / cumulative_volume
        
        if len(vwap_series) < 5:
            return 0.0
            
        # Compute slope of last 5 points
        recent = vwap_series.tail(5)
        slope = (recent.iloc[-1] - recent.iloc[0]) / len(recent)
        
        return round(slope, 4)
        
    async def _compute_indicators(self, symbol: str) -> Optional[IndicatorUpdate]:
        """Compute all indicators for a symbol"""
        # Get instrument enum
        try:
            instrument = Instrument(symbol.split()[0] if " " in symbol else symbol)
        except ValueError:
            return None
            
        # Compute CPR
        cpr = self._compute_cpr(instrument.value)
        if not cpr:
            return None
            
        self.cpr_values[instrument.value] = cpr
        
        # Compute other indicators
        vwap = self._compute_vwap(symbol)
        ema_20 = self._compute_ema(symbol, 20)
        max_pain = self._compute_max_pain(symbol)
        pcr = self._compute_pcr(symbol)
        vwap_slope = self._compute_vwap_slope(symbol)
        
        # Compute 9/20 EMA for Stockburner strategy
        ema_9, ema_20_val = self._compute_ema_9_20(symbol)
        ema_crossover = self._detect_ema_crossover(symbol)
        
        if vwap is None:
            return None
            
        # Determine price vs VWAP
        ticks = self.tick_data.get(symbol, [])
        if not ticks:
            return None
            
        current_price = ticks[-1].ltp
        
        if abs(current_price - vwap) < 5:
            price_vs_vwap = "at"
        elif current_price > vwap:
            price_vs_vwap = "above"
        else:
            price_vs_vwap = "below"
            
        return IndicatorUpdate(
            instrument=instrument,
            cpr=cpr,
            vwap=vwap,
            ema_20=ema_20 or vwap,
            oi_max_pain=max_pain or 0,
            oi_pcr=pcr or 1.0,
            price_vs_vwap=price_vs_vwap,
            vwap_slope=vwap_slope,
            # Stockburner 9/20 EMA data
            ema_9=ema_9,
            ema_20_stockburner=ema_20_val,
            ema_crossover_signal=ema_crossover,
        )
        
    async def _maybe_publish_regime(self, symbol: str) -> None:
        """Publish regime signal if interval has elapsed"""
        now = datetime.utcnow()
        last_signal = self._last_regime_signal.get(symbol)
        
        if last_signal and (now - last_signal) < self._regime_signal_interval:
            return
            
        # Classify regime
        regime_signal = await self._classify_regime(symbol)
        if regime_signal:
            await self.publish(
                MessageType.REGIME_SIGNAL,
                regime_signal.model_dump(),
            )
            self._last_regime_signal[symbol] = now
            
            self.logger.info(
                "market_analyst.regime_signal",
                symbol=symbol,
                regime=regime_signal.regime.value,
                confidence=regime_signal.confidence,
            )
            
    async def _classify_regime(self, symbol: str) -> Optional[RegimeSignal]:
        """Classify current market regime using rules and LLM"""
        try:
            instrument = Instrument(symbol.split()[0] if " " in symbol else symbol)
        except ValueError:
            return None
            
        cpr = self.cpr_values.get(instrument.value)
        if not cpr:
            return None
            
        # Get current price
        ticks = self.tick_data.get(symbol, [])
        if not ticks:
            return None
            
        current_price = ticks[-1].ltp
        vwap = self._compute_vwap(symbol)
        vwap_slope = self._compute_vwap_slope(symbol)
        max_pain = self._compute_max_pain(symbol) or int(current_price)
        
        # Determine price vs VWAP
        if vwap:
            if abs(current_price - vwap) < 5:
                price_vs_vwap = "at"
            elif current_price > vwap:
                price_vs_vwap = "above"
            else:
                price_vs_vwap = "below"
        else:
            price_vs_vwap = "at"
            
        # Check VIX spike (>3 pts in 1 hour)
        vix_spike = False
        if len(self.vix_history) >= 2:
            hour_ago = datetime.utcnow() - timedelta(hours=1)
            old_vix = [v for v in self.vix_history if v.timestamp < hour_ago]
            if old_vix:
                vix_change = self.current_vix - old_vix[-1].vix_value
                vix_spike = vix_change > 3
                
        # Rule-based classification
        regime = MarketRegime.CHOPPY
        confidence = 0.5
        reasoning = "Mixed signals, defaulting to choppy"
        
        # Check for event day
        if self._event_flag_active and (self.current_vix > 20 or vix_spike):
            regime = MarketRegime.EVENT_DAY
            confidence = 0.85
            reasoning = "Event flag active with elevated VIX"
            
        # Check for range-bound expiry
        elif cpr.width_pts > 60:
            is_inside_range = cpr.prev_low <= current_price <= cpr.prev_high
            is_expiry_day = self._is_expiry_day(instrument)
            
            if is_inside_range and is_expiry_day:
                regime = MarketRegime.RANGE_BOUND_EXPIRY
                confidence = 0.75
                reasoning = f"Wide CPR ({cpr.width_pts:.0f}pts), price in range, expiry day"
                
        # Check for trending
        elif cpr.width_pts < 40:
            gap_open = current_price - cpr.pivot
            
            if gap_open > 0 and vwap_slope > 0:
                regime = MarketRegime.TRENDING_UP
                confidence = 0.72
                reasoning = f"Gap up above narrow CPR ({cpr.width_pts:.0f}pts), positive VWAP slope"
                
            elif gap_open < 0 and vwap_slope < 0:
                regime = MarketRegime.TRENDING_DOWN
                confidence = 0.72
                reasoning = f"Gap down below narrow CPR ({cpr.width_pts:.0f}pts), negative VWAP slope"
                
        return RegimeSignal(
            regime=regime,
            confidence=confidence,
            cpr_width_pts=cpr.width_pts,
            vix=self.current_vix,
            oi_max_pain=max_pain,
            price_vs_vwap=price_vs_vwap,
            reasoning=reasoning,
        )
        
    def _is_expiry_day(self, instrument: Instrument) -> bool:
        """Check if today is expiry day for the instrument"""
        from src.core.config import EXPIRY_SCHEDULE
        
        today = datetime.now()
        day_name = today.strftime("%A").lower()
        
        expiry_day = EXPIRY_SCHEDULE.get(instrument.value, "thursday")
        return day_name == expiry_day
        
    def set_previous_day_data(
        self,
        instrument: str,
        high: float,
        low: float,
        close: float,
    ) -> None:
        """Set previous day OHLC data for CPR calculation"""
        self.prev_day_data[instrument] = {
            "high": high,
            "low": low,
            "close": close,
        }
        
        # Recompute CPR
        self.cpr_values[instrument] = self._compute_cpr(instrument)


# Entry point
async def main():
    agent = MarketAnalystAgent()
    await agent.run()


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
