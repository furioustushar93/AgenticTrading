"""
Pattern Recognition Agent

Purpose: Detect classical chart patterns in price action
Subscribes to: TICK_UPDATE, INDICATOR_UPDATE
Publishes: PATTERN_SIGNAL

Patterns Detected:
- Double Top/Bottom
- Head & Shoulders / Inverse H&S
- Triangles (Ascending, Descending, Symmetrical)
- Flags and Pennants
- Wedges
- Cup and Handle
"""
import asyncio
from collections import deque
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

import numpy as np
import structlog

from src.core.schemas import (
    AgentMessage,
    MessageType,
    Instrument,
    ChartPatternType,
    PatternSignal,
)
from .base_agent import BaseAgent

logger = structlog.get_logger()


@dataclass
class Candle:
    """OHLC Candle data"""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0


@dataclass
class SwingPoint:
    """Swing high or low point"""
    price: float
    timestamp: datetime
    is_high: bool
    index: int


class PatternRecognitionAgent(BaseAgent):
    """
    Pattern Recognition Agent for detecting chart patterns.
    
    Uses price action analysis to identify:
    - Reversal patterns (Double Top/Bottom, H&S)
    - Continuation patterns (Flags, Triangles)
    - Breakout setups
    """
    
    def __init__(self):
        super().__init__("pattern_recognition")
        
        # Candle storage per instrument (5-min candles)
        self.candles: Dict[str, deque] = {}
        self.max_candles = 200  # Keep ~16 hours of 5-min data
        
        # Swing points
        self.swing_highs: Dict[str, List[SwingPoint]] = {}
        self.swing_lows: Dict[str, List[SwingPoint]] = {}
        
        # Pattern detection state
        self._last_pattern_time: Dict[str, datetime] = {}
        self._pattern_cooldown = timedelta(minutes=30)
        
        # Current candle being built
        self._current_candle: Dict[str, dict] = {}
        self._candle_start: Dict[str, datetime] = {}
        
    @property
    def subscribed_message_types(self) -> List[MessageType]:
        return [
            MessageType.TICK_UPDATE,
            MessageType.INDICATOR_UPDATE,
        ]
        
    async def handle_message(self, message: AgentMessage) -> None:
        """Process incoming messages"""
        try:
            if message.msg_type == MessageType.TICK_UPDATE:
                await self._process_tick(message.payload)
            elif message.msg_type == MessageType.INDICATOR_UPDATE:
                await self._on_indicator_update(message.payload)
        except Exception as e:
            logger.error("pattern_recognition_error", error=str(e))
            
    async def _process_tick(self, payload: dict) -> None:
        """Build candles from tick data"""
        symbol = payload.get("symbol", "")
        price = payload.get("ltp", 0)
        timestamp = datetime.fromisoformat(payload.get("timestamp", datetime.utcnow().isoformat()))
        volume = payload.get("volume", 0)
        
        if not symbol or price <= 0:
            return
            
        # Initialize storage
        if symbol not in self.candles:
            self.candles[symbol] = deque(maxlen=self.max_candles)
            self.swing_highs[symbol] = []
            self.swing_lows[symbol] = []
            
        # Build 5-minute candles
        candle_time = timestamp.replace(second=0, microsecond=0)
        candle_time = candle_time.replace(minute=(candle_time.minute // 5) * 5)
        
        if symbol not in self._current_candle or self._candle_start.get(symbol) != candle_time:
            # Save previous candle
            if symbol in self._current_candle and self._current_candle[symbol]:
                prev = self._current_candle[symbol]
                candle = Candle(
                    timestamp=self._candle_start[symbol],
                    open=prev["open"],
                    high=prev["high"],
                    low=prev["low"],
                    close=prev["close"],
                    volume=prev["volume"],
                )
                self.candles[symbol].append(candle)
                
                # Update swing points
                self._update_swing_points(symbol)
                
                # Check for patterns
                await self._detect_patterns(symbol)
                
            # Start new candle
            self._candle_start[symbol] = candle_time
            self._current_candle[symbol] = {
                "open": price,
                "high": price,
                "low": price,
                "close": price,
                "volume": volume,
            }
        else:
            # Update current candle
            curr = self._current_candle[symbol]
            curr["high"] = max(curr["high"], price)
            curr["low"] = min(curr["low"], price)
            curr["close"] = price
            curr["volume"] += volume
            
    def _update_swing_points(self, symbol: str) -> None:
        """Identify swing highs and lows"""
        candles = list(self.candles[symbol])
        if len(candles) < 5:
            return
            
        # Look at the candle 2 positions back (need confirmation)
        idx = len(candles) - 3
        if idx < 2:
            return
            
        candle = candles[idx]
        prev1 = candles[idx - 1]
        prev2 = candles[idx - 2]
        next1 = candles[idx + 1]
        next2 = candles[idx + 2]
        
        # Swing High: Higher high than 2 candles on each side
        if (candle.high > prev1.high and candle.high > prev2.high and
            candle.high > next1.high and candle.high > next2.high):
            swing = SwingPoint(
                price=candle.high,
                timestamp=candle.timestamp,
                is_high=True,
                index=idx,
            )
            self.swing_highs[symbol].append(swing)
            # Keep only recent swings
            self.swing_highs[symbol] = self.swing_highs[symbol][-20:]
            
        # Swing Low: Lower low than 2 candles on each side
        if (candle.low < prev1.low and candle.low < prev2.low and
            candle.low < next1.low and candle.low < next2.low):
            swing = SwingPoint(
                price=candle.low,
                timestamp=candle.timestamp,
                is_high=False,
                index=idx,
            )
            self.swing_lows[symbol].append(swing)
            self.swing_lows[symbol] = self.swing_lows[symbol][-20:]
            
    async def _detect_patterns(self, symbol: str) -> None:
        """Run all pattern detection algorithms"""
        # Check cooldown
        last_time = self._last_pattern_time.get(symbol)
        if last_time and datetime.utcnow() - last_time < self._pattern_cooldown:
            return
            
        candles = list(self.candles[symbol])
        if len(candles) < 30:
            return
            
        # Get instrument
        try:
            instrument = Instrument(symbol.split()[0] if " " in symbol else symbol)
        except ValueError:
            return
            
        # Run pattern detections
        patterns = []
        
        double_bottom = self._detect_double_bottom(symbol, candles)
        if double_bottom:
            patterns.append(double_bottom)
            
        double_top = self._detect_double_top(symbol, candles)
        if double_top:
            patterns.append(double_top)
            
        head_shoulders = self._detect_head_shoulders(symbol, candles)
        if head_shoulders:
            patterns.append(head_shoulders)
            
        inv_head_shoulders = self._detect_inverse_head_shoulders(symbol, candles)
        if inv_head_shoulders:
            patterns.append(inv_head_shoulders)
            
        triangle = self._detect_triangle(symbol, candles)
        if triangle:
            patterns.append(triangle)
            
        flag = self._detect_flag(symbol, candles)
        if flag:
            patterns.append(flag)
            
        # Publish best pattern (highest confidence)
        if patterns:
            best_pattern = max(patterns, key=lambda p: p.confidence)
            await self._publish_pattern(instrument, best_pattern)
            self._last_pattern_time[symbol] = datetime.utcnow()
            
    def _detect_double_bottom(
        self, 
        symbol: str, 
        candles: List[Candle]
    ) -> Optional[PatternSignal]:
        """
        Detect Double Bottom pattern.
        
        Criteria:
        1. Two swing lows at similar price levels (within 1%)
        2. Middle swing high between them
        3. Second low doesn't break first low significantly
        4. Breakout above neckline (middle high)
        """
        lows = self.swing_lows.get(symbol, [])
        highs = self.swing_highs.get(symbol, [])
        
        if len(lows) < 2 or len(highs) < 1:
            return None
            
        # Get recent lows
        recent_lows = lows[-5:]
        current_price = candles[-1].close
        
        for i in range(len(recent_lows) - 1):
            low1 = recent_lows[i]
            low2 = recent_lows[i + 1]
            
            # Check if lows are at similar levels (within 1%)
            low_diff_pct = abs(low1.price - low2.price) / low1.price
            if low_diff_pct > 0.01:
                continue
                
            # Find high between the lows
            middle_highs = [h for h in highs if low1.timestamp < h.timestamp < low2.timestamp]
            if not middle_highs:
                continue
                
            neckline = max(h.price for h in middle_highs)
            pattern_height = neckline - min(low1.price, low2.price)
            
            # Check for breakout above neckline
            if current_price > neckline:
                breakout_confirmed = current_price > neckline * 1.002  # 0.2% above
                
                return PatternSignal(
                    pattern_type=ChartPatternType.DOUBLE_BOTTOM,
                    instrument=Instrument.NIFTY,  # Will be set by caller
                    confidence=0.75 if breakout_confirmed else 0.60,
                    direction="bullish",
                    entry_price=current_price,
                    target_price=neckline + pattern_height,  # Measured move
                    stop_loss=min(low1.price, low2.price) * 0.998,
                    neckline=neckline,
                    pattern_height=pattern_height,
                    breakout_confirmed=breakout_confirmed,
                    formation_start=low1.timestamp,
                    formation_end=low2.timestamp,
                    reasoning=f"Double bottom at {low1.price:.0f}/{low2.price:.0f}, neckline {neckline:.0f}",
                )
                
        return None
        
    def _detect_double_top(
        self,
        symbol: str,
        candles: List[Candle]
    ) -> Optional[PatternSignal]:
        """
        Detect Double Top pattern.
        
        Mirror of double bottom - bearish reversal.
        """
        highs = self.swing_highs.get(symbol, [])
        lows = self.swing_lows.get(symbol, [])
        
        if len(highs) < 2 or len(lows) < 1:
            return None
            
        recent_highs = highs[-5:]
        current_price = candles[-1].close
        
        for i in range(len(recent_highs) - 1):
            high1 = recent_highs[i]
            high2 = recent_highs[i + 1]
            
            # Check if highs are at similar levels
            high_diff_pct = abs(high1.price - high2.price) / high1.price
            if high_diff_pct > 0.01:
                continue
                
            # Find low between the highs
            middle_lows = [l for l in lows if high1.timestamp < l.timestamp < high2.timestamp]
            if not middle_lows:
                continue
                
            neckline = min(l.price for l in middle_lows)
            pattern_height = max(high1.price, high2.price) - neckline
            
            # Check for breakdown below neckline
            if current_price < neckline:
                breakdown_confirmed = current_price < neckline * 0.998
                
                return PatternSignal(
                    pattern_type=ChartPatternType.DOUBLE_TOP,
                    instrument=Instrument.NIFTY,
                    confidence=0.75 if breakdown_confirmed else 0.60,
                    direction="bearish",
                    entry_price=current_price,
                    target_price=neckline - pattern_height,
                    stop_loss=max(high1.price, high2.price) * 1.002,
                    neckline=neckline,
                    pattern_height=pattern_height,
                    breakout_confirmed=breakdown_confirmed,
                    formation_start=high1.timestamp,
                    formation_end=high2.timestamp,
                    reasoning=f"Double top at {high1.price:.0f}/{high2.price:.0f}, neckline {neckline:.0f}",
                )
                
        return None
        
    def _detect_head_shoulders(
        self,
        symbol: str,
        candles: List[Candle]
    ) -> Optional[PatternSignal]:
        """
        Detect Head & Shoulders pattern.
        
        Criteria:
        1. Left shoulder (swing high)
        2. Head (higher swing high)
        3. Right shoulder (lower than head, similar to left)
        4. Neckline connecting the lows
        5. Breakdown below neckline
        """
        highs = self.swing_highs.get(symbol, [])
        lows = self.swing_lows.get(symbol, [])
        
        if len(highs) < 3 or len(lows) < 2:
            return None
            
        recent_highs = highs[-6:]
        current_price = candles[-1].close
        
        # Need at least 3 highs for H&S
        for i in range(len(recent_highs) - 2):
            left_shoulder = recent_highs[i]
            head = recent_highs[i + 1]
            right_shoulder = recent_highs[i + 2]
            
            # Head must be highest
            if not (head.price > left_shoulder.price and head.price > right_shoulder.price):
                continue
                
            # Shoulders should be similar (within 2%)
            shoulder_diff = abs(left_shoulder.price - right_shoulder.price) / left_shoulder.price
            if shoulder_diff > 0.02:
                continue
                
            # Find neckline lows
            left_low = [l for l in lows if left_shoulder.timestamp < l.timestamp < head.timestamp]
            right_low = [l for l in lows if head.timestamp < l.timestamp < right_shoulder.timestamp]
            
            if not left_low or not right_low:
                continue
                
            neckline = (min(l.price for l in left_low) + min(l.price for l in right_low)) / 2
            pattern_height = head.price - neckline
            
            # Check for breakdown
            if current_price < neckline:
                breakdown_confirmed = current_price < neckline * 0.997
                
                return PatternSignal(
                    pattern_type=ChartPatternType.HEAD_SHOULDERS,
                    instrument=Instrument.NIFTY,
                    confidence=0.80 if breakdown_confirmed else 0.65,
                    direction="bearish",
                    entry_price=current_price,
                    target_price=neckline - pattern_height,
                    stop_loss=right_shoulder.price * 1.002,
                    neckline=neckline,
                    pattern_height=pattern_height,
                    breakout_confirmed=breakdown_confirmed,
                    formation_start=left_shoulder.timestamp,
                    formation_end=right_shoulder.timestamp,
                    reasoning=f"H&S: LS={left_shoulder.price:.0f}, H={head.price:.0f}, RS={right_shoulder.price:.0f}",
                )
                
        return None
        
    def _detect_inverse_head_shoulders(
        self,
        symbol: str,
        candles: List[Candle]
    ) -> Optional[PatternSignal]:
        """Detect Inverse Head & Shoulders (bullish reversal)"""
        lows = self.swing_lows.get(symbol, [])
        highs = self.swing_highs.get(symbol, [])
        
        if len(lows) < 3 or len(highs) < 2:
            return None
            
        recent_lows = lows[-6:]
        current_price = candles[-1].close
        
        for i in range(len(recent_lows) - 2):
            left_shoulder = recent_lows[i]
            head = recent_lows[i + 1]
            right_shoulder = recent_lows[i + 2]
            
            # Head must be lowest
            if not (head.price < left_shoulder.price and head.price < right_shoulder.price):
                continue
                
            # Shoulders similar
            shoulder_diff = abs(left_shoulder.price - right_shoulder.price) / left_shoulder.price
            if shoulder_diff > 0.02:
                continue
                
            # Find neckline highs
            left_high = [h for h in highs if left_shoulder.timestamp < h.timestamp < head.timestamp]
            right_high = [h for h in highs if head.timestamp < h.timestamp < right_shoulder.timestamp]
            
            if not left_high or not right_high:
                continue
                
            neckline = (max(h.price for h in left_high) + max(h.price for h in right_high)) / 2
            pattern_height = neckline - head.price
            
            # Check for breakout
            if current_price > neckline:
                breakout_confirmed = current_price > neckline * 1.003
                
                return PatternSignal(
                    pattern_type=ChartPatternType.INVERSE_HEAD_SHOULDERS,
                    instrument=Instrument.NIFTY,
                    confidence=0.80 if breakout_confirmed else 0.65,
                    direction="bullish",
                    entry_price=current_price,
                    target_price=neckline + pattern_height,
                    stop_loss=right_shoulder.price * 0.998,
                    neckline=neckline,
                    pattern_height=pattern_height,
                    breakout_confirmed=breakout_confirmed,
                    formation_start=left_shoulder.timestamp,
                    formation_end=right_shoulder.timestamp,
                    reasoning=f"Inv H&S: LS={left_shoulder.price:.0f}, H={head.price:.0f}, RS={right_shoulder.price:.0f}",
                )
                
        return None
        
    def _detect_triangle(
        self,
        symbol: str,
        candles: List[Candle]
    ) -> Optional[PatternSignal]:
        """
        Detect Triangle patterns (Ascending, Descending, Symmetrical).
        
        Uses linear regression on swing highs and lows.
        """
        highs = self.swing_highs.get(symbol, [])
        lows = self.swing_lows.get(symbol, [])
        
        if len(highs) < 3 or len(lows) < 3:
            return None
            
        recent_highs = highs[-5:]
        recent_lows = lows[-5:]
        current_price = candles[-1].close
        
        # Calculate slopes
        high_prices = [h.price for h in recent_highs]
        low_prices = [l.price for l in recent_lows]
        
        if len(high_prices) < 2 or len(low_prices) < 2:
            return None
            
        # Simple slope calculation
        high_slope = (high_prices[-1] - high_prices[0]) / len(high_prices)
        low_slope = (low_prices[-1] - low_prices[0]) / len(low_prices)
        
        # Determine triangle type
        pattern_type = None
        direction = None
        
        # Ascending: flat top, rising bottom
        if abs(high_slope) < 0.1 and low_slope > 0.2:
            pattern_type = ChartPatternType.ASCENDING_TRIANGLE
            direction = "bullish"
            resistance = max(high_prices)
            if current_price > resistance:
                breakout = True
            else:
                return None
                
        # Descending: falling top, flat bottom
        elif high_slope < -0.2 and abs(low_slope) < 0.1:
            pattern_type = ChartPatternType.DESCENDING_TRIANGLE
            direction = "bearish"
            support = min(low_prices)
            if current_price < support:
                breakout = True
            else:
                return None
                
        # Symmetrical: converging
        elif high_slope < -0.1 and low_slope > 0.1:
            pattern_type = ChartPatternType.SYMMETRICAL_TRIANGLE
            apex = (max(high_prices) + min(low_prices)) / 2
            if current_price > apex:
                direction = "bullish"
                breakout = True
            elif current_price < apex:
                direction = "bearish"
                breakout = True
            else:
                return None
        else:
            return None
            
        pattern_height = max(high_prices) - min(low_prices)
        
        return PatternSignal(
            pattern_type=pattern_type,
            instrument=Instrument.NIFTY,
            confidence=0.70,
            direction=direction,
            entry_price=current_price,
            target_price=current_price + pattern_height if direction == "bullish" else current_price - pattern_height,
            stop_loss=min(low_prices) if direction == "bullish" else max(high_prices),
            pattern_height=pattern_height,
            breakout_confirmed=breakout,
            formation_start=recent_lows[0].timestamp,
            formation_end=datetime.utcnow(),
            reasoning=f"{pattern_type.value.replace('_', ' ').title()} breakout",
        )
        
    def _detect_flag(
        self,
        symbol: str,
        candles: List[Candle]
    ) -> Optional[PatternSignal]:
        """
        Detect Bull/Bear Flag patterns.
        
        Flag = Strong move (pole) followed by consolidation (flag).
        """
        if len(candles) < 30:
            return None
            
        current_price = candles[-1].close
        
        # Look for pole (strong move) in last 20-30 candles
        pole_start = candles[-30].close
        pole_end = candles[-15].close
        pole_move = pole_end - pole_start
        pole_pct = abs(pole_move) / pole_start
        
        # Need strong pole (>1% move)
        if pole_pct < 0.01:
            return None
            
        # Check for consolidation (flag) in last 15 candles
        flag_candles = candles[-15:]
        flag_highs = [c.high for c in flag_candles]
        flag_lows = [c.low for c in flag_candles]
        flag_range = max(flag_highs) - min(flag_lows)
        flag_range_pct = flag_range / current_price
        
        # Flag should be narrow consolidation (<0.5% range)
        if flag_range_pct > 0.005:
            return None
            
        # Determine direction
        if pole_move > 0:
            # Bull flag - breakout above flag
            flag_top = max(flag_highs)
            if current_price > flag_top:
                return PatternSignal(
                    pattern_type=ChartPatternType.BULL_FLAG,
                    instrument=Instrument.NIFTY,
                    confidence=0.72,
                    direction="bullish",
                    entry_price=current_price,
                    target_price=current_price + abs(pole_move),  # Measured move
                    stop_loss=min(flag_lows),
                    pattern_height=abs(pole_move),
                    breakout_confirmed=True,
                    formation_start=candles[-30].timestamp,
                    formation_end=datetime.utcnow(),
                    reasoning=f"Bull flag breakout, pole={pole_pct*100:.1f}%",
                )
        else:
            # Bear flag - breakdown below flag
            flag_bottom = min(flag_lows)
            if current_price < flag_bottom:
                return PatternSignal(
                    pattern_type=ChartPatternType.BEAR_FLAG,
                    instrument=Instrument.NIFTY,
                    confidence=0.72,
                    direction="bearish",
                    entry_price=current_price,
                    target_price=current_price - abs(pole_move),
                    stop_loss=max(flag_highs),
                    pattern_height=abs(pole_move),
                    breakout_confirmed=True,
                    formation_start=candles[-30].timestamp,
                    formation_end=datetime.utcnow(),
                    reasoning=f"Bear flag breakdown, pole={pole_pct*100:.1f}%",
                )
                
        return None
        
    async def _publish_pattern(self, instrument: Instrument, pattern: PatternSignal) -> None:
        """Publish pattern signal"""
        pattern.instrument = instrument
        
        message = AgentMessage(
            msg_type=MessageType.PATTERN_SIGNAL,
            from_agent=self.name,
            payload=pattern.model_dump(),
        )
        
        await self.message_bus.publish(message)
        
        logger.info(
            "pattern_detected",
            pattern=pattern.pattern_type.value,
            instrument=instrument.value,
            direction=pattern.direction,
            confidence=pattern.confidence,
            entry=pattern.entry_price,
            target=pattern.target_price,
            stop_loss=pattern.stop_loss,
        )
        
    async def _on_indicator_update(self, payload: dict) -> None:
        """Use indicator updates for additional context"""
        pass  # Can enhance pattern detection with indicator confluence


async def main():
    """Run Pattern Recognition Agent standalone"""
    agent = PatternRecognitionAgent()
    await agent.start()
    
    
if __name__ == "__main__":
    asyncio.run(main())
