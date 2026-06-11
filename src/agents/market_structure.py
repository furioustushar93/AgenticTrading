"""
Market Structure Agent

Purpose: Analyze market structure using Smart Money Concepts (SMC)
Subscribes to: TICK_UPDATE, INDICATOR_UPDATE
Publishes: STRUCTURE_SIGNAL

Concepts Analyzed:
- Break of Structure (BOS)
- Change of Character (CHoCH)
- Order Blocks (OB)
- Fair Value Gaps (FVG/Imbalance)
- Liquidity Sweeps
- Support/Resistance Levels
- Supply/Demand Zones
"""
import asyncio
from collections import deque
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import numpy as np
import structlog

from src.core.schemas import (
    AgentMessage,
    MessageType,
    Instrument,
    StructureType,
    StructureSignal,
    SwingPoint as SwingPointSchema,
    OrderBlock,
    FairValueGap,
)
from .base_agent import BaseAgent

logger = structlog.get_logger()


@dataclass
class Candle:
    """OHLC Candle"""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0
    
    @property
    def is_bullish(self) -> bool:
        return self.close > self.open
        
    @property
    def is_bearish(self) -> bool:
        return self.close < self.open
        
    @property
    def body_size(self) -> float:
        return abs(self.close - self.open)
        
    @property
    def range_size(self) -> float:
        return self.high - self.low


@dataclass
class SwingPoint:
    """Swing high/low point"""
    price: float
    timestamp: datetime
    is_high: bool
    index: int
    broken: bool = False
    strength: int = 1  # 1-5 based on how many candles confirm


@dataclass
class StructureState:
    """Current market structure state"""
    trend: str = "neutral"  # bullish, bearish, neutral
    last_hh: Optional[float] = None  # Higher High
    last_hl: Optional[float] = None  # Higher Low
    last_lh: Optional[float] = None  # Lower High
    last_ll: Optional[float] = None  # Lower Low
    bos_active: bool = False
    choch_detected: bool = False


class MarketStructureAgent(BaseAgent):
    """
    Market Structure Agent using Smart Money Concepts.
    
    Analyzes:
    - Market structure (HH, HL, LH, LL)
    - Break of Structure (BOS)
    - Change of Character (CHoCH)
    - Order Blocks (institutional buying/selling)
    - Fair Value Gaps (imbalances)
    - Key support/resistance levels
    """
    
    def __init__(self):
        super().__init__("market_structure")
        
        # Candle storage
        self.candles: Dict[str, deque] = {}
        self.max_candles = 200
        
        # Swing points
        self.swing_highs: Dict[str, List[SwingPoint]] = {}
        self.swing_lows: Dict[str, List[SwingPoint]] = {}
        
        # Structure state per instrument
        self.structure_state: Dict[str, StructureState] = {}
        
        # Order blocks and FVGs
        self.order_blocks: Dict[str, List[OrderBlock]] = {}
        self.fair_value_gaps: Dict[str, List[FairValueGap]] = {}
        
        # Support/Resistance levels
        self.support_levels: Dict[str, List[float]] = {}
        self.resistance_levels: Dict[str, List[float]] = {}
        
        # Signal cooldown
        self._last_signal_time: Dict[str, datetime] = {}
        self._signal_cooldown = timedelta(minutes=15)
        
        # Candle building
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
        except Exception as e:
            logger.error("market_structure_error", error=str(e))
            
    async def _process_tick(self, payload: dict) -> None:
        """Build candles and analyze structure"""
        symbol = payload.get("symbol", "")
        price = payload.get("ltp", 0)
        timestamp = datetime.fromisoformat(payload.get("timestamp", datetime.utcnow().isoformat()))
        volume = payload.get("volume", 0)
        
        if not symbol or price <= 0:
            return
            
        # Initialize storage
        if symbol not in self.candles:
            self._initialize_symbol(symbol)
            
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
                
                # Analyze on new candle
                await self._analyze_structure(symbol)
                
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
            
    def _initialize_symbol(self, symbol: str) -> None:
        """Initialize storage for a symbol"""
        self.candles[symbol] = deque(maxlen=self.max_candles)
        self.swing_highs[symbol] = []
        self.swing_lows[symbol] = []
        self.structure_state[symbol] = StructureState()
        self.order_blocks[symbol] = []
        self.fair_value_gaps[symbol] = []
        self.support_levels[symbol] = []
        self.resistance_levels[symbol] = []
        
    async def _analyze_structure(self, symbol: str) -> None:
        """Main structure analysis"""
        candles = list(self.candles[symbol])
        if len(candles) < 20:
            return
            
        # Update swing points
        self._update_swing_points(symbol, candles)
        
        # Analyze market structure
        self._analyze_market_structure(symbol)
        
        # Detect order blocks
        self._detect_order_blocks(symbol, candles)
        
        # Detect fair value gaps
        self._detect_fvg(symbol, candles)
        
        # Update support/resistance
        self._update_levels(symbol, candles)
        
        # Generate signals
        await self._generate_signals(symbol, candles)
        
    def _update_swing_points(self, symbol: str, candles: List[Candle]) -> None:
        """Identify swing highs and lows with strength rating"""
        if len(candles) < 5:
            return
            
        # Check candle at position -3 (need 2 candles on each side)
        idx = len(candles) - 3
        if idx < 2:
            return
            
        candle = candles[idx]
        neighbors = candles[idx-2:idx+3]
        
        # Swing High
        if candle.high == max(c.high for c in neighbors):
            # Calculate strength (how many candles have lower highs)
            strength = sum(1 for c in neighbors if c.high < candle.high)
            swing = SwingPoint(
                price=candle.high,
                timestamp=candle.timestamp,
                is_high=True,
                index=idx,
                strength=strength,
            )
            self.swing_highs[symbol].append(swing)
            self.swing_highs[symbol] = self.swing_highs[symbol][-30:]
            
        # Swing Low
        if candle.low == min(c.low for c in neighbors):
            strength = sum(1 for c in neighbors if c.low > candle.low)
            swing = SwingPoint(
                price=candle.low,
                timestamp=candle.timestamp,
                is_high=False,
                index=idx,
                strength=strength,
            )
            self.swing_lows[symbol].append(swing)
            self.swing_lows[symbol] = self.swing_lows[symbol][-30:]
            
    def _analyze_market_structure(self, symbol: str) -> None:
        """
        Analyze HH, HL, LH, LL structure.
        Detect BOS and CHoCH.
        """
        state = self.structure_state[symbol]
        highs = self.swing_highs[symbol]
        lows = self.swing_lows[symbol]
        
        if len(highs) < 2 or len(lows) < 2:
            return
            
        # Get recent swings
        recent_high = highs[-1].price
        prev_high = highs[-2].price if len(highs) > 1 else recent_high
        
        recent_low = lows[-1].price
        prev_low = lows[-2].price if len(lows) > 1 else recent_low
        
        # Determine structure
        if recent_high > prev_high:
            state.last_hh = recent_high
        if recent_high < prev_high:
            state.last_lh = recent_high
            
        if recent_low > prev_low:
            state.last_hl = recent_low
        if recent_low < prev_low:
            state.last_ll = recent_low
            
        # Determine trend
        if state.last_hh and state.last_hl:
            if recent_high >= state.last_hh and recent_low >= state.last_hl:
                if state.trend != "bullish":
                    state.choch_detected = state.trend == "bearish"
                state.trend = "bullish"
                state.bos_active = True
                
        if state.last_lh and state.last_ll:
            if recent_high <= state.last_lh and recent_low <= state.last_ll:
                if state.trend != "bearish":
                    state.choch_detected = state.trend == "bullish"
                state.trend = "bearish"
                state.bos_active = True
                
    def _detect_order_blocks(self, symbol: str, candles: List[Candle]) -> None:
        """
        Detect Order Blocks (institutional entry zones).
        
        Bullish OB: Last bearish candle before a strong bullish move
        Bearish OB: Last bullish candle before a strong bearish move
        """
        if len(candles) < 10:
            return
            
        # Look for OB formation
        for i in range(len(candles) - 5, len(candles) - 1):
            if i < 1:
                continue
                
            candle = candles[i]
            next_candle = candles[i + 1]
            
            # Bullish Order Block
            if candle.is_bearish and next_candle.is_bullish:
                # Check if next candle engulfs or shows strong momentum
                if next_candle.body_size > candle.body_size * 1.5:
                    ob = OrderBlock(
                        top=candle.open,
                        bottom=candle.close,
                        is_bullish=True,
                        formation_time=candle.timestamp,
                        strength=min(next_candle.body_size / candle.body_size / 2, 1.0),
                    )
                    self._add_order_block(symbol, ob)
                    
            # Bearish Order Block
            if candle.is_bullish and next_candle.is_bearish:
                if next_candle.body_size > candle.body_size * 1.5:
                    ob = OrderBlock(
                        top=candle.close,
                        bottom=candle.open,
                        is_bullish=False,
                        formation_time=candle.timestamp,
                        strength=min(next_candle.body_size / candle.body_size / 2, 1.0),
                    )
                    self._add_order_block(symbol, ob)
                    
        # Check for mitigation (price returning to OB)
        current_price = candles[-1].close
        for ob in self.order_blocks[symbol]:
            if not ob.mitigated:
                if ob.is_bullish and ob.bottom <= current_price <= ob.top:
                    ob.mitigated = True
                elif not ob.is_bullish and ob.bottom <= current_price <= ob.top:
                    ob.mitigated = True
                    
    def _add_order_block(self, symbol: str, ob: OrderBlock) -> None:
        """Add order block, remove old ones"""
        self.order_blocks[symbol].append(ob)
        # Keep only recent unmitigated OBs
        self.order_blocks[symbol] = [
            o for o in self.order_blocks[symbol][-20:]
            if not o.mitigated
        ]
        
    def _detect_fvg(self, symbol: str, candles: List[Candle]) -> None:
        """
        Detect Fair Value Gaps (imbalances).
        
        Bullish FVG: Gap between candle 1's high and candle 3's low
        Bearish FVG: Gap between candle 1's low and candle 3's high
        """
        if len(candles) < 3:
            return
            
        # Check last 3 candles for FVG
        c1, c2, c3 = candles[-3], candles[-2], candles[-1]
        
        # Bullish FVG (gap up)
        if c3.low > c1.high:
            fvg = FairValueGap(
                top=c3.low,
                bottom=c1.high,
                is_bullish=True,
                formation_time=c2.timestamp,
            )
            self._add_fvg(symbol, fvg)
            
        # Bearish FVG (gap down)
        elif c3.high < c1.low:
            fvg = FairValueGap(
                top=c1.low,
                bottom=c3.high,
                is_bullish=False,
                formation_time=c2.timestamp,
            )
            self._add_fvg(symbol, fvg)
            
        # Check for fill
        current_price = candles[-1].close
        for fvg in self.fair_value_gaps[symbol]:
            if fvg.filled_pct < 100:
                if fvg.is_bullish and current_price < fvg.top:
                    fill_depth = (fvg.top - current_price) / (fvg.top - fvg.bottom)
                    fvg.filled_pct = min(fill_depth * 100, 100)
                elif not fvg.is_bullish and current_price > fvg.bottom:
                    fill_depth = (current_price - fvg.bottom) / (fvg.top - fvg.bottom)
                    fvg.filled_pct = min(fill_depth * 100, 100)
                    
    def _add_fvg(self, symbol: str, fvg: FairValueGap) -> None:
        """Add FVG, remove old/filled ones"""
        self.fair_value_gaps[symbol].append(fvg)
        self.fair_value_gaps[symbol] = [
            f for f in self.fair_value_gaps[symbol][-15:]
            if f.filled_pct < 100
        ]
        
    def _update_levels(self, symbol: str, candles: List[Candle]) -> None:
        """Update support and resistance levels"""
        # Use swing points as S/R
        support = []
        resistance = []
        
        for swing in self.swing_lows[symbol]:
            if swing.strength >= 3:
                support.append(swing.price)
                
        for swing in self.swing_highs[symbol]:
            if swing.strength >= 3:
                resistance.append(swing.price)
                
        # Cluster nearby levels
        self.support_levels[symbol] = self._cluster_levels(support)
        self.resistance_levels[symbol] = self._cluster_levels(resistance)
        
    def _cluster_levels(self, levels: List[float], threshold_pct: float = 0.002) -> List[float]:
        """Cluster nearby levels together"""
        if not levels:
            return []
            
        levels = sorted(levels)
        clustered = []
        current_cluster = [levels[0]]
        
        for level in levels[1:]:
            if abs(level - current_cluster[-1]) / current_cluster[-1] < threshold_pct:
                current_cluster.append(level)
            else:
                clustered.append(sum(current_cluster) / len(current_cluster))
                current_cluster = [level]
                
        clustered.append(sum(current_cluster) / len(current_cluster))
        return clustered[-10:]  # Keep only 10 most recent
        
    async def _generate_signals(self, symbol: str, candles: List[Candle]) -> None:
        """Generate trading signals based on structure analysis"""
        # Check cooldown
        last_time = self._last_signal_time.get(symbol)
        if last_time and datetime.utcnow() - last_time < self._signal_cooldown:
            return
            
        state = self.structure_state[symbol]
        current_price = candles[-1].close
        
        try:
            instrument = Instrument(symbol.split()[0] if " " in symbol else symbol)
        except ValueError:
            return
            
        signal = None
        
        # BOS Signal
        if state.bos_active:
            signal = self._create_bos_signal(symbol, instrument, state, current_price)
            state.bos_active = False
            
        # Order Block Entry
        if not signal:
            signal = self._check_order_block_entry(symbol, instrument, current_price)
            
        # FVG Entry
        if not signal:
            signal = self._check_fvg_entry(symbol, instrument, current_price)
            
        # Support/Resistance Entry
        if not signal:
            signal = self._check_level_entry(symbol, instrument, current_price, candles)
            
        if signal:
            await self._publish_signal(signal)
            self._last_signal_time[symbol] = datetime.utcnow()
            
    def _create_bos_signal(
        self,
        symbol: str,
        instrument: Instrument,
        state: StructureState,
        current_price: float,
    ) -> Optional[StructureSignal]:
        """Create Break of Structure signal"""
        if state.trend == "bullish":
            target = current_price * 1.003  # 0.3% target (1:1 with SL)
            stop_loss = current_price * 0.997
            
            return StructureSignal(
                structure_type=StructureType.BREAK_OF_STRUCTURE,
                instrument=instrument,
                direction="bullish",
                confidence=0.72,
                current_price=current_price,
                swing_highs=[SwingPointSchema(
                    price=s.price,
                    timestamp=s.timestamp,
                    is_high=True,
                    strength=s.strength,
                ) for s in self.swing_highs[symbol][-5:]],
                swing_lows=[SwingPointSchema(
                    price=s.price,
                    timestamp=s.timestamp,
                    is_high=False,
                    strength=s.strength,
                ) for s in self.swing_lows[symbol][-5:]],
                nearest_support=self.support_levels[symbol][-1] if self.support_levels[symbol] else None,
                nearest_resistance=self.resistance_levels[symbol][-1] if self.resistance_levels[symbol] else None,
                stop_loss=stop_loss,
                target=target,
                reasoning=f"Bullish BOS: HH at {state.last_hh:.0f}, HL at {state.last_hl:.0f}",
            )
            
        elif state.trend == "bearish":
            target = current_price * 0.997
            stop_loss = current_price * 1.003
            
            return StructureSignal(
                structure_type=StructureType.BREAK_OF_STRUCTURE,
                instrument=instrument,
                direction="bearish",
                confidence=0.72,
                current_price=current_price,
                swing_highs=[SwingPointSchema(
                    price=s.price,
                    timestamp=s.timestamp,
                    is_high=True,
                    strength=s.strength,
                ) for s in self.swing_highs[symbol][-5:]],
                swing_lows=[SwingPointSchema(
                    price=s.price,
                    timestamp=s.timestamp,
                    is_high=False,
                    strength=s.strength,
                ) for s in self.swing_lows[symbol][-5:]],
                nearest_support=self.support_levels[symbol][-1] if self.support_levels[symbol] else None,
                nearest_resistance=self.resistance_levels[symbol][-1] if self.resistance_levels[symbol] else None,
                stop_loss=stop_loss,
                target=target,
                reasoning=f"Bearish BOS: LH at {state.last_lh:.0f}, LL at {state.last_ll:.0f}",
            )
            
        return None
        
    def _check_order_block_entry(
        self,
        symbol: str,
        instrument: Instrument,
        current_price: float,
    ) -> Optional[StructureSignal]:
        """Check for order block entry opportunity"""
        for ob in self.order_blocks[symbol]:
            if ob.mitigated:
                continue
                
            # Price entering order block
            if ob.bottom <= current_price <= ob.top:
                if ob.is_bullish:
                    return StructureSignal(
                        structure_type=StructureType.ORDER_BLOCK,
                        instrument=instrument,
                        direction="bullish",
                        confidence=ob.strength * 0.8,
                        current_price=current_price,
                        order_blocks=[ob],
                        entry_zone=(ob.bottom, ob.top),
                        stop_loss=ob.bottom * 0.998,
                        target=current_price * 1.003,
                        reasoning=f"Bullish OB entry at {ob.bottom:.0f}-{ob.top:.0f}",
                    )
                else:
                    return StructureSignal(
                        structure_type=StructureType.ORDER_BLOCK,
                        instrument=instrument,
                        direction="bearish",
                        confidence=ob.strength * 0.8,
                        current_price=current_price,
                        order_blocks=[ob],
                        entry_zone=(ob.bottom, ob.top),
                        stop_loss=ob.top * 1.002,
                        target=current_price * 0.997,
                        reasoning=f"Bearish OB entry at {ob.bottom:.0f}-{ob.top:.0f}",
                    )
                    
        return None
        
    def _check_fvg_entry(
        self,
        symbol: str,
        instrument: Instrument,
        current_price: float,
    ) -> Optional[StructureSignal]:
        """Check for FVG fill entry"""
        for fvg in self.fair_value_gaps[symbol]:
            if fvg.filled_pct >= 50:  # Wait for 50% fill
                continue
                
            # Price entering FVG
            if fvg.bottom <= current_price <= fvg.top:
                if fvg.is_bullish:
                    return StructureSignal(
                        structure_type=StructureType.FAIR_VALUE_GAP,
                        instrument=instrument,
                        direction="bullish",
                        confidence=0.68,
                        current_price=current_price,
                        fair_value_gaps=[fvg],
                        entry_zone=(fvg.bottom, fvg.top),
                        stop_loss=fvg.bottom * 0.998,
                        target=current_price * 1.003,
                        reasoning=f"Bullish FVG fill at {fvg.bottom:.0f}-{fvg.top:.0f}",
                    )
                else:
                    return StructureSignal(
                        structure_type=StructureType.FAIR_VALUE_GAP,
                        instrument=instrument,
                        direction="bearish",
                        confidence=0.68,
                        current_price=current_price,
                        fair_value_gaps=[fvg],
                        entry_zone=(fvg.bottom, fvg.top),
                        stop_loss=fvg.top * 1.002,
                        target=current_price * 0.997,
                        reasoning=f"Bearish FVG fill at {fvg.bottom:.0f}-{fvg.top:.0f}",
                    )
                    
        return None
        
    def _check_level_entry(
        self,
        symbol: str,
        instrument: Instrument,
        current_price: float,
        candles: List[Candle],
    ) -> Optional[StructureSignal]:
        """Check for support/resistance level entries"""
        # Support bounce
        for support in self.support_levels[symbol]:
            if abs(current_price - support) / support < 0.002:  # Within 0.2%
                # Confirm bounce (bullish candle)
                if candles[-1].is_bullish:
                    return StructureSignal(
                        structure_type=StructureType.SUPPORT_LEVEL,
                        instrument=instrument,
                        direction="bullish",
                        confidence=0.70,
                        current_price=current_price,
                        nearest_support=support,
                        stop_loss=support * 0.997,
                        target=current_price * 1.003,
                        reasoning=f"Support bounce at {support:.0f}",
                    )
                    
        # Resistance rejection
        for resistance in self.resistance_levels[symbol]:
            if abs(current_price - resistance) / resistance < 0.002:
                if candles[-1].is_bearish:
                    return StructureSignal(
                        structure_type=StructureType.RESISTANCE_LEVEL,
                        instrument=instrument,
                        direction="bearish",
                        confidence=0.70,
                        current_price=current_price,
                        nearest_resistance=resistance,
                        stop_loss=resistance * 1.003,
                        target=current_price * 0.997,
                        reasoning=f"Resistance rejection at {resistance:.0f}",
                    )
                    
        return None
        
    async def _publish_signal(self, signal: StructureSignal) -> None:
        """Publish structure signal"""
        message = AgentMessage(
            msg_type=MessageType.STRUCTURE_SIGNAL,
            from_agent=self.name,
            payload=signal.model_dump(),
        )
        
        await self.message_bus.publish(message)
        
        logger.info(
            "structure_signal",
            structure_type=signal.structure_type.value,
            instrument=signal.instrument.value,
            direction=signal.direction,
            confidence=signal.confidence,
            entry=signal.current_price,
            target=signal.target,
            stop_loss=signal.stop_loss,
        )


async def main():
    """Run Market Structure Agent standalone"""
    agent = MarketStructureAgent()
    await agent.start()
    
    
if __name__ == "__main__":
    asyncio.run(main())
