"""
Strategy Selector Agent

Purpose: Match market regime to the appropriate trading setup from the playbook
Subscribes to: REGIME_SIGNAL, INDICATOR_UPDATE
Publishes: SETUP_RECOMMENDATION
"""
import asyncio
import json
from datetime import datetime, time
from typing import Dict, List, Optional

import structlog

from src.core.config import settings, SETUP_CONFIG, INSTRUMENT_LOT_SIZES
from src.core.schemas import (
    AgentMessage,
    MessageType,
    MarketRegime,
    SetupType,
    Instrument,
    ExpiryType,
    SetupRecommendation,
    SuggestedStrikes,
    RegimeSignal,
    IndicatorUpdate,
)
from .base_agent import BaseAgent

logger = structlog.get_logger()

STRATEGY_SELECTOR_SYSTEM_PROMPT = """You are the Strategy Selector Agent. Given the current market regime and indicator snapshot, select the single best trading setup from the playbook.

Evaluate all setups against the scoring matrix. Output ONLY JSON.

Setup Scoring Matrix:
- iron_fly: regime=range_bound_expiry, min_confidence=0.70, expiry_day_only
- iron_condor: regime=range_bound_expiry, min_confidence=0.65, expiry_or_next_week
- cpr_pullback_long: regime=trending_up, min_confidence=0.72, any_day
- cpr_pullback_short: regime=trending_down, min_confidence=0.72, any_day  
- 3pm_scalp: any_non_event, min_confidence=0.60, 2:45PM+ only
- vega_crush_strangle: regime=event_day, min_confidence=0.80, post_event
- calendar_spread: regime=event_day, min_confidence=0.75, current+next_week
- ema_9_20_long: ema_bullish_confirmed, min_confidence=0.70, 9:30AM-2:30PM (Stockburner)
- ema_9_20_short: ema_bearish_confirmed, min_confidence=0.70, 9:30AM-2:30PM (Stockburner)
- no_trade: choppy or low confidence

Stockburner 9/20 EMA Strategy Rules:
1. Wait for 9 EMA to cross 20 EMA
2. Wait for 2 candle confirmation (price stays on correct side)
3. Entry: Buy ATM CE for bullish, Buy ATM PE for bearish
4. SL: Below swing low (bullish) or above swing high (bearish)
5. Target: 50% profit or trail with 9 EMA

Output JSON schema:
{
    "setup": "iron_fly|iron_condor|cpr_pullback_long|cpr_pullback_short|3pm_scalp|vega_crush_strangle|calendar_spread|ema_9_20_long|ema_9_20_short|no_trade",
    "confidence": 0.0-1.0,
    "instrument": "NIFTY|BANKNIFTY|FINNIFTY|MIDCPNIFTY",
    "expiry": "current_week|next_week",
    "suggested_strikes": {
        "sell_call": number or null,
        "sell_put": number or null,
        "buy_call": number or null,
        "buy_put": number or null
    },
    "reasoning": "Max 2 sentences"
}"""


class StrategySelectorAgent(BaseAgent):
    """
    Strategy Selector Agent for matching regime to trading setups.
    
    Evaluates all setups against:
    - Current market regime
    - Confidence thresholds
    - Time windows
    - Expiry constraints
    """
    
    def __init__(self):
        super().__init__("strategy_selector")
        
        # Latest signals from other agents
        self._latest_regime: Optional[RegimeSignal] = None
        self._latest_indicators: Dict[str, IndicatorUpdate] = {}
        
        # Event flag state
        self._event_active = False
        self._event_settled = False
        
        # Track last recommendation to avoid spam
        self._last_recommendation_time: Optional[datetime] = None
        self._recommendation_cooldown_seconds = 60
        
    @property
    def subscribed_message_types(self) -> List[MessageType]:
        return [
            MessageType.REGIME_SIGNAL,
            MessageType.INDICATOR_UPDATE,
            MessageType.EVENT_FLAG,
            MessageType.VIX_UPDATE,
        ]
        
    async def handle_message(self, message: AgentMessage) -> None:
        """Process incoming messages"""
        try:
            if message.msg_type == MessageType.REGIME_SIGNAL:
                await self._handle_regime_signal(message)
            elif message.msg_type == MessageType.INDICATOR_UPDATE:
                await self._handle_indicator_update(message)
            elif message.msg_type == MessageType.EVENT_FLAG:
                self._event_active = True
            elif message.msg_type == MessageType.VIX_UPDATE:
                pass  # VIX handled via indicators
        except Exception as e:
            self.logger.error("strategy_selector.handle_error", error=str(e))
            
    async def _handle_regime_signal(self, message: AgentMessage) -> None:
        """Process regime signal and generate setup recommendation"""
        regime_signal = RegimeSignal(**message.payload)
        self._latest_regime = regime_signal
        
        self.logger.info(
            "strategy_selector.regime_received",
            regime=regime_signal.regime.value,
            confidence=regime_signal.confidence,
        )
        
        # Generate setup recommendation
        await self._evaluate_and_recommend()
        
    async def _handle_indicator_update(self, message: AgentMessage) -> None:
        """Store latest indicator data"""
        indicators = IndicatorUpdate(**message.payload)
        self._latest_indicators[indicators.instrument.value] = indicators
        
    async def _evaluate_and_recommend(self) -> None:
        """Evaluate all setups and publish best recommendation"""
        if not self._latest_regime:
            return
            
        # Check cooldown
        now = datetime.now()
        if self._last_recommendation_time:
            elapsed = (now - self._last_recommendation_time).total_seconds()
            if elapsed < self._recommendation_cooldown_seconds:
                return
                
        regime = self._latest_regime
        
        # Check if confidence is too low for any setup
        if regime.confidence < 0.60:
            await self._publish_no_trade(
                "Low regime confidence",
                regime.confidence,
            )
            return
            
        # Evaluate each setup
        best_setup = await self._find_best_setup(regime)
        
        if best_setup:
            await self.publish(
                MessageType.SETUP_RECOMMENDATION,
                best_setup.model_dump(),
            )
            
            self._last_recommendation_time = now
            
            self.logger.info(
                "strategy_selector.recommendation",
                setup=best_setup.setup.value,
                instrument=best_setup.instrument.value,
                confidence=best_setup.confidence,
            )
        else:
            await self._publish_no_trade(
                "No suitable setup for current conditions",
                regime.confidence,
            )
            
    async def _find_best_setup(
        self,
        regime: RegimeSignal,
    ) -> Optional[SetupRecommendation]:
        """Find the best matching setup for current conditions"""
        current_time = datetime.now().time()
        
        # Determine instrument based on expiry day
        instrument = self._get_expiry_instrument()
        indicators = self._latest_indicators.get(instrument.value)
        
        # Check each setup
        candidates = []
        
        # Iron Fly - Expiry day, range-bound
        if regime.regime == MarketRegime.RANGE_BOUND_EXPIRY:
            if regime.confidence >= 0.70:
                if self._is_in_window("09:45", "10:15"):
                    score = self._score_iron_fly(regime, indicators)
                    if score > 0:
                        candidates.append((SetupType.IRON_FLY, score, instrument))
                        
            if regime.confidence >= 0.65:
                if self._is_in_window("09:45", "10:30"):
                    score = self._score_iron_condor(regime, indicators)
                    if score > 0:
                        candidates.append((SetupType.IRON_CONDOR, score, instrument))
                        
        # CPR Pullback - Trending days
        if regime.regime == MarketRegime.TRENDING_UP:
            if regime.confidence >= 0.72:
                if self._is_in_window("09:30", "13:00"):
                    score = self._score_cpr_pullback(regime, indicators, "long")
                    if score > 0:
                        candidates.append((SetupType.CPR_PULLBACK_LONG, score, instrument))
                        
        if regime.regime == MarketRegime.TRENDING_DOWN:
            if regime.confidence >= 0.72:
                if self._is_in_window("09:30", "13:00"):
                    score = self._score_cpr_pullback(regime, indicators, "short")
                    if score > 0:
                        candidates.append((SetupType.CPR_PULLBACK_SHORT, score, instrument))
                        
        # 3 PM Scalp - Any non-event day
        if regime.regime != MarketRegime.EVENT_DAY:
            if regime.confidence >= 0.60:
                if self._is_in_window("14:45", "15:05"):
                    score = self._score_3pm_scalp(regime, indicators)
                    if score > 0:
                        # Only NIFTY or BANKNIFTY for scalp
                        scalp_instrument = Instrument.NIFTY if instrument not in [
                            Instrument.NIFTY, Instrument.BANKNIFTY
                        ] else instrument
                        candidates.append((SetupType.THREE_PM_SCALP, score, scalp_instrument))
                        
        # Event day setups
        if regime.regime == MarketRegime.EVENT_DAY and self._event_settled:
            if regime.confidence >= 0.80:
                score = self._score_vega_crush(regime, indicators)
                if score > 0:
                    candidates.append((SetupType.VEGA_CRUSH_STRANGLE, score, Instrument.NIFTY))
                    
            if regime.confidence >= 0.75:
                score = self._score_calendar_spread(regime, indicators)
                if score > 0:
                    candidates.append((SetupType.CALENDAR_SPREAD, score, Instrument.NIFTY))
                    
        # Stockburner 9/20 EMA Strategy - works in any regime except event days
        if regime.regime != MarketRegime.EVENT_DAY:
            if self._is_in_window("09:30", "14:30"):
                ema_score, ema_direction = self._score_ema_9_20(regime, indicators)
                if ema_score > 0:
                    if ema_direction == "long":
                        candidates.append((SetupType.EMA_9_20_LONG, ema_score, instrument))
                    else:
                        candidates.append((SetupType.EMA_9_20_SHORT, ema_score, instrument))
                    
        if not candidates:
            return None
            
        # Sort by score and pick the best
        candidates.sort(key=lambda x: x[1], reverse=True)
        best_setup, best_score, best_instrument = candidates[0]
        
        # Generate strikes
        strikes = self._generate_strikes(best_setup, best_instrument, indicators)
        
        # Determine expiry
        expiry = ExpiryType.CURRENT_WEEK
        if best_setup == SetupType.THREE_PM_SCALP:
            expiry = ExpiryType.NEXT_WEEK  # Never same-day for scalp
        elif best_setup == SetupType.CALENDAR_SPREAD:
            expiry = ExpiryType.NEXT_WEEK
            
        return SetupRecommendation(
            setup=best_setup,
            confidence=min(regime.confidence * (best_score / 100), 1.0),
            instrument=best_instrument,
            expiry=expiry,
            suggested_strikes=strikes,
            reasoning=self._generate_reasoning(best_setup, regime),
            entry_time_window=self._get_entry_window(best_setup),
        )
        
    def _score_iron_fly(
        self,
        regime: RegimeSignal,
        indicators: Optional[IndicatorUpdate],
    ) -> float:
        """Score Iron Fly setup (0-100)"""
        score = 50.0  # Base score
        
        # CPR width bonus (wider is better for Iron Fly)
        if regime.cpr_width_pts > 80:
            score += 20
        elif regime.cpr_width_pts > 60:
            score += 10
            
        # VIX sweet spot (15-18 ideal for selling)
        if 15 <= regime.vix <= 18:
            score += 15
        elif regime.vix < 15:
            score += 5
        elif regime.vix > 18:
            score -= 10
            
        # Price at VWAP is ideal (range-bound)
        if indicators and indicators.price_vs_vwap == "at":
            score += 10
            
        return max(0, score)
        
    def _score_iron_condor(
        self,
        regime: RegimeSignal,
        indicators: Optional[IndicatorUpdate],
    ) -> float:
        """Score Iron Condor setup (0-100)"""
        score = 45.0  # Base score (slightly lower than Iron Fly)
        
        # Same factors as Iron Fly but lower weight
        if regime.cpr_width_pts > 60:
            score += 15
            
        if 15 <= regime.vix <= 18:
            score += 10
            
        return max(0, score)
        
    def _score_cpr_pullback(
        self,
        regime: RegimeSignal,
        indicators: Optional[IndicatorUpdate],
        direction: str,
    ) -> float:
        """Score CPR Pullback setup (0-100)"""
        score = 50.0
        
        # Narrow CPR is better for trending days
        if regime.cpr_width_pts < 40:
            score += 20
        elif regime.cpr_width_pts < 60:
            score += 10
            
        # VWAP alignment
        if indicators:
            if direction == "long" and indicators.price_vs_vwap == "above":
                score += 15
            elif direction == "short" and indicators.price_vs_vwap == "below":
                score += 15
                
            # VWAP slope confirmation
            if direction == "long" and indicators.vwap_slope > 0:
                score += 10
            elif direction == "short" and indicators.vwap_slope < 0:
                score += 10
                
        return max(0, score)
        
    def _score_3pm_scalp(
        self,
        regime: RegimeSignal,
        indicators: Optional[IndicatorUpdate],
    ) -> float:
        """Score 3 PM Scalp setup (0-100)"""
        score = 40.0  # Lower base (opportunistic)
        
        # Looking for consolidation near key levels
        # This would need more real-time data
        
        # VIX should be moderate
        if 12 <= regime.vix <= 16:
            score += 15
            
        return max(0, score)
        
    def _score_vega_crush(
        self,
        regime: RegimeSignal,
        indicators: Optional[IndicatorUpdate],
    ) -> float:
        """Score Vega Crush setup (0-100)"""
        score = 30.0  # Conservative base for event plays
        
        # High VIX is required
        if regime.vix > 22:
            score += 30
        elif regime.vix > 20:
            score += 20
            
        # IV rank should be high (would need from Greeks Agent)
        
        return max(0, score)
        
    def _score_calendar_spread(
        self,
        regime: RegimeSignal,
        indicators: Optional[IndicatorUpdate],
    ) -> float:
        """Score Calendar Spread setup (0-100)"""
        score = 25.0  # Conservative
        
        if regime.vix > 20:
            score += 20
            
        return max(0, score)
        
    def _score_ema_9_20(
        self,
        regime: RegimeSignal,
        indicators: Optional[IndicatorUpdate],
    ) -> tuple:
        """
        Score Stockburner 9/20 EMA strategy.
        
        Returns: (score, direction) where direction is "long" or "short"
        
        Entry Rules (Stockburner):
        1. 9 EMA crosses 20 EMA
        2. Wait for 2 candle confirmation
        3. Price should be above both EMAs for long, below for short
        4. VIX should be moderate (not too high)
        """
        if not indicators:
            return 0, None
            
        # Check for EMA crossover signal
        crossover = getattr(indicators, 'ema_crossover_signal', None)
        ema_9 = getattr(indicators, 'ema_9', None)
        ema_20 = getattr(indicators, 'ema_20_stockburner', None)
        
        if not crossover or not ema_9 or not ema_20:
            return 0, None
            
        score = 0.0
        direction = None
        
        # Bullish setup: 9 EMA crossed above 20 EMA with confirmation
        if crossover in ["bullish", "bullish_confirmed"]:
            direction = "long"
            score = 50.0
            
            # Confirmation bonus
            if crossover == "bullish_confirmed":
                score += 25  # 2+ candles confirmation
                
            # Price above both EMAs
            if indicators.price_vs_vwap == "above":
                score += 10
                
            # VWAP slope confirming direction
            if indicators.vwap_slope > 0:
                score += 10
                
        # Bearish setup: 9 EMA crossed below 20 EMA with confirmation
        elif crossover in ["bearish", "bearish_confirmed"]:
            direction = "short"
            score = 50.0
            
            # Confirmation bonus
            if crossover == "bearish_confirmed":
                score += 25
                
            # Price below both EMAs
            if indicators.price_vs_vwap == "below":
                score += 10
                
            # VWAP slope confirming direction
            if indicators.vwap_slope < 0:
                score += 10
                
        # VIX adjustment
        if score > 0:
            if 12 <= regime.vix <= 18:
                score += 10  # Ideal VIX range
            elif regime.vix > 22:
                score -= 15  # Too volatile, reduce score
                
        return max(0, score), direction
        
    def _generate_strikes(
        self,
        setup: SetupType,
        instrument: Instrument,
        indicators: Optional[IndicatorUpdate],
    ) -> SuggestedStrikes:
        """Generate strike prices for the setup"""
        # Get current price reference
        if indicators:
            base_strike = indicators.oi_max_pain
        else:
            # Default to round number (would come from tick data)
            base_strike = 24000 if instrument == Instrument.NIFTY else 52000
            
        # Round to nearest 50 for NIFTY, 100 for BANKNIFTY
        strike_interval = 50 if instrument == Instrument.NIFTY else 100
        atm_strike = round(base_strike / strike_interval) * strike_interval
        
        if setup == SetupType.IRON_FLY:
            return SuggestedStrikes(
                sell_call=atm_strike,
                sell_put=atm_strike,
                buy_call=atm_strike + 100,
                buy_put=atm_strike - 100,
            )
            
        elif setup == SetupType.IRON_CONDOR:
            return SuggestedStrikes(
                sell_call=atm_strike + 100,
                sell_put=atm_strike - 100,
                buy_call=atm_strike + 200,
                buy_put=atm_strike - 200,
            )
            
        elif setup == SetupType.CPR_PULLBACK_LONG:
            return SuggestedStrikes(
                buy_call=atm_strike,  # ATM call buy
            )
            
        elif setup == SetupType.CPR_PULLBACK_SHORT:
            return SuggestedStrikes(
                buy_put=atm_strike,  # ATM put buy
            )
            
        elif setup == SetupType.THREE_PM_SCALP:
            return SuggestedStrikes(
                buy_call=atm_strike,  # ATM option (direction TBD)
            )
            
        elif setup == SetupType.VEGA_CRUSH_STRANGLE:
            return SuggestedStrikes(
                sell_call=atm_strike + 200,  # OTM
                sell_put=atm_strike - 200,
            )
            
        # Stockburner 9/20 EMA Strategy - Buy ATM options
        elif setup == SetupType.EMA_9_20_LONG:
            return SuggestedStrikes(
                buy_call=atm_strike,  # ATM CE for bullish crossover
            )
            
        elif setup == SetupType.EMA_9_20_SHORT:
            return SuggestedStrikes(
                buy_put=atm_strike,  # ATM PE for bearish crossover
            )
            
        return SuggestedStrikes()
        
    def _generate_reasoning(
        self,
        setup: SetupType,
        regime: RegimeSignal,
    ) -> str:
        """Generate reasoning for the recommendation"""
        setup_names = {
            SetupType.IRON_FLY: "Iron Fly",
            SetupType.IRON_CONDOR: "Iron Condor",
            SetupType.CPR_PULLBACK_LONG: "CPR Pullback Long",
            SetupType.CPR_PULLBACK_SHORT: "CPR Pullback Short",
            SetupType.THREE_PM_SCALP: "3 PM Scalp",
            SetupType.VEGA_CRUSH_STRANGLE: "Vega Crush Strangle",
            SetupType.CALENDAR_SPREAD: "Calendar Spread",
            SetupType.EMA_9_20_LONG: "9/20 EMA Long (Stockburner)",
            SetupType.EMA_9_20_SHORT: "9/20 EMA Short (Stockburner)",
        }
        
        return (
            f"{setup_names.get(setup, setup.value)} selected for "
            f"{regime.regime.value} regime with {regime.confidence:.0%} confidence. "
            f"VIX at {regime.vix:.1f}, CPR width {regime.cpr_width_pts:.0f} pts."
        )
        
    def _get_entry_window(self, setup: SetupType) -> str:
        """Get entry time window for setup"""
        config = SETUP_CONFIG.get(setup.value, {})
        window = config.get("entry_window", ("09:15", "15:30"))
        
        if isinstance(window, tuple):
            return f"{window[0]}-{window[1]}"
        return window
        
    def _is_in_window(self, start: str, end: str) -> bool:
        """Check if current time is within window"""
        now = datetime.now().time()
        start_time = datetime.strptime(start, "%H:%M").time()
        end_time = datetime.strptime(end, "%H:%M").time()
        
        return start_time <= now <= end_time
        
    def _get_expiry_instrument(self) -> Instrument:
        """Get instrument with expiry today"""
        from src.core.config import EXPIRY_SCHEDULE
        
        today = datetime.now().strftime("%A").lower()
        
        for instrument, expiry_day in EXPIRY_SCHEDULE.items():
            if expiry_day == today:
                return Instrument(instrument)
                
        # Default to NIFTY
        return Instrument.NIFTY
        
    async def _publish_no_trade(self, reason: str, confidence: float) -> None:
        """Publish no-trade recommendation"""
        recommendation = SetupRecommendation(
            setup=SetupType.NO_TRADE,
            confidence=confidence,
            instrument=Instrument.NIFTY,
            expiry=ExpiryType.CURRENT_WEEK,
            suggested_strikes=SuggestedStrikes(),
            reasoning=reason,
        )
        
        await self.publish(
            MessageType.SETUP_RECOMMENDATION,
            recommendation.model_dump(),
        )
        
        self._last_recommendation_time = datetime.now()


# Entry point
async def main():
    agent = StrategySelectorAgent()
    await agent.run()


if __name__ == "__main__":
    asyncio.run(main())
