"""
Orchestrator Agent

Purpose: Run the multi-agent debate, resolve conflicts, issue final go/no-go
Subscribes to: REGIME_SIGNAL, SETUP_RECOMMENDATION, GREEKS_UPDATE, EVENT_FLAG, 
              RISK_APPROVED/REJECTED
Publishes: EXECUTION_ORDER, DEBATE_LOG
"""
import asyncio
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from uuid import UUID, uuid4

import structlog
from langchain_core.messages import SystemMessage, HumanMessage

from src.core.config import settings
from src.core.schemas import (
    AgentMessage,
    MessageType,
    MarketRegime,
    SetupType,
    Instrument,
    ExpiryType,
    OptionType,
    OrderAction,
    RegimeSignal,
    SetupRecommendation,
    GreeksUpdate,
    EventFlag,
    RiskApproved,
    RiskRejected,
    ExecutionOrder,
    OrderLeg,
    DebateLog,
    KillSwitch,
    STREAM_KEYS,
)
from .base_agent import BaseAgent

logger = structlog.get_logger()

ORCHESTRATOR_SYSTEM_PROMPT = """You are the Orchestrator Agent of an Indian FnO trading system. You receive signals from specialist agents and must decide whether to place a trade.

You are the final decision-maker but you CANNOT override the Risk Manager's rejection.

Decision rules:
1. If Risk Manager issued RISK_REJECTED: output {"decision":"no_trade","reason":"risk_rejected"}
2. If agent signals conflict: output {"decision":"no_trade","reason":"signal_conflict","detail":"..."}
3. If all agents aligned and risk approved: output execution order JSON

Output schema when trading:
{
    "decision": "execute",
    "setup": "string",
    "instrument": "string",
    "legs": [{"action":"BUY|SELL","strike":number,"type":"CE|PE","expiry":"string","lots":number}],
    "entry_time_window": "HH:MM-HH:MM",
    "sl_per_leg_pct": 0.20-0.30,
    "target_profit_pct": 0.40-0.60,
    "debate_summary": "Max 3 sentences"
}

Output schema when not trading:
{
    "decision": "no_trade",
    "reason": "string",
    "detail": "optional string"
}"""


class OrchestratorAgent(BaseAgent):
    """
    Orchestrator Agent for multi-agent debate and decision-making.
    
    Debate Protocol:
    1. Trigger: REGIME_SIGNAL or SETUP_RECOMMENDATION with confidence >0.60
    2. Collection window: Wait up to 3s for all agent signals
    3. Conflict check: Verify regime and setup alignment
    4. Risk gate: Send to Risk Manager for validation
    5. Decision: Execute or No Trade with full reasoning
    6. Logging: Record every debate regardless of outcome
    """
    
    def __init__(self):
        super().__init__("orchestrator")
        
        # Signal buffers (correlation_id -> signal)
        self._regime_signals: Dict[str, RegimeSignal] = {}
        self._setup_recommendations: Dict[str, SetupRecommendation] = {}
        self._greeks_updates: Dict[str, GreeksUpdate] = {}
        self._event_flags: Dict[str, EventFlag] = {}
        
        # Pending risk decisions
        self._pending_risk_checks: Dict[UUID, dict] = {}
        
        # Active debates (trade_id -> debate state)
        self._active_debates: Dict[UUID, dict] = {}
        
        # Cooldown tracking
        self._last_trade_time: Optional[datetime] = None
        self._trade_cooldown = timedelta(minutes=5)
        
        # Kill switch state
        self._killed = False
        
    @property
    def subscribed_message_types(self) -> List[MessageType]:
        return [
            MessageType.REGIME_SIGNAL,
            MessageType.SETUP_RECOMMENDATION,
            MessageType.GREEKS_UPDATE,
            MessageType.EVENT_FLAG,
            MessageType.RISK_APPROVED,
            MessageType.RISK_REJECTED,
            MessageType.KILL_SWITCH,
        ]
        
    async def handle_message(self, message: AgentMessage) -> None:
        """Route messages to handlers"""
        try:
            if message.msg_type == MessageType.KILL_SWITCH:
                await self._handle_kill_switch(message)
                return
                
            if self._killed:
                return  # Ignore all other messages if killed
                
            if message.msg_type == MessageType.REGIME_SIGNAL:
                await self._handle_regime_signal(message)
            elif message.msg_type == MessageType.SETUP_RECOMMENDATION:
                await self._handle_setup_recommendation(message)
            elif message.msg_type == MessageType.GREEKS_UPDATE:
                await self._handle_greeks_update(message)
            elif message.msg_type == MessageType.EVENT_FLAG:
                await self._handle_event_flag(message)
            elif message.msg_type == MessageType.RISK_APPROVED:
                await self._handle_risk_approved(message)
            elif message.msg_type == MessageType.RISK_REJECTED:
                await self._handle_risk_rejected(message)
        except Exception as e:
            self.logger.error("orchestrator.handle_error", error=str(e))
            
    async def _handle_kill_switch(self, message: AgentMessage) -> None:
        """Handle kill switch activation"""
        kill = KillSwitch(**message.payload)
        
        self._killed = True
        
        self.logger.critical(
            "orchestrator.KILL_SWITCH_RECEIVED",
            reason=kill.reason,
        )
        
        # Cancel all active debates
        for trade_id in list(self._active_debates.keys()):
            await self._log_debate(
                trade_id,
                "no_trade",
                "Kill switch activated",
            )
            del self._active_debates[trade_id]
            
    async def _handle_regime_signal(self, message: AgentMessage) -> None:
        """Process regime signal and potentially trigger debate"""
        regime = RegimeSignal(**message.payload)
        
        # Store latest regime signal
        key = f"regime_{datetime.utcnow().strftime('%H%M')}"
        self._regime_signals[key] = regime
        
        # Clean old signals (keep last 10)
        if len(self._regime_signals) > 10:
            oldest = sorted(self._regime_signals.keys())[0]
            del self._regime_signals[oldest]
            
        self.logger.info(
            "orchestrator.regime_received",
            regime=regime.regime.value,
            confidence=regime.confidence,
        )
        
        # Check if this should trigger a debate
        if regime.confidence >= 0.60 and regime.regime != MarketRegime.CHOPPY:
            await self._maybe_start_debate(regime_signal=regime)
            
    async def _handle_setup_recommendation(self, message: AgentMessage) -> None:
        """Process setup recommendation"""
        recommendation = SetupRecommendation(**message.payload)
        
        # Store recommendation
        key = f"setup_{datetime.utcnow().strftime('%H%M')}"
        self._setup_recommendations[key] = recommendation
        
        # Clean old recommendations
        if len(self._setup_recommendations) > 10:
            oldest = sorted(self._setup_recommendations.keys())[0]
            del self._setup_recommendations[oldest]
            
        self.logger.info(
            "orchestrator.setup_received",
            setup=recommendation.setup.value,
            confidence=recommendation.confidence,
            instrument=recommendation.instrument.value,
        )
        
        # Trigger debate if not no_trade
        if recommendation.setup != SetupType.NO_TRADE and recommendation.confidence >= 0.60:
            await self._maybe_start_debate(setup_recommendation=recommendation)
            
    async def _handle_greeks_update(self, message: AgentMessage) -> None:
        """Process Greeks update"""
        greeks = GreeksUpdate(**message.payload)
        
        key = greeks.instrument.value
        self._greeks_updates[key] = greeks
        
    async def _handle_event_flag(self, message: AgentMessage) -> None:
        """Process event flag"""
        event = EventFlag(**message.payload)
        
        key = event.event_type
        self._event_flags[key] = event
        
        self.logger.info(
            "orchestrator.event_flag",
            event_type=event.event_type,
            severity=event.severity,
        )
        
    async def _handle_risk_approved(self, message: AgentMessage) -> None:
        """Process risk approval and issue execution order"""
        approval = RiskApproved(**message.payload)
        trade_id = approval.trade_id
        
        if trade_id not in self._active_debates:
            self.logger.warning(
                "orchestrator.orphan_approval",
                trade_id=str(trade_id),
            )
            return
            
        debate = self._active_debates[trade_id]
        debate["risk_decision"] = {"approved": True, "data": approval.model_dump()}
        
        # Generate and publish execution order
        await self._finalize_trade(trade_id, approval)
        
    async def _handle_risk_rejected(self, message: AgentMessage) -> None:
        """Process risk rejection"""
        rejection = RiskRejected(**message.payload)
        trade_id = rejection.trade_id
        
        if trade_id not in self._active_debates:
            return
            
        debate = self._active_debates[trade_id]
        debate["risk_decision"] = {"approved": False, "data": rejection.model_dump()}
        
        # Log debate with rejection
        await self._log_debate(
            trade_id,
            "rejected",
            f"Risk rejected: {rejection.rule_violated.value} - {rejection.reason}",
        )
        
        self.logger.info(
            "orchestrator.trade_rejected",
            trade_id=str(trade_id),
            rule=rejection.rule_violated.value,
        )
        
        del self._active_debates[trade_id]
        
    async def _maybe_start_debate(
        self,
        regime_signal: RegimeSignal = None,
        setup_recommendation: SetupRecommendation = None,
    ) -> None:
        """Start a debate if conditions are met"""
        # Check cooldown
        if self._last_trade_time:
            if datetime.utcnow() - self._last_trade_time < self._trade_cooldown:
                return
                
        # Check if already in active debate
        if len(self._active_debates) >= 1:
            return  # Only one debate at a time
            
        # Start debate
        trade_id = uuid4()
        
        self.logger.info(
            "orchestrator.DEBATE_STARTED",
            trade_id=str(trade_id),
        )
        
        self._active_debates[trade_id] = {
            "trade_id": trade_id,
            "started_at": datetime.utcnow(),
            "regime_signal": regime_signal,
            "setup_recommendation": setup_recommendation,
            "greeks": None,
            "events": list(self._event_flags.values()),
            "risk_decision": None,
        }
        
        # Wait for signal collection
        await asyncio.sleep(settings.debate_collection_window_ms / 1000)
        
        # Run debate
        await self._run_debate(trade_id)
        
    async def _run_debate(self, trade_id: UUID) -> None:
        """Run the multi-agent debate"""
        if trade_id not in self._active_debates:
            return
            
        debate = self._active_debates[trade_id]
        
        # Collect latest signals
        regime = debate.get("regime_signal") or self._get_latest_regime()
        setup = debate.get("setup_recommendation") or self._get_latest_setup()
        
        # Update debate with collected signals
        debate["regime_signal"] = regime
        debate["setup_recommendation"] = setup
        
        if setup:
            debate["greeks"] = self._greeks_updates.get(setup.instrument.value)
            
        # Check for conflicts
        conflict = self._check_conflicts(debate)
        
        if conflict:
            await self._log_debate(trade_id, "no_trade", conflict)
            del self._active_debates[trade_id]
            return
            
        # No conflict - send to risk manager
        if not setup or setup.setup == SetupType.NO_TRADE:
            await self._log_debate(trade_id, "no_trade", "No valid setup")
            del self._active_debates[trade_id]
            return
            
        # Build execution order for risk check
        execution_order = self._build_execution_order(trade_id, setup, debate)
        
        if not execution_order:
            await self._log_debate(trade_id, "no_trade", "Failed to build execution order")
            del self._active_debates[trade_id]
            return
            
        debate["execution_order"] = execution_order
        
        # Send to risk manager
        await self.publish(
            MessageType.EXECUTION_ORDER,
            execution_order.model_dump(),
            correlation_id=trade_id,
        )
        
        self.logger.info(
            "orchestrator.sent_to_risk",
            trade_id=str(trade_id),
            setup=setup.setup.value,
        )
        
        # Set timeout for risk response
        asyncio.create_task(self._risk_timeout(trade_id))
        
    async def _risk_timeout(self, trade_id: UUID) -> None:
        """Handle risk check timeout"""
        await asyncio.sleep(10)  # 10 second timeout
        
        if trade_id in self._active_debates:
            debate = self._active_debates[trade_id]
            
            if not debate.get("risk_decision"):
                await self._log_debate(
                    trade_id,
                    "no_trade",
                    "Risk check timeout - no response",
                )
                del self._active_debates[trade_id]
                
    def _get_latest_regime(self) -> Optional[RegimeSignal]:
        """Get the most recent regime signal"""
        if not self._regime_signals:
            return None
        latest_key = sorted(self._regime_signals.keys())[-1]
        return self._regime_signals[latest_key]
        
    def _get_latest_setup(self) -> Optional[SetupRecommendation]:
        """Get the most recent setup recommendation"""
        if not self._setup_recommendations:
            return None
        latest_key = sorted(self._setup_recommendations.keys())[-1]
        return self._setup_recommendations[latest_key]
        
    def _check_conflicts(self, debate: dict) -> Optional[str]:
        """Check for conflicts between agent signals"""
        regime = debate.get("regime_signal")
        setup = debate.get("setup_recommendation")
        events = debate.get("events", [])
        
        if not regime and not setup:
            return "No signals received"
            
        if not setup:
            return "No setup recommendation"
            
        if setup.setup == SetupType.NO_TRADE:
            return "Strategy selector recommends no trade"
            
        # Check regime-setup alignment
        if regime:
            expected_regime = self._get_expected_regime(setup.setup)
            if expected_regime and regime.regime != expected_regime:
                return f"Regime mismatch: {regime.regime.value} vs expected {expected_regime.value}"
                
        # Check for high-severity events blocking non-event setups
        high_events = [e for e in events if e.severity == "high"]
        if high_events and setup.setup not in [
            SetupType.VEGA_CRUSH_STRANGLE,
            SetupType.CALENDAR_SPREAD,
        ]:
            return f"High severity event active: {high_events[0].event_type}"
            
        # Check Greeks warnings
        greeks = debate.get("greeks")
        if greeks:
            if greeks.delta_warning:
                return f"Delta warning: {greeks.delta:.2f}"
            if greeks.gamma_warning:
                return f"Gamma warning: {greeks.gamma:.4f}"
                
        return None
        
    def _get_expected_regime(self, setup: SetupType) -> Optional[MarketRegime]:
        """Get expected regime for a setup"""
        mapping = {
            SetupType.IRON_FLY: MarketRegime.RANGE_BOUND_EXPIRY,
            SetupType.IRON_CONDOR: MarketRegime.RANGE_BOUND_EXPIRY,
            SetupType.CPR_PULLBACK_LONG: MarketRegime.TRENDING_UP,
            SetupType.CPR_PULLBACK_SHORT: MarketRegime.TRENDING_DOWN,
            SetupType.VEGA_CRUSH_STRANGLE: MarketRegime.EVENT_DAY,
            SetupType.CALENDAR_SPREAD: MarketRegime.EVENT_DAY,
        }
        return mapping.get(setup)
        
    def _build_execution_order(
        self,
        trade_id: UUID,
        setup: SetupRecommendation,
        debate: dict,
    ) -> Optional[ExecutionOrder]:
        """Build execution order from setup recommendation"""
        strikes = setup.suggested_strikes
        instrument = setup.instrument
        expiry = setup.expiry
        
        # Determine expiry string
        expiry_str = self._get_expiry_string(instrument, expiry)
        
        legs = []
        leg_id = 0
        
        # Build legs based on setup type
        if setup.setup in [SetupType.IRON_FLY, SetupType.IRON_CONDOR]:
            # Sell call
            if strikes.sell_call:
                leg_id += 1
                legs.append(OrderLeg(
                    leg_id=leg_id,
                    action=OrderAction.SELL,
                    symbol=f"{instrument.value}{expiry_str}{strikes.sell_call}CE",
                    strike=strikes.sell_call,
                    option_type=OptionType.CE,
                    expiry=expiry_str,
                    lots=1,
                ))
                
            # Sell put
            if strikes.sell_put:
                leg_id += 1
                legs.append(OrderLeg(
                    leg_id=leg_id,
                    action=OrderAction.SELL,
                    symbol=f"{instrument.value}{expiry_str}{strikes.sell_put}PE",
                    strike=strikes.sell_put,
                    option_type=OptionType.PE,
                    expiry=expiry_str,
                    lots=1,
                ))
                
            # Buy call (hedge)
            if strikes.buy_call:
                leg_id += 1
                legs.append(OrderLeg(
                    leg_id=leg_id,
                    action=OrderAction.BUY,
                    symbol=f"{instrument.value}{expiry_str}{strikes.buy_call}CE",
                    strike=strikes.buy_call,
                    option_type=OptionType.CE,
                    expiry=expiry_str,
                    lots=1,
                ))
                
            # Buy put (hedge)
            if strikes.buy_put:
                leg_id += 1
                legs.append(OrderLeg(
                    leg_id=leg_id,
                    action=OrderAction.BUY,
                    symbol=f"{instrument.value}{expiry_str}{strikes.buy_put}PE",
                    strike=strikes.buy_put,
                    option_type=OptionType.PE,
                    expiry=expiry_str,
                    lots=1,
                ))
                
        elif setup.setup == SetupType.CPR_PULLBACK_LONG:
            if strikes.buy_call:
                leg_id += 1
                legs.append(OrderLeg(
                    leg_id=leg_id,
                    action=OrderAction.BUY,
                    symbol=f"{instrument.value}{expiry_str}{strikes.buy_call}CE",
                    strike=strikes.buy_call,
                    option_type=OptionType.CE,
                    expiry=expiry_str,
                    lots=1,
                ))
                
        elif setup.setup == SetupType.CPR_PULLBACK_SHORT:
            if strikes.buy_put:
                leg_id += 1
                legs.append(OrderLeg(
                    leg_id=leg_id,
                    action=OrderAction.BUY,
                    symbol=f"{instrument.value}{expiry_str}{strikes.buy_put}PE",
                    strike=strikes.buy_put,
                    option_type=OptionType.PE,
                    expiry=expiry_str,
                    lots=1,
                ))
                
        elif setup.setup == SetupType.THREE_PM_SCALP:
            # Buy ATM option (direction based on breakout)
            if strikes.buy_call:
                leg_id += 1
                legs.append(OrderLeg(
                    leg_id=leg_id,
                    action=OrderAction.BUY,
                    symbol=f"{instrument.value}{expiry_str}{strikes.buy_call}CE",
                    strike=strikes.buy_call,
                    option_type=OptionType.CE,
                    expiry=expiry_str,
                    lots=1,
                ))
                
        elif setup.setup == SetupType.VEGA_CRUSH_STRANGLE:
            if strikes.sell_call:
                leg_id += 1
                legs.append(OrderLeg(
                    leg_id=leg_id,
                    action=OrderAction.SELL,
                    symbol=f"{instrument.value}{expiry_str}{strikes.sell_call}CE",
                    strike=strikes.sell_call,
                    option_type=OptionType.CE,
                    expiry=expiry_str,
                    lots=1,
                ))
                
            if strikes.sell_put:
                leg_id += 1
                legs.append(OrderLeg(
                    leg_id=leg_id,
                    action=OrderAction.SELL,
                    symbol=f"{instrument.value}{expiry_str}{strikes.sell_put}PE",
                    strike=strikes.sell_put,
                    option_type=OptionType.PE,
                    expiry=expiry_str,
                    lots=1,
                ))
                
        if not legs:
            return None
            
        # Get SL and target from config
        from src.core.config import SETUP_CONFIG
        setup_config = SETUP_CONFIG.get(setup.setup.value, {})
        sl_pct = setup_config.get("sl_per_leg_pct", (0.25, 0.25))
        if isinstance(sl_pct, tuple):
            sl_pct = sl_pct[0]
        target_pct = setup_config.get("target_profit_pct", 0.50)
        
        # Generate debate summary
        regime = debate.get("regime_signal")
        summary = f"Setup: {setup.setup.value}"
        if regime:
            summary += f", Regime: {regime.regime.value} ({regime.confidence:.0%})"
        summary += f", Instrument: {instrument.value}"
        
        return ExecutionOrder(
            trade_id=trade_id,
            setup=setup.setup,
            instrument=instrument,
            legs=legs,
            entry_time_window=setup.entry_time_window or "09:15-15:30",
            sl_per_leg_pct=sl_pct,
            target_profit_pct=target_pct,
            debate_summary=summary,
            risk_approval_id=trade_id,  # Will be updated after approval
        )
        
    def _get_expiry_string(
        self,
        instrument: Instrument,
        expiry: ExpiryType,
    ) -> str:
        """Get expiry date string for option symbol"""
        from datetime import date, timedelta
        
        today = date.today()
        
        # Find next expiry day
        if expiry == ExpiryType.CURRENT_WEEK:
            days_ahead = 0
        else:
            days_ahead = 7
            
        # Simplified - in production, use proper expiry calendar
        expiry_date = today + timedelta(days=days_ahead)
        
        return expiry_date.strftime("%d%b%y").upper()
        
    async def _finalize_trade(
        self,
        trade_id: UUID,
        approval: RiskApproved,
    ) -> None:
        """Finalize and publish execution order"""
        if trade_id not in self._active_debates:
            return
            
        debate = self._active_debates[trade_id]
        execution_order = debate.get("execution_order")
        
        if not execution_order:
            return
            
        # Update lots from risk approval
        for leg in execution_order.legs:
            leg.lots = approval.lots
            
        execution_order.risk_approval_id = approval.trade_id
        
        # Publish final execution order
        await self.publish(
            MessageType.EXECUTION_ORDER,
            execution_order.model_dump(),
            correlation_id=trade_id,
            requires_ack=True,
        )
        
        # Log debate
        await self._log_debate(
            trade_id,
            "execute",
            f"Trade approved with {approval.lots} lots, max loss ₹{approval.max_loss:.2f}",
        )
        
        self._last_trade_time = datetime.utcnow()
        
        self.logger.info(
            "orchestrator.TRADE_EXECUTED",
            trade_id=str(trade_id),
            setup=execution_order.setup.value,
            lots=approval.lots,
        )
        
        del self._active_debates[trade_id]
        
    async def _log_debate(
        self,
        trade_id: UUID,
        outcome: str,
        reasoning: str,
    ) -> None:
        """Log debate to database"""
        if trade_id not in self._active_debates:
            debate_data = {}
        else:
            debate_data = self._active_debates.get(trade_id, {})
            
        regime = debate_data.get("regime_signal")
        setup = debate_data.get("setup_recommendation")
        greeks = debate_data.get("greeks")
        risk = debate_data.get("risk_decision")
        
        debate_log = DebateLog(
            debate_id=trade_id,
            trigger_type="regime_signal" if regime else "setup_recommendation",
            market_analyst_signal=regime.model_dump() if regime else None,
            strategy_selector_signal=setup.model_dump() if setup else None,
            greeks_engine_signal=greeks.model_dump() if greeks else None,
            risk_manager_decision=risk,
            orchestrator_decision={
                "decision": outcome,
                "reasoning": reasoning,
            },
            final_outcome=outcome,
            reasoning=reasoning,
            execution_order_id=trade_id if outcome == "execute" else None,
        )
        
        await self.publish(
            MessageType.DEBATE_LOG,
            debate_log.model_dump(),
        )
        
        self.logger.info(
            "orchestrator.debate_logged",
            trade_id=str(trade_id),
            outcome=outcome,
        )


# Entry point
async def main():
    agent = OrchestratorAgent()
    await agent.run()


if __name__ == "__main__":
    asyncio.run(main())
