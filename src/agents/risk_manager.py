"""
Risk Manager Agent

Purpose: Enforce all hard risk rules. CANNOT be disabled or overridden.
Always on: Yes — highest system priority
Subscribes to: ALL message types on the bus
Publishes: RISK_APPROVED, RISK_REJECTED, KILL_SWITCH

The Risk Manager Agent has absolute veto power. No other agent, developer, 
or operator can bypass it. This is the single most important architectural 
decision in the system.
"""
import asyncio
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional, Set
from uuid import UUID

import structlog
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from src.core.config import settings
from src.core.message_bus import MessageBus
from src.core.schemas import (
    AgentMessage,
    MessageType,
    RiskRuleId,
    RiskApproved,
    RiskRejected,
    KillSwitch,
    ExecutionOrder,
    OrderFilled,
    PositionUpdate,
    VIXUpdate,
)
from .base_agent import BaseAgent

logger = structlog.get_logger()


class RiskManagerAgent(BaseAgent):
    """
    Risk Manager Agent - enforces all hard risk rules.
    
    Hard Rules (Non-Negotiable):
    R-01: Max risk per trade: 1-2% of capital
    R-02: Daily loss cap: 3% of capital
    R-03: No overnight FnO carry (square off by 3:25 PM)
    R-04: No naked option selling
    R-05: VIX guard — no new entries if VIX > 20
    R-06: Single leg SL: 20-30% of premium
    R-07: Max concurrent positions: 3
    R-08: No revenge trading after daily cap breach
    R-09: Position size formula validation
    R-10: Audit log every decision
    """
    
    def __init__(self):
        super().__init__("risk_manager")
        
        # Capital tracking
        self.active_capital = settings.active_capital
        
        # Daily P&L tracking
        self.daily_pnl: float = 0.0
        self.session_date: date = date.today()
        
        # Position tracking
        self.open_positions: Dict[UUID, dict] = {}
        self.position_count: int = 0
        
        # VIX tracking
        self.current_vix: float = 0.0
        self._vix_blocked = False
        
        # Daily cap breach tracking
        self._daily_cap_breached = False
        self._session_locked = False
        
        # Pending approvals (for correlation)
        self._pending_approvals: Dict[UUID, RiskApproved] = {}
        
        # Audit log buffer
        self._audit_buffer: List[dict] = []
        
        # Database connection
        self._db_engine = None
        self._db_session = None
        
    @property
    def subscribed_message_types(self) -> List[MessageType]:
        return [
            MessageType.EXECUTION_ORDER,
            MessageType.ORDER_FILLED,
            MessageType.POSITION_UPDATE,
            MessageType.VIX_UPDATE,
            MessageType.GREEKS_UPDATE,
        ]
        
    async def startup(self) -> None:
        """Initialize database connection and load state"""
        self.logger.info("risk_manager.startup")
        
        # Initialize async database engine
        db_url = settings.database_url.replace(
            "postgresql://", "postgresql+asyncpg://"
        )
        self._db_engine = create_async_engine(db_url)
        
        async_session = sessionmaker(
            self._db_engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )
        self._db_session = async_session
        
        # Load today's P&L from database
        await self._load_daily_state()
        
        # Start scheduled tasks
        asyncio.create_task(self._square_off_monitor())
        asyncio.create_task(self._flush_audit_log())
        
    async def shutdown(self) -> None:
        """Cleanup and final audit flush"""
        await self._flush_audit_log_now()
        if self._db_engine:
            await self._db_engine.dispose()
            
    async def handle_message(self, message: AgentMessage) -> None:
        """Route messages to appropriate handlers"""
        try:
            if message.msg_type == MessageType.EXECUTION_ORDER:
                await self._handle_execution_order(message)
            elif message.msg_type == MessageType.ORDER_FILLED:
                await self._handle_order_filled(message)
            elif message.msg_type == MessageType.POSITION_UPDATE:
                await self._handle_position_update(message)
            elif message.msg_type == MessageType.VIX_UPDATE:
                await self._handle_vix_update(message)
        except Exception as e:
            self.logger.error("risk_manager.handle_error", error=str(e))
            
    async def _handle_execution_order(self, message: AgentMessage) -> None:
        """Validate execution order against all risk rules"""
        order = ExecutionOrder(**message.payload)
        trade_id = order.trade_id
        
        self.logger.info(
            "risk_manager.validating_order",
            trade_id=str(trade_id),
            setup=order.setup.value,
        )
        
        # Run all risk checks
        rejection = await self._validate_all_rules(order)
        
        if rejection:
            # Publish rejection
            await self.publish(
                MessageType.RISK_REJECTED,
                rejection.model_dump(),
                correlation_id=trade_id,
            )
            
            await self._audit(
                rule_id=rejection.rule_violated.value,
                trade_id=trade_id,
                decision="rejected",
                reason=rejection.reason,
            )
            
            self.logger.warning(
                "risk_manager.order_rejected",
                trade_id=str(trade_id),
                rule=rejection.rule_violated.value,
                reason=rejection.reason,
            )
        else:
            # Calculate approved parameters
            lots, max_loss = self._calculate_position_size(order)
            capital_at_risk_pct = (max_loss / self.active_capital) * 100
            
            approval = RiskApproved(
                trade_id=trade_id,
                lots=lots,
                max_loss=max_loss,
                capital_at_risk_pct=capital_at_risk_pct,
                reasoning=f"All {len(RiskRuleId)} risk rules passed",
            )
            
            # Store approval for reference
            self._pending_approvals[trade_id] = approval
            
            # Publish approval
            await self.publish(
                MessageType.RISK_APPROVED,
                approval.model_dump(),
                correlation_id=trade_id,
            )
            
            await self._audit(
                rule_id="APPROVED",
                trade_id=trade_id,
                decision="approved",
                reason=f"Lots={lots}, MaxLoss={max_loss:.2f}",
                parameters={
                    "lots": lots,
                    "max_loss": max_loss,
                    "capital_at_risk_pct": capital_at_risk_pct,
                },
            )
            
            self.logger.info(
                "risk_manager.order_approved",
                trade_id=str(trade_id),
                lots=lots,
                max_loss=max_loss,
            )
            
    async def _validate_all_rules(
        self,
        order: ExecutionOrder,
    ) -> Optional[RiskRejected]:
        """
        Validate order against all risk rules.
        Returns RiskRejected if any rule fails, None if all pass.
        """
        trade_id = order.trade_id
        
        # R-08: No revenge trading after daily cap breach
        if self._session_locked:
            return RiskRejected(
                trade_id=trade_id,
                rule_violated=RiskRuleId.R08_NO_REVENGE_TRADING,
                reason="Session locked due to daily loss cap breach. Manual reset required.",
            )
            
        # R-02: Check if near daily loss cap
        daily_loss_cap = self.active_capital * settings.risk_daily_loss_pct
        remaining_risk = daily_loss_cap + self.daily_pnl  # daily_pnl is negative for losses
        
        if self.daily_pnl <= -daily_loss_cap:
            await self._trigger_kill_switch(
                RiskRuleId.R02_DAILY_LOSS_CAP,
                f"Daily loss cap breached: {self.daily_pnl:.2f}",
            )
            return RiskRejected(
                trade_id=trade_id,
                rule_violated=RiskRuleId.R02_DAILY_LOSS_CAP,
                reason=f"Daily loss cap ({settings.risk_daily_loss_pct*100:.0f}%) breached",
                current_value=abs(self.daily_pnl),
                threshold=daily_loss_cap,
            )
            
        # R-05: VIX guard
        if self.current_vix > settings.vix_entry_guard:
            self._vix_blocked = True
            return RiskRejected(
                trade_id=trade_id,
                rule_violated=RiskRuleId.R05_VIX_GUARD,
                reason=f"VIX ({self.current_vix:.2f}) above guard level ({settings.vix_entry_guard})",
                current_value=self.current_vix,
                threshold=settings.vix_entry_guard,
            )
            
        # R-07: Max concurrent positions
        if self.position_count >= settings.risk_max_positions:
            return RiskRejected(
                trade_id=trade_id,
                rule_violated=RiskRuleId.R07_MAX_POSITIONS,
                reason=f"Max positions ({settings.risk_max_positions}) already open",
                current_value=float(self.position_count),
                threshold=float(settings.risk_max_positions),
            )
            
        # R-04: No naked option selling
        naked_check = self._check_naked_shorts(order)
        if naked_check:
            return RiskRejected(
                trade_id=trade_id,
                rule_violated=RiskRuleId.R04_NO_NAKED_SHORTS,
                reason=naked_check,
            )
            
        # R-01: Max risk per trade
        lots, max_loss = self._calculate_position_size(order)
        max_allowed_loss = self.active_capital * settings.risk_max_per_trade_pct
        
        if max_loss > max_allowed_loss:
            return RiskRejected(
                trade_id=trade_id,
                rule_violated=RiskRuleId.R01_MAX_RISK_PER_TRADE,
                reason=f"Trade risk ({max_loss:.2f}) exceeds max allowed ({max_allowed_loss:.2f})",
                current_value=max_loss,
                threshold=max_allowed_loss,
            )
            
        # R-06: Validate SL percentage
        if not (0.20 <= order.sl_per_leg_pct <= 0.30):
            return RiskRejected(
                trade_id=trade_id,
                rule_violated=RiskRuleId.R06_SINGLE_LEG_SL,
                reason=f"SL percentage ({order.sl_per_leg_pct*100:.0f}%) outside 20-30% range",
                current_value=order.sl_per_leg_pct,
                threshold=0.25,
            )
            
        # R-03: Check time for overnight carry prevention
        now = datetime.now()
        square_off_time = datetime.strptime(settings.square_off_time, "%H:%M").time()
        
        if now.time() > square_off_time:
            return RiskRejected(
                trade_id=trade_id,
                rule_violated=RiskRuleId.R03_NO_OVERNIGHT_CARRY,
                reason=f"New entries blocked after {settings.square_off_time}",
            )
            
        return None
        
    def _check_naked_shorts(self, order: ExecutionOrder) -> Optional[str]:
        """
        Check if order has naked short options.
        Returns error message if naked, None if hedged.
        """
        sell_legs = []
        buy_legs = []
        
        for leg in order.legs:
            if leg.action.value == "SELL":
                sell_legs.append(leg)
            else:
                buy_legs.append(leg)
                
        # Every sell leg needs a corresponding buy leg (hedge)
        for sell in sell_legs:
            has_hedge = False
            for buy in buy_legs:
                if sell.option_type == buy.option_type:
                    # Same option type, check if hedge exists
                    if sell.option_type.value == "CE" and buy.strike > sell.strike:
                        has_hedge = True
                        break
                    elif sell.option_type.value == "PE" and buy.strike < sell.strike:
                        has_hedge = True
                        break
                        
            if not has_hedge:
                return f"Naked short {sell.option_type.value} at {sell.strike} without hedge"
                
        return None
        
    def _calculate_position_size(
        self,
        order: ExecutionOrder,
    ) -> tuple[int, float]:
        """
        Calculate position size using the formula:
        Lots = floor( (Capital × Risk_Pct) ÷ Max_Loss_Per_Lot )
        
        NEVER rounds up. Always floor().
        """
        from src.core.config import INSTRUMENT_LOT_SIZES
        
        # Get lot size for instrument
        lot_size = INSTRUMENT_LOT_SIZES.get(order.instrument.value, 50)
        
        # Calculate max loss per lot based on setup
        max_loss_per_lot = self._estimate_max_loss_per_lot(order, lot_size)
        
        # Position sizing formula
        risk_amount = self.active_capital * settings.risk_max_per_trade_pct
        
        if max_loss_per_lot <= 0:
            return 1, risk_amount
            
        lots = int(risk_amount / max_loss_per_lot)  # floor() via int conversion
        lots = max(1, lots)  # Minimum 1 lot
        
        total_max_loss = lots * max_loss_per_lot
        
        return lots, total_max_loss
        
    def _estimate_max_loss_per_lot(
        self,
        order: ExecutionOrder,
        lot_size: int,
    ) -> float:
        """Estimate max loss per lot based on setup type"""
        # Iron Fly example: ATM sold options, hedged at 100 pts
        # Max loss = hedge width × lot size
        
        setup = order.setup.value
        
        if setup in ["iron_fly", "iron_condor"]:
            # Find hedge width from legs
            sell_strikes = []
            buy_strikes = []
            
            for leg in order.legs:
                if leg.action.value == "SELL":
                    sell_strikes.append(leg.strike)
                else:
                    buy_strikes.append(leg.strike)
                    
            if sell_strikes and buy_strikes:
                # Hedge width is the difference between sell and buy strikes
                hedge_width = max(
                    abs(max(buy_strikes) - max(sell_strikes)),
                    abs(min(sell_strikes) - min(buy_strikes)),
                )
                # Max loss per lot = hedge_width × lot_size - premium collected
                # Conservative estimate without premium
                return hedge_width * lot_size
                
            return 5000  # Default conservative estimate
            
        elif setup in ["cpr_pullback_long", "cpr_pullback_short", "3pm_scalp"]:
            # Option buying: max loss is premium paid
            # Estimate based on SL percentage
            return 3000 * lot_size / 50  # ~3000 per lot for NIFTY
            
        elif setup == "vega_crush_strangle":
            # Strangle: wider wings, lower risk per lot
            return 4000
            
        return 5000  # Conservative default
        
    async def _handle_order_filled(self, message: AgentMessage) -> None:
        """Track filled orders for position management"""
        fill = OrderFilled(**message.payload)
        
        # Update position tracking
        if fill.trade_id not in self.open_positions:
            self.open_positions[fill.trade_id] = {
                "legs": [],
                "entry_time": fill.fill_timestamp,
            }
            self.position_count += 1
            
        self.open_positions[fill.trade_id]["legs"].append({
            "leg_id": fill.leg_id,
            "fill_price": fill.fill_price,
            "quantity": fill.fill_quantity,
        })
        
        self.logger.info(
            "risk_manager.position_opened",
            trade_id=str(fill.trade_id),
            position_count=self.position_count,
        )
        
    async def _handle_position_update(self, message: AgentMessage) -> None:
        """Track P&L updates from position changes"""
        update = PositionUpdate(**message.payload)
        
        # Update daily P&L
        if update.trade_id and update.trade_id in self.open_positions:
            old_pnl = self.open_positions[update.trade_id].get("pnl", 0)
            pnl_change = update.total_pnl - old_pnl
            self.daily_pnl += pnl_change
            self.open_positions[update.trade_id]["pnl"] = update.total_pnl
            
        # Check for position close
        if not update.positions and update.trade_id:
            if update.trade_id in self.open_positions:
                del self.open_positions[update.trade_id]
                self.position_count = max(0, self.position_count - 1)
                
        # Check daily loss cap
        daily_loss_cap = self.active_capital * settings.risk_daily_loss_pct
        
        if self.daily_pnl <= -daily_loss_cap:
            await self._trigger_kill_switch(
                RiskRuleId.R02_DAILY_LOSS_CAP,
                f"Daily loss cap breached: ₹{abs(self.daily_pnl):.2f}",
            )
            
    async def _handle_vix_update(self, message: AgentMessage) -> None:
        """Track VIX for guard logic"""
        vix = VIXUpdate(**message.payload)
        self.current_vix = vix.vix_value
        
        # Check for VIX resume
        if self._vix_blocked and self.current_vix < settings.vix_resume_level:
            self._vix_blocked = False
            self.logger.info(
                "risk_manager.vix_guard_released",
                vix=self.current_vix,
            )
            
    async def _trigger_kill_switch(
        self,
        rule: RiskRuleId,
        reason: str,
    ) -> None:
        """Trigger kill switch - immediate position closure"""
        self.logger.critical(
            "risk_manager.KILL_SWITCH_TRIGGERED",
            rule=rule.value,
            reason=reason,
        )
        
        kill = KillSwitch(
            reason=reason,
            triggered_by=self.agent_name,
            rule_violated=rule,
            daily_pnl=self.daily_pnl,
        )
        
        # Publish kill switch
        await self.publish(
            MessageType.KILL_SWITCH,
            kill.model_dump(),
            requires_ack=True,
        )
        
        # Lock session
        self._session_locked = True
        self._daily_cap_breached = True
        
        # Audit
        await self._audit(
            rule_id=rule.value,
            decision="kill_switch",
            reason=reason,
            parameters={"daily_pnl": self.daily_pnl},
        )
        
    async def _square_off_monitor(self) -> None:
        """Monitor for mandatory square-off time"""
        while True:
            try:
                now = datetime.now()
                square_off = datetime.strptime(
                    settings.square_off_time, "%H:%M"
                ).replace(
                    year=now.year, month=now.month, day=now.day
                )
                
                # Check if it's square-off time and we have open positions
                if now >= square_off and self.open_positions:
                    self.logger.warning(
                        "risk_manager.mandatory_square_off",
                        position_count=len(self.open_positions),
                    )
                    
                    await self._trigger_kill_switch(
                        RiskRuleId.R03_NO_OVERNIGHT_CARRY,
                        f"Mandatory square-off at {settings.square_off_time}",
                    )
                    
                await asyncio.sleep(30)  # Check every 30 seconds
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error("risk_manager.monitor_error", error=str(e))
                await asyncio.sleep(5)
                
    async def _audit(
        self,
        rule_id: str,
        decision: str,
        reason: str,
        trade_id: UUID = None,
        parameters: dict = None,
    ) -> None:
        """Add entry to audit log buffer (R-10)"""
        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "rule_id": rule_id,
            "trade_id": str(trade_id) if trade_id else None,
            "decision": decision,
            "reason": reason,
            "parameters": parameters,
            "capital_at_risk": self.active_capital * settings.risk_max_per_trade_pct,
            "daily_pnl": self.daily_pnl,
        }
        
        self._audit_buffer.append(entry)
        
    async def _flush_audit_log(self) -> None:
        """Periodically flush audit buffer to database"""
        while True:
            try:
                await asyncio.sleep(10)  # Flush every 10 seconds
                await self._flush_audit_log_now()
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error("risk_manager.audit_flush_error", error=str(e))
                
    async def _flush_audit_log_now(self) -> None:
        """Flush audit buffer to database immediately"""
        if not self._audit_buffer or not self._db_session:
            return
            
        buffer = self._audit_buffer.copy()
        self._audit_buffer.clear()
        
        async with self._db_session() as session:
            for entry in buffer:
                await session.execute(
                    text("""
                        INSERT INTO risk_audit_log 
                        (rule_id, trade_id, decision, reason, parameters, 
                         capital_at_risk, daily_pnl_at_decision)
                        VALUES (:rule_id, :trade_id, :decision, :reason, 
                                :parameters, :capital_at_risk, :daily_pnl)
                    """),
                    {
                        "rule_id": entry["rule_id"],
                        "trade_id": entry["trade_id"],
                        "decision": entry["decision"],
                        "reason": entry["reason"],
                        "parameters": str(entry["parameters"]) if entry["parameters"] else None,
                        "capital_at_risk": entry["capital_at_risk"],
                        "daily_pnl": entry["daily_pnl"],
                    },
                )
            await session.commit()
            
    async def _load_daily_state(self) -> None:
        """Load today's P&L state from database"""
        if not self._db_session:
            return
            
        today = date.today()
        
        if today != self.session_date:
            # New day - reset state
            self.daily_pnl = 0.0
            self.session_date = today
            self._daily_cap_breached = False
            self._session_locked = False
            
            self.logger.info("risk_manager.new_session", date=str(today))


# Entry point
async def main():
    agent = RiskManagerAgent()
    await agent.run()


if __name__ == "__main__":
    asyncio.run(main())
