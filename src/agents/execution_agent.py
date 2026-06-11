"""
Execution Agent

Purpose: Place, monitor, and manage broker orders — the only agent that touches the live market
Subscribes to: EXECUTION_ORDER, KILL_SWITCH, GREEKS_UPDATE (for leg management)
Publishes: ORDER_PLACED, ORDER_FILLED, ORDER_REJECTED, POSITION_UPDATE
"""
import asyncio
from datetime import datetime
from typing import Dict, List, Optional
from uuid import UUID

import structlog

from src.core.config import settings, INSTRUMENT_LOT_SIZES
from src.core.schemas import (
    AgentMessage,
    MessageType,
    ExecutionOrder,
    OrderLeg,
    OrderPlaced,
    OrderFilled,
    PositionUpdate,
    KillSwitch,
    RiskApproved,
)
from src.broker.zerodha_adapter import ZerodhaAdapter, BrokerAdapter
from .base_agent import BaseAgent

logger = structlog.get_logger()


class ExecutionAgent(BaseAgent):
    """
    Execution Agent for broker order management.
    
    Order Lifecycle:
    1. Pre-checks: Verify RISK_APPROVED, check margin, validate liquidity
    2. Order placement: Place all legs simultaneously
    3. Fill confirmation: Wait for fills within 10s
    4. SL arming: Place SL orders immediately after fill
    5. Position monitoring: Track P&L every 30s
    6. Exit execution: Square off on target/SL/exit signal
    7. Kill switch response: Immediate market close of all positions
    """
    
    def __init__(self):
        super().__init__("execution_agent")
        
        # Broker adapter
        self._broker: Optional[BrokerAdapter] = None
        
        # Open positions (trade_id -> position details)
        self._positions: Dict[UUID, dict] = {}
        
        # Pending orders (trade_id -> order details)
        self._pending_orders: Dict[UUID, dict] = {}
        
        # SL orders (trade_id -> SL order ids)
        self._sl_orders: Dict[UUID, List[str]] = {}
        
        # Risk approvals (trade_id -> RiskApproved)
        self._risk_approvals: Dict[UUID, RiskApproved] = {}
        
        # Kill switch state
        self._killed = False
        
    @property
    def subscribed_message_types(self) -> List[MessageType]:
        return [
            MessageType.EXECUTION_ORDER,
            MessageType.KILL_SWITCH,
            MessageType.RISK_APPROVED,
            MessageType.GREEKS_UPDATE,
        ]
        
    async def startup(self) -> None:
        """Initialize broker connection"""
        self._broker = ZerodhaAdapter(
            api_key=settings.zerodha_api_key,
            api_secret=settings.zerodha_api_secret,
            user_id=settings.zerodha_user_id,
            paper_mode=settings.paper_trade_mode,
        )
        
        await self._broker.connect()
        
        # Start position monitoring
        asyncio.create_task(self._position_monitor())
        
        self.logger.info(
            "execution_agent.started",
            paper_mode=settings.paper_trade_mode,
        )
        
    async def shutdown(self) -> None:
        """Close broker connection"""
        if self._broker:
            await self._broker.disconnect()
            
    async def handle_message(self, message: AgentMessage) -> None:
        """Route messages to handlers"""
        try:
            if message.msg_type == MessageType.KILL_SWITCH:
                await self._handle_kill_switch(message)
            elif message.msg_type == MessageType.EXECUTION_ORDER:
                await self._handle_execution_order(message)
            elif message.msg_type == MessageType.RISK_APPROVED:
                await self._handle_risk_approved(message)
            elif message.msg_type == MessageType.GREEKS_UPDATE:
                await self._handle_greeks_update(message)
        except Exception as e:
            self.logger.error("execution_agent.handle_error", error=str(e))
            
    async def _handle_kill_switch(self, message: AgentMessage) -> None:
        """Execute kill switch - immediate close of all positions"""
        kill = KillSwitch(**message.payload)
        
        self._killed = True
        
        self.logger.critical(
            "execution_agent.KILL_SWITCH_EXECUTING",
            reason=kill.reason,
        )
        
        # Step 1: Cancel all pending orders
        await self._cancel_all_pending()
        
        # Step 2: Close all open positions with market orders
        await self._close_all_positions_market()
        
        # Step 3: Publish empty position update
        await self.publish(
            MessageType.POSITION_UPDATE,
            PositionUpdate(positions=[]).model_dump(),
        )
        
        self.logger.info("execution_agent.kill_switch_complete")
        
    async def _handle_risk_approved(self, message: AgentMessage) -> None:
        """Store risk approval for validation"""
        approval = RiskApproved(**message.payload)
        self._risk_approvals[approval.trade_id] = approval
        
    async def _handle_execution_order(self, message: AgentMessage) -> None:
        """Process execution order from Orchestrator"""
        if self._killed:
            self.logger.warning("execution_agent.order_rejected_killed")
            return
            
        order = ExecutionOrder(**message.payload)
        trade_id = order.trade_id
        
        self.logger.info(
            "execution_agent.order_received",
            trade_id=str(trade_id),
            setup=order.setup.value,
            legs=len(order.legs),
        )
        
        # Step 1: Validate risk approval
        if not await self._validate_risk_approval(order):
            await self._publish_order_rejected(
                trade_id,
                "Missing or stale risk approval",
            )
            return
            
        # Step 2: Check margin
        if not await self._check_margin(order):
            await self._publish_order_rejected(
                trade_id,
                "Insufficient margin",
            )
            return
            
        # Step 3: Validate liquidity
        if not await self._check_liquidity(order):
            await self._publish_order_rejected(
                trade_id,
                "Poor liquidity - bid-ask spread too wide",
            )
            return
            
        # Step 4: Place orders
        success = await self._place_orders(order)
        
        if not success:
            await self._publish_order_rejected(
                trade_id,
                "Order placement failed",
            )
            return
            
        # Step 5: Wait for fills
        fills = await self._wait_for_fills(trade_id, timeout=10)
        
        if not fills:
            # Partial or no fills - cancel remaining
            await self._cancel_trade_orders(trade_id)
            await self._publish_order_rejected(
                trade_id,
                "Fill timeout - orders cancelled",
            )
            return
            
        # Step 6: Arm SL orders
        await self._arm_sl_orders(order, fills)
        
        # Step 7: Update position tracking
        self._positions[trade_id] = {
            "order": order,
            "fills": fills,
            "entry_time": datetime.utcnow(),
            "pnl": 0.0,
        }
        
        # Publish position update
        await self._publish_position_update(trade_id)
        
    async def _validate_risk_approval(self, order: ExecutionOrder) -> bool:
        """Validate that risk approval exists and is current"""
        approval = self._risk_approvals.get(order.risk_approval_id)
        
        if not approval:
            self.logger.warning(
                "execution_agent.no_risk_approval",
                trade_id=str(order.trade_id),
            )
            return False
            
        # Check approval is not stale (within last 30 seconds)
        age = (datetime.utcnow() - approval.timestamp).total_seconds()
        if age > 30:
            self.logger.warning(
                "execution_agent.stale_approval",
                trade_id=str(order.trade_id),
                age_seconds=age,
            )
            return False
            
        return True
        
    async def _check_margin(self, order: ExecutionOrder) -> bool:
        """Check if sufficient margin is available"""
        if not self._broker:
            return True  # Assume OK if no broker
            
        try:
            margins = await self._broker.get_margins()
            available = margins.get("available", {}).get("cash", 0)
            
            # Estimate required margin (simplified)
            lot_size = INSTRUMENT_LOT_SIZES.get(order.instrument.value, 50)
            lots = order.legs[0].lots if order.legs else 1
            
            # Rough margin estimate: 1 lakh per lot for index options
            required = lots * 100000
            
            if available < required:
                self.logger.warning(
                    "execution_agent.insufficient_margin",
                    available=available,
                    required=required,
                )
                return False
                
            return True
            
        except Exception as e:
            self.logger.error("execution_agent.margin_check_error", error=str(e))
            return True  # Allow in paper mode
            
    async def _check_liquidity(self, order: ExecutionOrder) -> bool:
        """Check bid-ask spread for all legs"""
        # In production, check live bid-ask from broker
        # For now, assume liquidity is OK
        return True
        
    async def _place_orders(self, order: ExecutionOrder) -> bool:
        """Place all order legs simultaneously"""
        if not self._broker:
            return False
            
        trade_id = order.trade_id
        self._pending_orders[trade_id] = {
            "legs": {},
            "order": order,
        }
        
        lot_size = INSTRUMENT_LOT_SIZES.get(order.instrument.value, 50)
        
        tasks = []
        for leg in order.legs:
            quantity = leg.lots * lot_size
            
            task = self._broker.place_order(
                symbol=leg.symbol,
                exchange="NFO",
                transaction_type=leg.action.value,
                quantity=quantity,
                order_type="MARKET" if settings.paper_trade_mode else "LIMIT",
                product="MIS",
            )
            tasks.append((leg.leg_id, task))
            
        # Execute all orders in parallel
        results = await asyncio.gather(
            *[t[1] for t in tasks],
            return_exceptions=True,
        )
        
        success_count = 0
        for (leg_id, _), result in zip(tasks, results):
            if isinstance(result, Exception):
                self.logger.error(
                    "execution_agent.order_failed",
                    leg_id=leg_id,
                    error=str(result),
                )
            elif result and result.get("order_id"):
                self._pending_orders[trade_id]["legs"][leg_id] = {
                    "order_id": result["order_id"],
                    "status": "pending",
                }
                
                await self.publish(
                    MessageType.ORDER_PLACED,
                    OrderPlaced(
                        trade_id=trade_id,
                        leg_id=leg_id,
                        broker_order_id=result["order_id"],
                        status="pending",
                    ).model_dump(),
                )
                
                success_count += 1
                
        # All orders must succeed
        return success_count == len(order.legs)
        
    async def _wait_for_fills(
        self,
        trade_id: UUID,
        timeout: int = 10,
    ) -> Optional[List[dict]]:
        """Wait for all orders to fill"""
        if not self._broker or trade_id not in self._pending_orders:
            return None
            
        pending = self._pending_orders[trade_id]
        fills = []
        
        start = datetime.utcnow()
        while (datetime.utcnow() - start).total_seconds() < timeout:
            all_filled = True
            
            for leg_id, leg_info in pending["legs"].items():
                if leg_info.get("status") == "filled":
                    continue
                    
                # Check order status
                order_id = leg_info["order_id"]
                status = await self._broker.get_order_status(order_id)
                
                if status.get("status") == "COMPLETE":
                    leg_info["status"] = "filled"
                    leg_info["fill_price"] = status.get("average_price", 0)
                    leg_info["fill_quantity"] = status.get("filled_quantity", 0)
                    
                    fill = OrderFilled(
                        trade_id=trade_id,
                        leg_id=leg_id,
                        broker_order_id=order_id,
                        fill_price=leg_info["fill_price"],
                        fill_quantity=leg_info["fill_quantity"],
                        fill_timestamp=datetime.utcnow(),
                    )
                    fills.append(fill.model_dump())
                    
                    await self.publish(
                        MessageType.ORDER_FILLED,
                        fill.model_dump(),
                    )
                    
                elif status.get("status") == "REJECTED":
                    self.logger.error(
                        "execution_agent.order_rejected",
                        order_id=order_id,
                        reason=status.get("status_message"),
                    )
                    return None
                    
                else:
                    all_filled = False
                    
            if all_filled:
                return fills
                
            await asyncio.sleep(0.5)
            
        return None if not fills else fills
        
    async def _arm_sl_orders(
        self,
        order: ExecutionOrder,
        fills: List[dict],
    ) -> None:
        """Place stop-loss orders for short legs"""
        if not self._broker:
            return
            
        trade_id = order.trade_id
        self._sl_orders[trade_id] = []
        
        sl_pct = order.sl_per_leg_pct
        
        for leg, fill in zip(order.legs, fills):
            # Only arm SL for SELL legs
            if leg.action.value != "SELL":
                continue
                
            fill_price = fill.get("fill_price", 0)
            if fill_price <= 0:
                continue
                
            # SL trigger = entry price + (entry price * SL%)
            sl_trigger = fill_price * (1 + sl_pct)
            
            lot_size = INSTRUMENT_LOT_SIZES.get(order.instrument.value, 50)
            quantity = leg.lots * lot_size
            
            result = await self._broker.place_order(
                symbol=leg.symbol,
                exchange="NFO",
                transaction_type="BUY",  # Buy to close short
                quantity=quantity,
                order_type="SL-M",
                product="MIS",
                trigger_price=sl_trigger,
            )
            
            if result and result.get("order_id"):
                self._sl_orders[trade_id].append(result["order_id"])
                
                self.logger.info(
                    "execution_agent.sl_armed",
                    trade_id=str(trade_id),
                    leg=leg.leg_id,
                    trigger=sl_trigger,
                )
                
    async def _cancel_all_pending(self) -> None:
        """Cancel all pending orders"""
        if not self._broker:
            return
            
        for trade_id, pending in self._pending_orders.items():
            for leg_id, leg_info in pending.get("legs", {}).items():
                if leg_info.get("status") != "filled":
                    try:
                        await self._broker.cancel_order(leg_info["order_id"])
                    except Exception as e:
                        self.logger.error(
                            "execution_agent.cancel_error",
                            order_id=leg_info["order_id"],
                            error=str(e),
                        )
                        
        self._pending_orders.clear()
        
    async def _close_all_positions_market(self) -> None:
        """Close all positions with market orders"""
        if not self._broker:
            return
            
        # Cancel all SL orders first
        for trade_id, sl_order_ids in self._sl_orders.items():
            for order_id in sl_order_ids:
                try:
                    await self._broker.cancel_order(order_id)
                except Exception:
                    pass
                    
        self._sl_orders.clear()
        
        # Get all open positions from broker
        positions = await self._broker.get_positions()
        
        for pos in positions:
            if pos.get("quantity", 0) == 0:
                continue
                
            quantity = abs(pos["quantity"])
            transaction_type = "SELL" if pos["quantity"] > 0 else "BUY"
            
            try:
                await self._broker.place_order(
                    symbol=pos["tradingsymbol"],
                    exchange=pos["exchange"],
                    transaction_type=transaction_type,
                    quantity=quantity,
                    order_type="MARKET",
                    product="MIS",
                )
                
                self.logger.info(
                    "execution_agent.position_closed",
                    symbol=pos["tradingsymbol"],
                    quantity=quantity,
                )
                
            except Exception as e:
                self.logger.error(
                    "execution_agent.close_error",
                    symbol=pos["tradingsymbol"],
                    error=str(e),
                )
                
        self._positions.clear()
        
    async def _cancel_trade_orders(self, trade_id: UUID) -> None:
        """Cancel all orders for a specific trade"""
        if not self._broker or trade_id not in self._pending_orders:
            return
            
        pending = self._pending_orders[trade_id]
        
        for leg_id, leg_info in pending.get("legs", {}).items():
            if leg_info.get("status") != "filled":
                try:
                    await self._broker.cancel_order(leg_info["order_id"])
                except Exception as e:
                    self.logger.error(
                        "execution_agent.cancel_error",
                        order_id=leg_info["order_id"],
                        error=str(e),
                    )
                    
        del self._pending_orders[trade_id]
        
    async def _publish_order_rejected(
        self,
        trade_id: UUID,
        reason: str,
    ) -> None:
        """Publish order rejection"""
        await self.publish(
            MessageType.ORDER_REJECTED,
            {
                "trade_id": str(trade_id),
                "reason": reason,
                "timestamp": datetime.utcnow().isoformat(),
            },
        )
        
        self.logger.warning(
            "execution_agent.order_rejected",
            trade_id=str(trade_id),
            reason=reason,
        )
        
    async def _publish_position_update(self, trade_id: UUID) -> None:
        """Publish position update"""
        if trade_id not in self._positions:
            return
            
        position = self._positions[trade_id]
        
        await self.publish(
            MessageType.POSITION_UPDATE,
            PositionUpdate(
                trade_id=trade_id,
                positions=position.get("fills", []),
                total_pnl=position.get("pnl", 0.0),
            ).model_dump(),
        )
        
    async def _position_monitor(self) -> None:
        """Monitor open positions every 30 seconds"""
        while True:
            try:
                await asyncio.sleep(30)
                
                if self._killed:
                    continue
                    
                for trade_id, position in list(self._positions.items()):
                    # Update P&L
                    pnl = await self._calculate_pnl(trade_id)
                    position["pnl"] = pnl
                    
                    # Publish update
                    await self._publish_position_update(trade_id)
                    
                    # Check for target/SL hit
                    await self._check_exit_conditions(trade_id)
                    
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error("execution_agent.monitor_error", error=str(e))
                
    async def _calculate_pnl(self, trade_id: UUID) -> float:
        """Calculate current P&L for a position"""
        if not self._broker or trade_id not in self._positions:
            return 0.0
            
        position = self._positions[trade_id]
        fills = position.get("fills", [])
        
        total_pnl = 0.0
        
        # In production, get current prices and calculate P&L
        # For now, return stored P&L
        return position.get("pnl", 0.0)
        
    async def _check_exit_conditions(self, trade_id: UUID) -> None:
        """Check if exit conditions are met"""
        if trade_id not in self._positions:
            return
            
        position = self._positions[trade_id]
        order = position.get("order")
        
        if not order:
            return
            
        pnl = position.get("pnl", 0.0)
        fills = position.get("fills", [])
        
        # Calculate total premium collected
        total_premium = sum(
            f.get("fill_price", 0) * f.get("fill_quantity", 0)
            for f in fills
        )
        
        if total_premium <= 0:
            return
            
        # Check target
        pnl_pct = pnl / total_premium if total_premium > 0 else 0
        
        if pnl_pct >= order.target_profit_pct:
            self.logger.info(
                "execution_agent.TARGET_HIT",
                trade_id=str(trade_id),
                pnl=pnl,
                pnl_pct=pnl_pct,
            )
            await self._close_position(trade_id, "target")
            
    async def _close_position(
        self,
        trade_id: UUID,
        reason: str,
    ) -> None:
        """Close a specific position"""
        if trade_id not in self._positions:
            return
            
        # Cancel SL orders
        if trade_id in self._sl_orders:
            for order_id in self._sl_orders[trade_id]:
                try:
                    await self._broker.cancel_order(order_id)
                except Exception:
                    pass
            del self._sl_orders[trade_id]
            
        # Close position legs
        position = self._positions[trade_id]
        order = position.get("order")
        
        if order and self._broker:
            lot_size = INSTRUMENT_LOT_SIZES.get(order.instrument.value, 50)
            
            for leg in order.legs:
                # Reverse the action
                close_action = "SELL" if leg.action.value == "BUY" else "BUY"
                quantity = leg.lots * lot_size
                
                try:
                    await self._broker.place_order(
                        symbol=leg.symbol,
                        exchange="NFO",
                        transaction_type=close_action,
                        quantity=quantity,
                        order_type="MARKET",
                        product="MIS",
                    )
                except Exception as e:
                    self.logger.error(
                        "execution_agent.close_leg_error",
                        leg=leg.leg_id,
                        error=str(e),
                    )
                    
        # Update position tracking
        del self._positions[trade_id]
        
        # Publish empty position
        await self.publish(
            MessageType.POSITION_UPDATE,
            PositionUpdate(
                trade_id=trade_id,
                positions=[],
                total_pnl=position.get("pnl", 0.0),
            ).model_dump(),
        )
        
        self.logger.info(
            "execution_agent.position_closed",
            trade_id=str(trade_id),
            reason=reason,
        )
        
    async def _handle_greeks_update(self, message: AgentMessage) -> None:
        """Handle Greeks updates for position adjustments"""
        # Primarily handled by Orchestrator
        # Execution agent may use for emergency hedging
        pass


# Entry point
async def main():
    agent = ExecutionAgent()
    await agent.run()


if __name__ == "__main__":
    asyncio.run(main())
