"""
Trade Journal Agent

Purpose: Record every trade, compute session and historical performance metrics
Subscribes to: ORDER_FILLED, POSITION_UPDATE, DEBATE_LOG
Publishes: JOURNAL_ENTRY, SESSION_REPORT (end of day)
"""
import asyncio
from datetime import datetime, date, time
from typing import Dict, List, Optional
from uuid import UUID

import structlog
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from src.core.config import settings
from src.core.schemas import (
    AgentMessage,
    MessageType,
    JournalEntry,
    SessionReport,
    OrderFilled,
    PositionUpdate,
    DebateLog,
    SetupType,
    MarketRegime,
)
from .base_agent import BaseAgent

logger = structlog.get_logger()


class TradeJournalAgent(BaseAgent):
    """
    Trade Journal Agent for recording trades and computing metrics.
    
    Records:
    - Every trade with full entry/exit details
    - Debate logs for all decisions
    - Session P&L and statistics
    """
    
    def __init__(self):
        super().__init__("trade_journal")
        
        # Database connection
        self._db_engine = None
        self._db_session = None
        
        # In-memory trade tracking
        self._active_trades: Dict[UUID, dict] = {}
        
        # Session metrics
        self._session_date: date = date.today()
        self._session_trades: List[dict] = []
        self._session_pnl: float = 0.0
        
    @property
    def subscribed_message_types(self) -> List[MessageType]:
        return [
            MessageType.ORDER_FILLED,
            MessageType.POSITION_UPDATE,
            MessageType.DEBATE_LOG,
            MessageType.EXECUTION_ORDER,
        ]
        
    async def startup(self) -> None:
        """Initialize database connection"""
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
        
        # Start end-of-day report scheduler
        asyncio.create_task(self._session_report_scheduler())
        
        self.logger.info("trade_journal.started")
        
    async def shutdown(self) -> None:
        """Generate final session report and close database"""
        # Generate session report before shutdown
        await self._generate_session_report()
        
        if self._db_engine:
            await self._db_engine.dispose()
            
    async def handle_message(self, message: AgentMessage) -> None:
        """Route messages to handlers"""
        try:
            if message.msg_type == MessageType.ORDER_FILLED:
                await self._handle_order_filled(message)
            elif message.msg_type == MessageType.POSITION_UPDATE:
                await self._handle_position_update(message)
            elif message.msg_type == MessageType.DEBATE_LOG:
                await self._handle_debate_log(message)
            elif message.msg_type == MessageType.EXECUTION_ORDER:
                await self._handle_execution_order(message)
        except Exception as e:
            self.logger.error("trade_journal.handle_error", error=str(e))
            
    async def _handle_execution_order(self, message: AgentMessage) -> None:
        """Track new trade from execution order"""
        payload = message.payload
        trade_id = UUID(payload.get("trade_id"))
        
        self._active_trades[trade_id] = {
            "trade_id": trade_id,
            "setup_type": payload.get("setup"),
            "instrument": payload.get("instrument"),
            "legs": payload.get("legs", []),
            "entry_time": datetime.utcnow(),
            "fills": [],
            "entry_prices": [],
            "exit_prices": [],
            "gross_pnl": 0.0,
            "brokerage": 0.0,
            "net_pnl": 0.0,
        }
        
    async def _handle_order_filled(self, message: AgentMessage) -> None:
        """Record order fill"""
        fill = OrderFilled(**message.payload)
        trade_id = fill.trade_id
        
        if trade_id not in self._active_trades:
            self._active_trades[trade_id] = {
                "trade_id": trade_id,
                "fills": [],
                "entry_prices": [],
            }
            
        trade = self._active_trades[trade_id]
        trade["fills"].append(fill.model_dump())
        trade["entry_prices"].append({
            "leg_id": fill.leg_id,
            "price": fill.fill_price,
            "quantity": fill.fill_quantity,
        })
        
        # Estimate brokerage (Zerodha: flat ₹20 per executed order)
        trade["brokerage"] = trade.get("brokerage", 0) + 20
        
        self.logger.info(
            "trade_journal.fill_recorded",
            trade_id=str(trade_id),
            leg_id=fill.leg_id,
            fill_price=fill.fill_price,
        )
        
    async def _handle_position_update(self, message: AgentMessage) -> None:
        """Track position updates and detect trade closure"""
        update = PositionUpdate(**message.payload)
        trade_id = update.trade_id
        
        if not trade_id or trade_id not in self._active_trades:
            return
            
        trade = self._active_trades[trade_id]
        
        # Update P&L
        trade["gross_pnl"] = update.total_pnl
        trade["net_pnl"] = update.total_pnl - trade.get("brokerage", 0)
        
        # Check if position is closed
        if not update.positions:
            # Trade closed - finalize record
            await self._finalize_trade(trade_id)
            
    async def _handle_debate_log(self, message: AgentMessage) -> None:
        """Record debate log to database"""
        debate = DebateLog(**message.payload)
        
        async with self._db_session() as session:
            await session.execute(
                text("""
                    INSERT INTO debate_logs 
                    (id, timestamp, trigger_type, market_analyst_signal,
                     strategy_selector_signal, greeks_engine_signal,
                     news_agent_signal, risk_manager_decision,
                     orchestrator_decision, final_outcome, reasoning,
                     execution_order_id)
                    VALUES (:id, :timestamp, :trigger_type, :market_analyst,
                            :strategy_selector, :greeks_engine, :news_agent,
                            :risk_manager, :orchestrator, :outcome, :reasoning,
                            :execution_order_id)
                """),
                {
                    "id": str(debate.debate_id),
                    "timestamp": debate.timestamp,
                    "trigger_type": debate.trigger_type,
                    "market_analyst": str(debate.market_analyst_signal) if debate.market_analyst_signal else None,
                    "strategy_selector": str(debate.strategy_selector_signal) if debate.strategy_selector_signal else None,
                    "greeks_engine": str(debate.greeks_engine_signal) if debate.greeks_engine_signal else None,
                    "news_agent": str(debate.news_agent_signal) if debate.news_agent_signal else None,
                    "risk_manager": str(debate.risk_manager_decision) if debate.risk_manager_decision else None,
                    "orchestrator": str(debate.orchestrator_decision),
                    "outcome": debate.final_outcome,
                    "reasoning": debate.reasoning,
                    "execution_order_id": str(debate.execution_order_id) if debate.execution_order_id else None,
                },
            )
            await session.commit()
            
        self.logger.debug(
            "trade_journal.debate_logged",
            debate_id=str(debate.debate_id),
            outcome=debate.final_outcome,
        )
        
    async def _finalize_trade(self, trade_id: UUID) -> None:
        """Finalize and persist trade record"""
        if trade_id not in self._active_trades:
            return
            
        trade = self._active_trades[trade_id]
        
        # Create journal entry
        entry = JournalEntry(
            trade_id=trade_id,
            session_date=str(self._session_date),
            setup_type=SetupType(trade.get("setup_type", "no_trade")),
            instrument=trade.get("instrument", "NIFTY"),
            regime_at_entry=MarketRegime.CHOPPY,  # Would come from debate log
            legs=trade.get("legs", []),
            entry_time=trade.get("entry_time", datetime.utcnow()),
            exit_time=datetime.utcnow(),
            gross_pnl=trade.get("gross_pnl", 0.0),
            brokerage=trade.get("brokerage", 0.0),
            net_pnl=trade.get("net_pnl", 0.0),
            slippage_pts=0.0,  # Calculate from fill data
            exit_reason=trade.get("exit_reason", "unknown"),
        )
        
        # Persist to database
        await self._persist_trade(entry)
        
        # Update session tracking
        self._session_trades.append(entry.model_dump())
        self._session_pnl += entry.net_pnl
        
        # Publish journal entry
        await self.publish(
            MessageType.JOURNAL_ENTRY,
            entry.model_dump(),
        )
        
        # Cleanup
        del self._active_trades[trade_id]
        
        self.logger.info(
            "trade_journal.trade_finalized",
            trade_id=str(trade_id),
            net_pnl=entry.net_pnl,
            session_pnl=self._session_pnl,
        )
        
    async def _persist_trade(self, entry: JournalEntry) -> None:
        """Persist trade to database"""
        async with self._db_session() as session:
            await session.execute(
                text("""
                    INSERT INTO trades 
                    (trade_id, session_date, setup_type, instrument,
                     regime_at_entry, legs, entry_time, exit_time,
                     gross_pnl, brokerage, net_pnl, slippage_pts, exit_reason)
                    VALUES (:trade_id, :session_date, :setup_type, :instrument,
                            :regime, :legs, :entry_time, :exit_time,
                            :gross_pnl, :brokerage, :net_pnl, :slippage, :exit_reason)
                """),
                {
                    "trade_id": str(entry.trade_id),
                    "session_date": entry.session_date,
                    "setup_type": entry.setup_type.value,
                    "instrument": entry.instrument,
                    "regime": entry.regime_at_entry.value,
                    "legs": str(entry.legs),
                    "entry_time": entry.entry_time,
                    "exit_time": entry.exit_time,
                    "gross_pnl": entry.gross_pnl,
                    "brokerage": entry.brokerage,
                    "net_pnl": entry.net_pnl,
                    "slippage": entry.slippage_pts,
                    "exit_reason": entry.exit_reason,
                },
            )
            await session.commit()
            
    async def _session_report_scheduler(self) -> None:
        """Schedule end-of-day session report"""
        while True:
            try:
                now = datetime.now()
                
                # Generate report at 4:00 PM IST
                report_time = time(16, 0)
                
                if now.time() >= report_time:
                    if now.date() != self._session_date:
                        # New day - reset session
                        await self._generate_session_report()
                        self._session_date = now.date()
                        self._session_trades = []
                        self._session_pnl = 0.0
                        
                await asyncio.sleep(60)  # Check every minute
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error("trade_journal.scheduler_error", error=str(e))
                await asyncio.sleep(60)
                
    async def _generate_session_report(self) -> None:
        """Generate and publish session report"""
        if not self._session_trades:
            return
            
        trades = self._session_trades
        
        # Calculate metrics
        total_trades = len(trades)
        winning_trades = sum(1 for t in trades if t.get("net_pnl", 0) > 0)
        losing_trades = sum(1 for t in trades if t.get("net_pnl", 0) < 0)
        
        gross_pnl = sum(t.get("gross_pnl", 0) for t in trades)
        total_brokerage = sum(t.get("brokerage", 0) for t in trades)
        net_pnl = sum(t.get("net_pnl", 0) for t in trades)
        
        # Win rate
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
        
        # Average win/loss
        wins = [t["net_pnl"] for t in trades if t.get("net_pnl", 0) > 0]
        losses = [t["net_pnl"] for t in trades if t.get("net_pnl", 0) < 0]
        
        avg_win = sum(wins) / len(wins) if wins else 0
        avg_loss = sum(losses) / len(losses) if losses else 0
        
        # Max drawdown (simplified)
        cumulative = 0
        peak = 0
        max_drawdown = 0
        
        for trade in trades:
            cumulative += trade.get("net_pnl", 0)
            peak = max(peak, cumulative)
            drawdown = peak - cumulative
            max_drawdown = max(max_drawdown, drawdown)
            
        # Setup summary
        setups_summary = {}
        for trade in trades:
            setup = trade.get("setup_type", "unknown")
            if setup not in setups_summary:
                setups_summary[setup] = {"count": 0, "pnl": 0}
            setups_summary[setup]["count"] += 1
            setups_summary[setup]["pnl"] += trade.get("net_pnl", 0)
            
        report = SessionReport(
            session_date=str(self._session_date),
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            gross_pnl=gross_pnl,
            total_brokerage=total_brokerage,
            net_pnl=net_pnl,
            max_drawdown=max_drawdown,
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            setups_summary=setups_summary,
            risk_events=[],
        )
        
        # Persist to database
        await self._persist_session_report(report)
        
        # Publish
        await self.publish(
            MessageType.SESSION_REPORT,
            report.model_dump(),
        )
        
        self.logger.info(
            "trade_journal.SESSION_REPORT",
            date=str(self._session_date),
            trades=total_trades,
            net_pnl=net_pnl,
            win_rate=f"{win_rate:.1f}%",
        )
        
    async def _persist_session_report(self, report: SessionReport) -> None:
        """Persist session report to database"""
        async with self._db_session() as session:
            await session.execute(
                text("""
                    INSERT INTO session_reports 
                    (session_date, total_trades, winning_trades, losing_trades,
                     gross_pnl, total_brokerage, net_pnl, max_drawdown,
                     win_rate, avg_win, avg_loss, setups_summary)
                    VALUES (:date, :total, :winning, :losing,
                            :gross, :brokerage, :net, :drawdown,
                            :win_rate, :avg_win, :avg_loss, :setups)
                    ON CONFLICT (session_date) DO UPDATE SET
                        total_trades = EXCLUDED.total_trades,
                        winning_trades = EXCLUDED.winning_trades,
                        net_pnl = EXCLUDED.net_pnl
                """),
                {
                    "date": report.session_date,
                    "total": report.total_trades,
                    "winning": report.winning_trades,
                    "losing": report.losing_trades,
                    "gross": report.gross_pnl,
                    "brokerage": report.total_brokerage,
                    "net": report.net_pnl,
                    "drawdown": report.max_drawdown,
                    "win_rate": report.win_rate,
                    "avg_win": report.avg_win,
                    "avg_loss": report.avg_loss,
                    "setups": str(report.setups_summary),
                },
            )
            await session.commit()


# Entry point
async def main():
    agent = TradeJournalAgent()
    await agent.run()


if __name__ == "__main__":
    asyncio.run(main())
