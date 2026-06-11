"""
Telegram Alert System

Sends alerts for:
- Kill switch activations
- Large fills
- Daily session summaries
- Risk rule violations
"""
import asyncio
from datetime import datetime
from typing import Optional

import httpx
import structlog

from src.core.config import settings

logger = structlog.get_logger()


class TelegramAlerter:
    """Telegram bot for trading alerts"""
    
    def __init__(
        self,
        bot_token: str = None,
        chat_id: str = None,
    ):
        self.bot_token = bot_token or settings.telegram_bot_token
        self.chat_id = chat_id or settings.telegram_chat_id
        self._client: Optional[httpx.AsyncClient] = None
        
    async def connect(self) -> None:
        """Initialize HTTP client"""
        if not self.bot_token or not self.chat_id:
            logger.warning("telegram.not_configured")
            return
            
        self._client = httpx.AsyncClient(timeout=30.0)
        
        # Test connection
        try:
            response = await self._client.get(
                f"https://api.telegram.org/bot{self.bot_token}/getMe"
            )
            if response.status_code == 200:
                bot_info = response.json()
                logger.info(
                    "telegram.connected",
                    bot_name=bot_info.get("result", {}).get("username"),
                )
        except Exception as e:
            logger.error("telegram.connect_error", error=str(e))
            
    async def disconnect(self) -> None:
        """Close HTTP client"""
        if self._client:
            await self._client.aclose()
            
    async def send_message(
        self,
        message: str,
        parse_mode: str = "HTML",
    ) -> bool:
        """Send a message to the configured chat"""
        if not self._client or not self.bot_token:
            return False
            
        try:
            response = await self._client.post(
                f"https://api.telegram.org/bot{self.bot_token}/sendMessage",
                json={
                    "chat_id": self.chat_id,
                    "text": message,
                    "parse_mode": parse_mode,
                },
            )
            
            if response.status_code == 200:
                logger.debug("telegram.message_sent")
                return True
            else:
                logger.error(
                    "telegram.send_failed",
                    status=response.status_code,
                )
                return False
                
        except Exception as e:
            logger.error("telegram.send_error", error=str(e))
            return False
            
    async def alert_kill_switch(
        self,
        reason: str,
        daily_pnl: float = None,
    ) -> bool:
        """Send kill switch alert"""
        message = (
            "🚨 <b>KILL SWITCH ACTIVATED</b> 🚨\n\n"
            f"<b>Reason:</b> {reason}\n"
            f"<b>Time:</b> {datetime.now().strftime('%H:%M:%S IST')}\n"
        )
        
        if daily_pnl is not None:
            message += f"<b>Daily P&L:</b> ₹{daily_pnl:,.2f}\n"
            
        message += "\n⚠️ All positions are being closed"
        
        return await self.send_message(message)
        
    async def alert_trade_filled(
        self,
        trade_id: str,
        setup: str,
        instrument: str,
        lots: int,
        direction: str,
    ) -> bool:
        """Send trade fill alert"""
        emoji = "🟢" if direction == "ENTRY" else "🔴"
        
        message = (
            f"{emoji} <b>Trade {direction}</b>\n\n"
            f"<b>Trade ID:</b> {trade_id[:8]}...\n"
            f"<b>Setup:</b> {setup}\n"
            f"<b>Instrument:</b> {instrument}\n"
            f"<b>Lots:</b> {lots}\n"
            f"<b>Time:</b> {datetime.now().strftime('%H:%M:%S IST')}"
        )
        
        return await self.send_message(message)
        
    async def alert_risk_violation(
        self,
        rule_id: str,
        reason: str,
    ) -> bool:
        """Send risk violation alert"""
        message = (
            "⚠️ <b>Risk Rule Violation</b>\n\n"
            f"<b>Rule:</b> {rule_id}\n"
            f"<b>Reason:</b> {reason}\n"
            f"<b>Time:</b> {datetime.now().strftime('%H:%M:%S IST')}"
        )
        
        return await self.send_message(message)
        
    async def alert_session_summary(
        self,
        session_date: str,
        total_trades: int,
        winning_trades: int,
        net_pnl: float,
        win_rate: float,
    ) -> bool:
        """Send end-of-day session summary"""
        pnl_emoji = "📈" if net_pnl >= 0 else "📉"
        
        message = (
            f"📊 <b>Session Summary - {session_date}</b>\n\n"
            f"<b>Total Trades:</b> {total_trades}\n"
            f"<b>Winners:</b> {winning_trades}\n"
            f"<b>Win Rate:</b> {win_rate:.1f}%\n"
            f"{pnl_emoji} <b>Net P&L:</b> ₹{net_pnl:,.2f}"
        )
        
        return await self.send_message(message)
        
    async def alert_system_startup(
        self,
        paper_mode: bool = True,
    ) -> bool:
        """Send system startup alert"""
        mode = "📝 Paper Trading" if paper_mode else "💰 LIVE TRADING"
        
        message = (
            "🟢 <b>System Started</b>\n\n"
            f"<b>Mode:</b> {mode}\n"
            f"<b>Date:</b> {datetime.now().strftime('%Y-%m-%d')}\n"
            f"<b>Time:</b> {datetime.now().strftime('%H:%M:%S IST')}"
        )
        
        return await self.send_message(message)
        
    async def alert_event_day(
        self,
        event_type: str,
        event_name: str,
        severity: str,
    ) -> bool:
        """Send event day alert"""
        severity_emoji = {
            "high": "🔴",
            "medium": "🟡",
            "low": "🟢",
        }.get(severity, "⚪")
        
        message = (
            f"📅 <b>Event Day Alert</b> {severity_emoji}\n\n"
            f"<b>Event:</b> {event_name}\n"
            f"<b>Type:</b> {event_type}\n"
            f"<b>Severity:</b> {severity.upper()}\n"
            f"<b>Date:</b> {datetime.now().strftime('%Y-%m-%d')}"
        )
        
        return await self.send_message(message)


# Global alerter instance
_alerter: Optional[TelegramAlerter] = None


async def get_alerter() -> TelegramAlerter:
    """Get or create global alerter instance"""
    global _alerter
    
    if _alerter is None:
        _alerter = TelegramAlerter()
        await _alerter.connect()
        
    return _alerter


async def send_alert(message: str) -> bool:
    """Convenience function to send an alert"""
    alerter = await get_alerter()
    return await alerter.send_message(message)
