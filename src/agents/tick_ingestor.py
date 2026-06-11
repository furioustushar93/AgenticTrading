"""
Tick Ingestor Agent

Purpose: WebSocket feed handler, tick normalization
Subscribes to: External broker WebSocket (Zerodha KiteTicker)
Publishes: TICK_UPDATE, OI_SNAPSHOT, VIX_UPDATE
"""
import asyncio
from datetime import datetime
from typing import Dict, List, Optional, Set

import structlog

from src.core.config import settings, INSTRUMENT_LOT_SIZES
from src.core.schemas import (
    AgentMessage,
    MessageType,
    TickUpdate,
    OISnapshot,
    VIXUpdate,
    Instrument,
)
from .base_agent import BaseAgent

logger = structlog.get_logger()


class TickIngestorAgent(BaseAgent):
    """
    Tick Ingestor for real-time market data.
    
    Connects to Zerodha KiteTicker WebSocket and publishes:
    - TICK_UPDATE: Real-time LTP updates
    - OI_SNAPSHOT: Option chain OI data (1-min poll)
    - VIX_UPDATE: India VIX updates
    """
    
    def __init__(self):
        super().__init__("tick_ingestor")
        
        # Subscribed instruments
        self._subscriptions: Set[int] = set()
        
        # Token to symbol mapping
        self._token_map: Dict[int, str] = {}
        
        # KiteTicker instance
        self._ticker = None
        
        # Last VIX value for change calculation
        self._last_vix: Optional[float] = None
        self._vix_1hr_history: List[float] = []
        
        # OI poll interval
        self._oi_poll_interval = 60  # seconds
        
    @property
    def subscribed_message_types(self) -> List[MessageType]:
        return []  # Tick ingestor doesn't subscribe to internal messages
        
    async def startup(self) -> None:
        """Initialize ticker connection and subscriptions"""
        if settings.paper_trade_mode:
            self.logger.info("tick_ingestor.paper_mode")
            # Start simulated tick generation
            asyncio.create_task(self._simulate_ticks())
            asyncio.create_task(self._simulate_vix())
        else:
            # Connect to Zerodha KiteTicker
            await self._connect_ticker()
            
        # Start OI polling
        asyncio.create_task(self._poll_oi_chain())
        
    async def shutdown(self) -> None:
        """Disconnect ticker"""
        if self._ticker:
            self._ticker.close()
            
    async def handle_message(self, message: AgentMessage) -> None:
        """Tick ingestor doesn't handle internal messages"""
        pass
        
    async def _connect_ticker(self) -> None:
        """Connect to Zerodha KiteTicker WebSocket"""
        try:
            from kiteconnect import KiteTicker
            
            self._ticker = KiteTicker(
                api_key=settings.zerodha_api_key,
                access_token="",  # Need to get from login flow
            )
            
            # Set callbacks
            self._ticker.on_ticks = self._on_ticks
            self._ticker.on_connect = self._on_connect
            self._ticker.on_close = self._on_close
            self._ticker.on_error = self._on_error
            
            # Connect in background thread
            self._ticker.connect(threaded=True)
            
            self.logger.info("tick_ingestor.connecting")
            
        except ImportError:
            self.logger.warning("tick_ingestor.kiteconnect_not_installed")
            asyncio.create_task(self._simulate_ticks())
        except Exception as e:
            self.logger.error("tick_ingestor.connect_error", error=str(e))
            
    def _on_connect(self, ws, response) -> None:
        """Callback on WebSocket connect"""
        self.logger.info("tick_ingestor.connected")
        
        # Subscribe to instruments
        tokens = self._get_subscription_tokens()
        if tokens:
            self._ticker.subscribe(tokens)
            self._ticker.set_mode(self._ticker.MODE_FULL, tokens)
            
    def _on_close(self, ws, code, reason) -> None:
        """Callback on WebSocket close"""
        self.logger.warning(
            "tick_ingestor.disconnected",
            code=code,
            reason=reason,
        )
        
    def _on_error(self, ws, code, reason) -> None:
        """Callback on WebSocket error"""
        self.logger.error(
            "tick_ingestor.error",
            code=code,
            reason=reason,
        )
        
    def _on_ticks(self, ws, ticks) -> None:
        """Callback on receiving ticks"""
        for tick in ticks:
            asyncio.create_task(self._process_tick(tick))
            
    async def _process_tick(self, tick: dict) -> None:
        """Process and publish a tick"""
        token = tick.get("instrument_token")
        symbol = self._token_map.get(token, str(token))
        
        # Check if this is VIX
        if "VIX" in symbol or token == 264969:  # India VIX token
            await self._process_vix_tick(tick)
            return
            
        tick_update = TickUpdate(
            symbol=symbol,
            ltp=tick.get("last_price", 0),
            volume=tick.get("volume", 0),
            oi=tick.get("oi", 0),
            bid=tick.get("depth", {}).get("buy", [{}])[0].get("price", 0),
            ask=tick.get("depth", {}).get("sell", [{}])[0].get("price", 0),
            bid_qty=tick.get("depth", {}).get("buy", [{}])[0].get("quantity", 0),
            ask_qty=tick.get("depth", {}).get("sell", [{}])[0].get("quantity", 0),
        )
        
        await self.publish(
            MessageType.TICK_UPDATE,
            tick_update.model_dump(),
        )
        
    async def _process_vix_tick(self, tick: dict) -> None:
        """Process VIX tick"""
        vix_value = tick.get("last_price", 0)
        
        # Calculate changes
        change_1hr = None
        if self._vix_1hr_history:
            change_1hr = vix_value - self._vix_1hr_history[0]
            
        change_1day = None
        if self._last_vix:
            change_1day = vix_value - self._last_vix
            
        vix_update = VIXUpdate(
            vix_value=vix_value,
            change_1hr=change_1hr,
            change_1day=change_1day,
        )
        
        await self.publish(
            MessageType.VIX_UPDATE,
            vix_update.model_dump(),
        )
        
        # Update history
        self._vix_1hr_history.append(vix_value)
        if len(self._vix_1hr_history) > 120:  # 1 hour at 30s intervals
            self._vix_1hr_history.pop(0)
            
    def _get_subscription_tokens(self) -> List[int]:
        """Get list of instrument tokens to subscribe"""
        # In production, fetch from broker API
        # For now, return common index tokens
        tokens = [
            256265,   # NIFTY 50
            260105,   # NIFTY BANK
            264969,   # INDIA VIX
        ]
        
        self._token_map = {
            256265: "NIFTY",
            260105: "BANKNIFTY",
            264969: "INDIAVIX",
        }
        
        return tokens
        
    async def _poll_oi_chain(self) -> None:
        """Poll OI chain data at regular intervals"""
        while True:
            try:
                for instrument in [Instrument.NIFTY, Instrument.BANKNIFTY]:
                    oi_data = await self._fetch_oi_chain(instrument)
                    
                    for snapshot in oi_data:
                        await self.publish(
                            MessageType.OI_SNAPSHOT,
                            snapshot.model_dump(),
                        )
                        
                await asyncio.sleep(self._oi_poll_interval)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error("tick_ingestor.oi_poll_error", error=str(e))
                await asyncio.sleep(10)
                
    async def _fetch_oi_chain(self, instrument: Instrument) -> List[OISnapshot]:
        """Fetch OI chain from NSE or broker"""
        # In production, fetch from NSE or broker API
        # For now, return simulated data
        
        import random
        
        # Simulate ATM strikes around current price
        if instrument == Instrument.NIFTY:
            base_strike = 24000
            strike_interval = 50
        else:
            base_strike = 52000
            strike_interval = 100
            
        snapshots = []
        
        for i in range(-5, 6):
            strike = base_strike + (i * strike_interval)
            
            snapshot = OISnapshot(
                symbol=instrument.value,
                expiry="current_week",
                strike=strike,
                ce_oi=random.randint(100000, 500000),
                pe_oi=random.randint(100000, 500000),
                ce_ltp=max(1, 200 - (i * 20) + random.uniform(-5, 5)),
                pe_ltp=max(1, 200 + (i * 20) + random.uniform(-5, 5)),
                ce_iv=15 + random.uniform(-2, 2),
                pe_iv=16 + random.uniform(-2, 2),
            )
            
            snapshots.append(snapshot)
            
        return snapshots
        
    async def _simulate_ticks(self) -> None:
        """Simulate tick data for paper trading"""
        import random
        
        # Simulated base prices
        prices = {
            "NIFTY": 24000 + random.uniform(-100, 100),
            "BANKNIFTY": 52000 + random.uniform(-200, 200),
            "FINNIFTY": 23500 + random.uniform(-100, 100),
        }
        
        while True:
            try:
                for symbol, price in prices.items():
                    # Random walk
                    price += random.uniform(-5, 5)
                    prices[symbol] = price
                    
                    tick = TickUpdate(
                        symbol=symbol,
                        ltp=round(price, 2),
                        volume=random.randint(1000, 10000),
                        bid=round(price - 0.5, 2),
                        ask=round(price + 0.5, 2),
                    )
                    
                    await self.publish(
                        MessageType.TICK_UPDATE,
                        tick.model_dump(),
                    )
                    
                await asyncio.sleep(1)  # 1 tick per second
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error("tick_ingestor.simulate_error", error=str(e))
                await asyncio.sleep(1)
                
    async def _simulate_vix(self) -> None:
        """Simulate VIX data"""
        import random
        
        vix = 15.0 + random.uniform(-2, 2)
        
        while True:
            try:
                # Random walk with mean reversion
                vix += random.uniform(-0.2, 0.2)
                vix = max(10, min(30, vix))  # Bound between 10-30
                
                # Calculate changes
                change_1hr = None
                if self._vix_1hr_history:
                    change_1hr = vix - self._vix_1hr_history[0]
                    
                vix_update = VIXUpdate(
                    vix_value=round(vix, 2),
                    change_1hr=round(change_1hr, 2) if change_1hr else None,
                )
                
                await self.publish(
                    MessageType.VIX_UPDATE,
                    vix_update.model_dump(),
                )
                
                # Update history
                self._vix_1hr_history.append(vix)
                if len(self._vix_1hr_history) > 120:
                    self._vix_1hr_history.pop(0)
                    
                await asyncio.sleep(10)  # VIX update every 10 seconds
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error("tick_ingestor.vix_simulate_error", error=str(e))
                await asyncio.sleep(5)


# Entry point
async def main():
    agent = TickIngestorAgent()
    await agent.run()


if __name__ == "__main__":
    asyncio.run(main())
