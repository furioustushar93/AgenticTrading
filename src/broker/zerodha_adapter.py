"""
Zerodha Kite Connect Broker Adapter

Provides a unified interface for broker operations, allowing easy
swapping of brokers without changing agent logic.
"""
import asyncio
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Dict, List, Optional, Any
import random
import string

import structlog

logger = structlog.get_logger()


class BrokerAdapter(ABC):
    """Abstract base class for broker adapters"""
    
    @abstractmethod
    async def connect(self) -> None:
        """Establish connection to broker"""
        pass
        
    @abstractmethod
    async def disconnect(self) -> None:
        """Close connection to broker"""
        pass
        
    @abstractmethod
    async def place_order(
        self,
        symbol: str,
        exchange: str,
        transaction_type: str,
        quantity: int,
        order_type: str,
        product: str,
        trigger_price: float = 0.0,
        price: float = 0.0,
    ) -> dict:
        """Place an order"""
        pass
        
    @abstractmethod
    async def cancel_order(self, order_id: str) -> dict:
        """Cancel an order"""
        pass
        
    @abstractmethod
    async def get_order_status(self, order_id: str) -> dict:
        """Get order status"""
        pass
        
    @abstractmethod
    async def get_positions(self) -> List[dict]:
        """Get all open positions"""
        pass
        
    @abstractmethod
    async def get_margins(self) -> dict:
        """Get account margins"""
        pass


class ZerodhaAdapter(BrokerAdapter):
    """
    Zerodha Kite Connect implementation of BrokerAdapter.
    
    Supports both live and paper trading modes.
    """
    
    def __init__(
        self,
        api_key: str,
        api_secret: str,
        user_id: str,
        paper_mode: bool = True,
    ):
        self.api_key = api_key
        self.api_secret = api_secret
        self.user_id = user_id
        self.paper_mode = paper_mode
        
        self._kite = None
        self._connected = False
        
        # Paper trading state
        self._paper_orders: Dict[str, dict] = {}
        self._paper_positions: Dict[str, dict] = {}
        self._paper_margin = 500000.0  # 5 lakh starting capital
        
        self.logger = structlog.get_logger().bind(broker="zerodha")
        
    async def connect(self) -> None:
        """Connect to Zerodha Kite"""
        if self.paper_mode:
            self.logger.info("zerodha.paper_mode_connected")
            self._connected = True
            return
            
        try:
            from kiteconnect import KiteConnect
            
            self._kite = KiteConnect(api_key=self.api_key)
            
            # Note: In production, you need to implement the login flow
            # to get access_token. This typically involves:
            # 1. Redirect user to kite.login_url()
            # 2. Get request_token from callback
            # 3. Exchange for access_token
            
            self.logger.info("zerodha.connected")
            self._connected = True
            
        except ImportError:
            self.logger.warning("zerodha.kiteconnect_not_installed")
            self.paper_mode = True
            self._connected = True
        except Exception as e:
            self.logger.error("zerodha.connect_error", error=str(e))
            raise
            
    async def disconnect(self) -> None:
        """Disconnect from Zerodha"""
        self._connected = False
        self._kite = None
        self.logger.info("zerodha.disconnected")
        
    async def place_order(
        self,
        symbol: str,
        exchange: str,
        transaction_type: str,
        quantity: int,
        order_type: str,
        product: str,
        trigger_price: float = 0.0,
        price: float = 0.0,
    ) -> dict:
        """Place an order with Zerodha"""
        if not self._connected:
            raise RuntimeError("Not connected to broker")
            
        if self.paper_mode:
            return await self._paper_place_order(
                symbol, exchange, transaction_type,
                quantity, order_type, product,
                trigger_price, price,
            )
            
        try:
            # Map order type
            kite_order_type = {
                "MARKET": "MARKET",
                "LIMIT": "LIMIT",
                "SL-M": "SL-M",
                "SL": "SL",
            }.get(order_type, "MARKET")
            
            # Place order via Kite API
            order_params = {
                "tradingsymbol": symbol,
                "exchange": exchange,
                "transaction_type": transaction_type,
                "quantity": quantity,
                "order_type": kite_order_type,
                "product": product,
                "validity": "DAY",
            }
            
            if trigger_price > 0:
                order_params["trigger_price"] = trigger_price
                
            if price > 0 and order_type in ["LIMIT", "SL"]:
                order_params["price"] = price
                
            order_id = self._kite.place_order(
                variety="regular",
                **order_params,
            )
            
            self.logger.info(
                "zerodha.order_placed",
                order_id=order_id,
                symbol=symbol,
                transaction_type=transaction_type,
                quantity=quantity,
            )
            
            return {"order_id": str(order_id)}
            
        except Exception as e:
            self.logger.error("zerodha.place_order_error", error=str(e))
            raise
            
    async def _paper_place_order(
        self,
        symbol: str,
        exchange: str,
        transaction_type: str,
        quantity: int,
        order_type: str,
        product: str,
        trigger_price: float = 0.0,
        price: float = 0.0,
    ) -> dict:
        """Simulate order placement in paper mode"""
        order_id = ''.join(random.choices(string.digits, k=10))
        
        # Simulate fill price (would come from market data in production)
        fill_price = price if price > 0 else self._estimate_fill_price(symbol)
        
        self._paper_orders[order_id] = {
            "order_id": order_id,
            "tradingsymbol": symbol,
            "exchange": exchange,
            "transaction_type": transaction_type,
            "quantity": quantity,
            "order_type": order_type,
            "product": product,
            "trigger_price": trigger_price,
            "price": price,
            "status": "PENDING",
            "average_price": 0,
            "filled_quantity": 0,
            "placed_at": datetime.utcnow(),
        }
        
        # Simulate immediate fill for market orders
        if order_type == "MARKET":
            await asyncio.sleep(0.1)  # Small delay
            self._paper_orders[order_id]["status"] = "COMPLETE"
            self._paper_orders[order_id]["average_price"] = fill_price
            self._paper_orders[order_id]["filled_quantity"] = quantity
            
            # Update position
            await self._update_paper_position(
                symbol, exchange, transaction_type,
                quantity, fill_price, product,
            )
            
        self.logger.info(
            "zerodha.paper_order_placed",
            order_id=order_id,
            symbol=symbol,
            fill_price=fill_price,
        )
        
        return {"order_id": order_id}
        
    def _estimate_fill_price(self, symbol: str) -> float:
        """Estimate fill price for paper trading"""
        # In production, this would use live market data
        # For now, return a reasonable estimate based on symbol
        
        if "NIFTY" in symbol and "CE" in symbol:
            return 150.0 + random.uniform(-10, 10)
        elif "NIFTY" in symbol and "PE" in symbol:
            return 120.0 + random.uniform(-10, 10)
        elif "BANKNIFTY" in symbol and "CE" in symbol:
            return 200.0 + random.uniform(-15, 15)
        elif "BANKNIFTY" in symbol and "PE" in symbol:
            return 180.0 + random.uniform(-15, 15)
        else:
            return 100.0 + random.uniform(-5, 5)
            
    async def _update_paper_position(
        self,
        symbol: str,
        exchange: str,
        transaction_type: str,
        quantity: int,
        price: float,
        product: str,
    ) -> None:
        """Update paper trading position"""
        key = f"{exchange}:{symbol}"
        
        if key not in self._paper_positions:
            self._paper_positions[key] = {
                "tradingsymbol": symbol,
                "exchange": exchange,
                "product": product,
                "quantity": 0,
                "average_price": 0,
                "pnl": 0,
            }
            
        pos = self._paper_positions[key]
        
        if transaction_type == "BUY":
            # Add to position
            total_value = (pos["quantity"] * pos["average_price"]) + (quantity * price)
            pos["quantity"] += quantity
            pos["average_price"] = total_value / pos["quantity"] if pos["quantity"] > 0 else 0
        else:
            # Reduce position
            pos["quantity"] -= quantity
            
            if pos["quantity"] <= 0:
                # Position closed
                del self._paper_positions[key]
                
    async def cancel_order(self, order_id: str) -> dict:
        """Cancel an order"""
        if not self._connected:
            raise RuntimeError("Not connected to broker")
            
        if self.paper_mode:
            if order_id in self._paper_orders:
                order = self._paper_orders[order_id]
                if order["status"] == "PENDING":
                    order["status"] = "CANCELLED"
                    self.logger.info("zerodha.paper_order_cancelled", order_id=order_id)
                    return {"status": "success"}
            return {"status": "not_found"}
            
        try:
            self._kite.cancel_order(variety="regular", order_id=order_id)
            self.logger.info("zerodha.order_cancelled", order_id=order_id)
            return {"status": "success"}
        except Exception as e:
            self.logger.error("zerodha.cancel_error", order_id=order_id, error=str(e))
            raise
            
    async def get_order_status(self, order_id: str) -> dict:
        """Get order status"""
        if not self._connected:
            raise RuntimeError("Not connected to broker")
            
        if self.paper_mode:
            if order_id in self._paper_orders:
                order = self._paper_orders[order_id]
                return {
                    "order_id": order_id,
                    "status": order["status"],
                    "average_price": order["average_price"],
                    "filled_quantity": order["filled_quantity"],
                    "tradingsymbol": order["tradingsymbol"],
                }
            return {"order_id": order_id, "status": "NOT_FOUND"}
            
        try:
            orders = self._kite.orders()
            for order in orders:
                if str(order["order_id"]) == order_id:
                    return {
                        "order_id": order_id,
                        "status": order["status"],
                        "average_price": order.get("average_price", 0),
                        "filled_quantity": order.get("filled_quantity", 0),
                        "tradingsymbol": order["tradingsymbol"],
                        "status_message": order.get("status_message", ""),
                    }
            return {"order_id": order_id, "status": "NOT_FOUND"}
        except Exception as e:
            self.logger.error("zerodha.status_error", order_id=order_id, error=str(e))
            raise
            
    async def get_positions(self) -> List[dict]:
        """Get all open positions"""
        if not self._connected:
            raise RuntimeError("Not connected to broker")
            
        if self.paper_mode:
            return list(self._paper_positions.values())
            
        try:
            positions = self._kite.positions()
            return positions.get("net", [])
        except Exception as e:
            self.logger.error("zerodha.positions_error", error=str(e))
            raise
            
    async def get_margins(self) -> dict:
        """Get account margins"""
        if not self._connected:
            raise RuntimeError("Not connected to broker")
            
        if self.paper_mode:
            # Calculate used margin from positions
            used_margin = sum(
                pos["quantity"] * pos["average_price"] * 0.1  # 10% margin
                for pos in self._paper_positions.values()
            )
            
            return {
                "available": {
                    "cash": self._paper_margin - used_margin,
                    "collateral": 0,
                    "total": self._paper_margin - used_margin,
                },
                "used": {
                    "exposure": used_margin,
                    "span": used_margin,
                    "total": used_margin,
                },
            }
            
        try:
            margins = self._kite.margins()
            equity = margins.get("equity", {})
            
            return {
                "available": {
                    "cash": equity.get("available", {}).get("cash", 0),
                    "collateral": equity.get("available", {}).get("collateral", 0),
                    "total": equity.get("available", {}).get("adhoc_margin", 0),
                },
                "used": {
                    "exposure": equity.get("utilised", {}).get("exposure", 0),
                    "span": equity.get("utilised", {}).get("span", 0),
                    "total": equity.get("utilised", {}).get("debits", 0),
                },
            }
        except Exception as e:
            self.logger.error("zerodha.margins_error", error=str(e))
            raise
            
    async def get_quote(self, symbols: List[str]) -> Dict[str, dict]:
        """Get quotes for symbols"""
        if not self._connected:
            raise RuntimeError("Not connected to broker")
            
        if self.paper_mode:
            return {
                sym: {
                    "last_price": self._estimate_fill_price(sym),
                    "bid": self._estimate_fill_price(sym) - 0.5,
                    "ask": self._estimate_fill_price(sym) + 0.5,
                }
                for sym in symbols
            }
            
        try:
            # Convert to Kite format (exchange:symbol)
            instruments = [f"NFO:{sym}" for sym in symbols]
            return self._kite.quote(instruments)
        except Exception as e:
            self.logger.error("zerodha.quote_error", error=str(e))
            raise
