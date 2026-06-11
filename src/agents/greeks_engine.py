"""
Greeks Engine Agent

Purpose: Compute and monitor option Greeks for open and proposed positions
Subscribes to: TICK_UPDATE, SETUP_RECOMMENDATION, POSITION_UPDATE
Publishes: GREEKS_UPDATE, ROLL_SIGNAL, ADJUST_SIGNAL
"""
import asyncio
import math
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional, Tuple
from uuid import UUID

import numpy as np
import structlog
from scipy.stats import norm
from scipy.optimize import brentq

from src.core.config import settings
from src.core.schemas import (
    AgentMessage,
    MessageType,
    Instrument,
    GreeksUpdate,
    AdjustSignal,
    TickUpdate,
    SetupRecommendation,
    PositionUpdate,
)
from .base_agent import BaseAgent

logger = structlog.get_logger()


class BlackScholes:
    """Black-Scholes-Merton model for option pricing and Greeks"""
    
    @staticmethod
    def d1(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate d1 parameter"""
        if T <= 0 or sigma <= 0:
            return 0.0
        return (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    
    @staticmethod
    def d2(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate d2 parameter"""
        if T <= 0 or sigma <= 0:
            return 0.0
        return BlackScholes.d1(S, K, T, r, sigma) - sigma * math.sqrt(T)
    
    @staticmethod
    def call_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate call option price"""
        if T <= 0:
            return max(0, S - K)
        d1 = BlackScholes.d1(S, K, T, r, sigma)
        d2 = BlackScholes.d2(S, K, T, r, sigma)
        return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    
    @staticmethod
    def put_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate put option price"""
        if T <= 0:
            return max(0, K - S)
        d1 = BlackScholes.d1(S, K, T, r, sigma)
        d2 = BlackScholes.d2(S, K, T, r, sigma)
        return K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    
    @staticmethod
    def delta(S: float, K: float, T: float, r: float, sigma: float, 
              option_type: str) -> float:
        """Calculate option delta"""
        if T <= 0 or sigma <= 0:
            if option_type == "CE":
                return 1.0 if S > K else 0.0
            else:
                return -1.0 if S < K else 0.0
                
        d1 = BlackScholes.d1(S, K, T, r, sigma)
        if option_type == "CE":
            return norm.cdf(d1)
        else:
            return norm.cdf(d1) - 1
    
    @staticmethod
    def gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate option gamma (same for calls and puts)"""
        if T <= 0 or sigma <= 0 or S <= 0:
            return 0.0
        d1 = BlackScholes.d1(S, K, T, r, sigma)
        return norm.pdf(d1) / (S * sigma * math.sqrt(T))
    
    @staticmethod
    def theta(S: float, K: float, T: float, r: float, sigma: float,
              option_type: str) -> float:
        """Calculate option theta (daily decay in INR)"""
        if T <= 0 or sigma <= 0:
            return 0.0
            
        d1 = BlackScholes.d1(S, K, T, r, sigma)
        d2 = BlackScholes.d2(S, K, T, r, sigma)
        
        term1 = -(S * norm.pdf(d1) * sigma) / (2 * math.sqrt(T))
        
        if option_type == "CE":
            term2 = -r * K * math.exp(-r * T) * norm.cdf(d2)
        else:
            term2 = r * K * math.exp(-r * T) * norm.cdf(-d2)
            
        # Convert to daily theta (divide by 365)
        return (term1 + term2) / 365
    
    @staticmethod
    def vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Calculate option vega (per 1% IV change)"""
        if T <= 0 or sigma <= 0:
            return 0.0
        d1 = BlackScholes.d1(S, K, T, r, sigma)
        # Vega per 1% (0.01) change in IV
        return S * math.sqrt(T) * norm.pdf(d1) * 0.01
    
    @staticmethod
    def implied_volatility(
        option_price: float,
        S: float,
        K: float,
        T: float,
        r: float,
        option_type: str,
    ) -> Optional[float]:
        """Calculate implied volatility using Newton-Raphson"""
        if T <= 0 or option_price <= 0:
            return None
            
        # Use Brent's method for robust IV calculation
        def objective(sigma):
            if option_type == "CE":
                return BlackScholes.call_price(S, K, T, r, sigma) - option_price
            else:
                return BlackScholes.put_price(S, K, T, r, sigma) - option_price
                
        try:
            iv = brentq(objective, 0.001, 5.0, xtol=1e-6)
            return iv
        except (ValueError, RuntimeError):
            return None


class GreeksEngineAgent(BaseAgent):
    """
    Greeks Engine Agent for real-time option Greeks computation.
    
    Computes:
    - Delta, Theta, Vega, Gamma using Black-Scholes-Merton
    - Implied Volatility from market prices
    - IV Rank (current IV vs 52-week range)
    
    Monitors thresholds and publishes adjustment signals.
    """
    
    # Risk thresholds
    DELTA_THRESHOLD = 0.30  # Net delta above this triggers adjust signal
    THETA_MIN_EXPIRY = 300  # Minimum theta (INR/day) at 2 PM on expiry
    VEGA_THRESHOLD = 5000  # Vega exposure (INR per 1% VIX)
    GAMMA_THRESHOLD = 0.05  # High gamma warning on short legs
    
    def __init__(self):
        super().__init__("greeks_engine")
        
        # Current prices
        self._spot_prices: Dict[str, float] = {}
        
        # Option prices (symbol -> price)
        self._option_prices: Dict[str, float] = {}
        
        # Open positions (trade_id -> position details)
        self._positions: Dict[UUID, dict] = {}
        
        # IV history for IV Rank calculation
        self._iv_history: Dict[str, List[Tuple[datetime, float]]] = {}
        
        # Risk-free rate (India 1-year T-bill)
        self._risk_free_rate = 0.07  # 7% annualized
        
        # Greeks update interval
        self._update_interval = 30  # seconds
        self._last_update: Dict[UUID, datetime] = {}
        
    @property
    def subscribed_message_types(self) -> List[MessageType]:
        return [
            MessageType.TICK_UPDATE,
            MessageType.SETUP_RECOMMENDATION,
            MessageType.POSITION_UPDATE,
            MessageType.ORDER_FILLED,
        ]
        
    async def startup(self) -> None:
        """Start periodic Greeks computation"""
        asyncio.create_task(self._periodic_greeks_update())
        
    async def handle_message(self, message: AgentMessage) -> None:
        """Route messages to handlers"""
        try:
            if message.msg_type == MessageType.TICK_UPDATE:
                await self._handle_tick(message.payload)
            elif message.msg_type == MessageType.SETUP_RECOMMENDATION:
                await self._handle_setup_recommendation(message.payload)
            elif message.msg_type == MessageType.POSITION_UPDATE:
                await self._handle_position_update(message.payload)
            elif message.msg_type == MessageType.ORDER_FILLED:
                await self._handle_order_filled(message.payload)
        except Exception as e:
            self.logger.error("greeks_engine.handle_error", error=str(e))
            
    async def _handle_tick(self, payload: dict) -> None:
        """Update prices from tick data"""
        tick = TickUpdate(**payload)
        symbol = tick.symbol
        
        # Determine if spot or option
        if any(idx in symbol for idx in ["NIFTY", "BANKNIFTY", "FINNIFTY"]):
            if "CE" in symbol or "PE" in symbol:
                self._option_prices[symbol] = tick.ltp
            else:
                # Extract instrument name
                for inst in Instrument:
                    if inst.value in symbol:
                        self._spot_prices[inst.value] = tick.ltp
                        break
                        
    async def _handle_setup_recommendation(self, payload: dict) -> None:
        """Compute Greeks for proposed setup"""
        recommendation = SetupRecommendation(**payload)
        
        if recommendation.setup.value == "no_trade":
            return
            
        instrument = recommendation.instrument.value
        spot = self._spot_prices.get(instrument)
        
        if not spot:
            return
            
        # Compute Greeks for proposed strikes
        greeks = await self._compute_greeks_for_setup(
            recommendation,
            spot,
        )
        
        if greeks:
            await self.publish(
                MessageType.GREEKS_UPDATE,
                greeks.model_dump(),
            )
            
    async def _handle_position_update(self, payload: dict) -> None:
        """Update tracked positions"""
        update = PositionUpdate(**payload)
        
        if update.trade_id:
            if update.positions:
                self._positions[update.trade_id] = {
                    "legs": update.positions,
                    "updated_at": datetime.utcnow(),
                }
            elif update.trade_id in self._positions:
                del self._positions[update.trade_id]
                
    async def _handle_order_filled(self, payload: dict) -> None:
        """Track filled orders"""
        # Position will be updated via POSITION_UPDATE
        pass
        
    async def _periodic_greeks_update(self) -> None:
        """Periodically compute and publish Greeks for all positions"""
        while True:
            try:
                await asyncio.sleep(self._update_interval)
                
                for trade_id, position in self._positions.items():
                    # Check if update is due
                    last = self._last_update.get(trade_id)
                    if last and (datetime.utcnow() - last).seconds < self._update_interval:
                        continue
                        
                    greeks = await self._compute_position_greeks(trade_id, position)
                    
                    if greeks:
                        await self.publish(
                            MessageType.GREEKS_UPDATE,
                            greeks.model_dump(),
                        )
                        
                        self._last_update[trade_id] = datetime.utcnow()
                        
                        # Check thresholds and emit signals
                        await self._check_thresholds(trade_id, greeks)
                        
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error("greeks_engine.periodic_error", error=str(e))
                
    async def _compute_greeks_for_setup(
        self,
        recommendation: SetupRecommendation,
        spot: float,
    ) -> Optional[GreeksUpdate]:
        """Compute combined Greeks for a proposed setup"""
        strikes = recommendation.suggested_strikes
        instrument = recommendation.instrument
        
        # Time to expiry
        T = self._get_time_to_expiry(recommendation.expiry.value)
        
        if T <= 0:
            return None
            
        # Estimate IV (would come from market data in production)
        sigma = 0.15  # 15% annualized
        
        total_delta = 0.0
        total_theta = 0.0
        total_vega = 0.0
        total_gamma = 0.0
        
        r = self._risk_free_rate
        
        # Process each strike
        if strikes.sell_call:
            d = BlackScholes.delta(spot, strikes.sell_call, T, r, sigma, "CE")
            g = BlackScholes.gamma(spot, strikes.sell_call, T, r, sigma)
            t = BlackScholes.theta(spot, strikes.sell_call, T, r, sigma, "CE")
            v = BlackScholes.vega(spot, strikes.sell_call, T, r, sigma)
            
            # Selling: negate delta, theta is positive (decay benefits seller)
            total_delta -= d
            total_theta -= t  # Positive for seller
            total_vega -= v
            total_gamma -= g
            
        if strikes.sell_put:
            d = BlackScholes.delta(spot, strikes.sell_put, T, r, sigma, "PE")
            g = BlackScholes.gamma(spot, strikes.sell_put, T, r, sigma)
            t = BlackScholes.theta(spot, strikes.sell_put, T, r, sigma, "PE")
            v = BlackScholes.vega(spot, strikes.sell_put, T, r, sigma)
            
            total_delta -= d
            total_theta -= t
            total_vega -= v
            total_gamma -= g
            
        if strikes.buy_call:
            d = BlackScholes.delta(spot, strikes.buy_call, T, r, sigma, "CE")
            g = BlackScholes.gamma(spot, strikes.buy_call, T, r, sigma)
            t = BlackScholes.theta(spot, strikes.buy_call, T, r, sigma, "CE")
            v = BlackScholes.vega(spot, strikes.buy_call, T, r, sigma)
            
            total_delta += d
            total_theta += t
            total_vega += v
            total_gamma += g
            
        if strikes.buy_put:
            d = BlackScholes.delta(spot, strikes.buy_put, T, r, sigma, "PE")
            g = BlackScholes.gamma(spot, strikes.buy_put, T, r, sigma)
            t = BlackScholes.theta(spot, strikes.buy_put, T, r, sigma, "PE")
            v = BlackScholes.vega(spot, strikes.buy_put, T, r, sigma)
            
            total_delta += d
            total_theta += t
            total_vega += v
            total_gamma += g
            
        # Calculate IV Rank
        iv_rank = await self._calculate_iv_rank(instrument.value, sigma)
        
        return GreeksUpdate(
            instrument=instrument,
            delta=round(total_delta, 4),
            theta=round(total_theta, 2),
            vega=round(total_vega, 2),
            gamma=round(total_gamma, 5),
            iv_rank=iv_rank,
            delta_warning=abs(total_delta) > self.DELTA_THRESHOLD,
            gamma_warning=abs(total_gamma) > self.GAMMA_THRESHOLD,
        )
        
    async def _compute_position_greeks(
        self,
        trade_id: UUID,
        position: dict,
    ) -> Optional[GreeksUpdate]:
        """Compute Greeks for an open position"""
        legs = position.get("legs", [])
        if not legs:
            return None
            
        # Get instrument from first leg
        first_leg = legs[0]
        symbol = first_leg.get("symbol", "")
        
        instrument = None
        for inst in Instrument:
            if inst.value in symbol:
                instrument = inst
                break
                
        if not instrument:
            return None
            
        spot = self._spot_prices.get(instrument.value)
        if not spot:
            return None
            
        # Aggregate Greeks across all legs
        total_delta = 0.0
        total_theta = 0.0
        total_vega = 0.0
        total_gamma = 0.0
        total_pnl = 0.0
        
        T = self._get_time_to_expiry("current_week")
        r = self._risk_free_rate
        
        for leg in legs:
            strike = leg.get("strike", 0)
            option_type = leg.get("option_type", "CE")
            quantity = leg.get("quantity", 0)
            entry_price = leg.get("entry_price", 0)
            
            # Get current option price
            opt_symbol = f"{instrument.value}{strike}{option_type}"
            current_price = self._option_prices.get(opt_symbol, entry_price)
            
            # Calculate IV from market price
            sigma = BlackScholes.implied_volatility(
                current_price, spot, strike, T, r, option_type
            ) or 0.15
            
            # Compute Greeks
            d = BlackScholes.delta(spot, strike, T, r, sigma, option_type)
            g = BlackScholes.gamma(spot, strike, T, r, sigma)
            t = BlackScholes.theta(spot, strike, T, r, sigma, option_type)
            v = BlackScholes.vega(spot, strike, T, r, sigma)
            
            # Apply position sign
            if quantity < 0:  # Short position
                total_delta -= abs(quantity) * d
                total_theta -= abs(quantity) * t
                total_vega -= abs(quantity) * v
                total_gamma -= abs(quantity) * g
            else:  # Long position
                total_delta += quantity * d
                total_theta += quantity * t
                total_vega += quantity * v
                total_gamma += quantity * g
                
            # P&L calculation
            pnl = (current_price - entry_price) * quantity
            total_pnl += pnl
            
        iv_rank = await self._calculate_iv_rank(instrument.value, sigma)
        
        return GreeksUpdate(
            trade_id=trade_id,
            instrument=instrument,
            delta=round(total_delta, 4),
            theta=round(total_theta, 2),
            vega=round(total_vega, 2),
            gamma=round(total_gamma, 5),
            iv_rank=iv_rank,
            net_pnl=round(total_pnl, 2),
            delta_warning=abs(total_delta) > self.DELTA_THRESHOLD,
            theta_warning=abs(total_theta) < self.THETA_MIN_EXPIRY,
            vega_warning=abs(total_vega) > self.VEGA_THRESHOLD,
            gamma_warning=abs(total_gamma) > self.GAMMA_THRESHOLD,
        )
        
    async def _check_thresholds(
        self,
        trade_id: UUID,
        greeks: GreeksUpdate,
    ) -> None:
        """Check Greeks thresholds and emit adjustment signals"""
        if greeks.delta_warning:
            await self.publish(
                MessageType.ADJUST_SIGNAL,
                AdjustSignal(
                    trade_id=trade_id,
                    reason="Delta exceeds threshold",
                    current_delta=greeks.delta,
                    target_delta=0.0,
                    suggested_action="Consider rolling or adding hedge to reduce delta",
                ).model_dump(),
            )
            
            self.logger.warning(
                "greeks_engine.delta_warning",
                trade_id=str(trade_id),
                delta=greeks.delta,
            )
            
    def _get_time_to_expiry(self, expiry_type: str) -> float:
        """Calculate time to expiry in years"""
        today = date.today()
        
        if expiry_type == "current_week":
            # Find next Thursday (typical expiry day)
            days_until_thursday = (3 - today.weekday()) % 7
            if days_until_thursday == 0 and datetime.now().hour >= 15:
                days_until_thursday = 7
            expiry_date = today + timedelta(days=days_until_thursday)
        else:  # next_week
            days_until_thursday = (3 - today.weekday()) % 7
            if days_until_thursday == 0:
                days_until_thursday = 7
            expiry_date = today + timedelta(days=days_until_thursday + 7)
            
        # Calculate days to expiry
        days = (expiry_date - today).days
        
        # Add intraday component
        if days == 0:
            hours_left = max(0, 15.5 - datetime.now().hour - datetime.now().minute / 60)
            return hours_left / (24 * 365)
            
        return max(0.001, days / 365)
        
    async def _calculate_iv_rank(
        self,
        instrument: str,
        current_iv: float,
    ) -> float:
        """Calculate IV Rank (current IV vs 52-week range)"""
        history = self._iv_history.get(instrument, [])
        
        if len(history) < 2:
            return 50.0  # Default to middle if no history
            
        # Get 52-week high and low
        ivs = [iv for _, iv in history]
        iv_high = max(ivs)
        iv_low = min(ivs)
        
        if iv_high == iv_low:
            return 50.0
            
        # IV Rank formula
        iv_rank = ((current_iv - iv_low) / (iv_high - iv_low)) * 100
        
        return round(min(100, max(0, iv_rank)), 1)


# Entry point
async def main():
    agent = GreeksEngineAgent()
    await agent.run()


if __name__ == "__main__":
    asyncio.run(main())
