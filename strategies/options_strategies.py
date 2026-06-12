"""
OPTIONS STRATEGIES
==================

Put Credit Spread - Sideways Market Premium Extraction

From the document:
- Sell OTM put, buy further OTM put (bull put credit spread)
- Historical win rate: 80-90% in sideways/uptrending conditions
- Typical expiration: 30-45 days
- Requires regime filter to avoid deployment in downtrends
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from enum import Enum
import math


class MarketRegime(Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    SIDEWAYS = "SIDEWAYS"
    VOLATILE = "VOLATILE"


@dataclass
class OptionLeg:
    """Single option leg"""
    strike: float
    expiration: datetime
    option_type: str  # "PUT" or "CALL"
    position: str     # "LONG" or "SHORT"
    premium: float
    delta: float = 0
    theta: float = 0
    iv: float = 0


@dataclass
class SpreadPosition:
    """Options spread position"""
    symbol: str
    entry_time: datetime
    legs: List[OptionLeg]
    net_credit: float
    max_profit: float
    max_loss: float
    breakeven: float
    probability_profit: float
    days_to_expiry: int
    
    @property
    def risk_reward_ratio(self) -> float:
        if self.max_loss == 0:
            return 0
        return self.max_profit / self.max_loss


class PutCreditSpread:
    """
    Put Credit Spread Strategy
    
    Setup:
    - Sell OTM put at higher strike
    - Buy OTM put at lower strike (defines max risk)
    
    Ideal conditions:
    - Sideways or mildly bullish market
    - Underlying at/above support after pullback
    - RSI oversold (<30)
    - IV elevated (premium rich)
    
    Risk management:
    - Max loss = strike width - net credit
    - Close at 50% profit or 200% loss
    - Don't hold to expiration in trending markets
    """
    
    def __init__(self, 
                 target_prob_otm: float = 0.70,  # 70% prob of profit
                 spread_width: float = 5.0,       # $5 between strikes
                 days_to_expiry: int = 30,        # 30-45 DTE optimal
                 profit_target_pct: float = 0.50,  # Close at 50% profit
                 loss_limit_pct: float = 2.0):     # Close at 200% of credit
        
        self.target_prob_otm = target_prob_otm
        self.spread_width = spread_width
        self.days_to_expiry = days_to_expiry
        self.profit_target_pct = profit_target_pct
        self.loss_limit_pct = loss_limit_pct
    
    def detect_regime(self, closes: List[float], volumes: List[float] = None) -> MarketRegime:
        """Detect current market regime"""
        if len(closes) < 50:
            return MarketRegime.SIDEWAYS
        
        # Calculate SMAs
        sma_20 = sum(closes[-20:]) / 20
        sma_50 = sum(closes[-50:]) / 50
        current = closes[-1]
        
        # Price range over last 20 days
        high_20 = max(closes[-20:])
        low_20 = min(closes[-20:])
        range_pct = (high_20 - low_20) / low_20 * 100
        
        # Trend direction
        if current > sma_20 > sma_50:
            if range_pct > 15:
                return MarketRegime.VOLATILE
            return MarketRegime.BULLISH
        elif current < sma_20 < sma_50:
            return MarketRegime.BEARISH
        else:
            if range_pct < 8:
                return MarketRegime.SIDEWAYS
            return MarketRegime.VOLATILE
    
    def calculate_rsi(self, closes: List[float], period: int = 14) -> float:
        """Calculate RSI"""
        if len(closes) < period + 1:
            return 50
        
        gains = []
        losses = []
        for i in range(1, len(closes)):
            change = closes[i] - closes[i-1]
            gains.append(max(change, 0))
            losses.append(max(-change, 0))
        
        avg_gain = sum(gains[-period:]) / period
        avg_loss = sum(losses[-period:]) / period
        
        if avg_loss == 0:
            return 100
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))
    
    def find_support_level(self, closes: List[float], lookback: int = 50) -> float:
        """Find nearest support level"""
        if len(closes) < lookback:
            return min(closes)
        
        recent_lows = []
        for i in range(len(closes) - lookback, len(closes) - 1):
            if closes[i] < closes[i-1] and closes[i] < closes[i+1]:
                recent_lows.append(closes[i])
        
        if not recent_lows:
            return min(closes[-lookback:])
        
        # Return the most tested support level
        return sorted(recent_lows)[-1] if recent_lows else min(closes[-lookback:])
    
    def estimate_iv(self, closes: List[float], period: int = 20) -> float:
        """Estimate implied volatility from historical volatility"""
        if len(closes) < period + 1:
            return 0.20  # Default 20% IV
        
        returns = []
        for i in range(1, len(closes)):
            returns.append(math.log(closes[i] / closes[i-1]))
        
        recent_returns = returns[-period:]
        hv = (sum(r**2 for r in recent_returns) / len(recent_returns)) ** 0.5
        
        # Annualize and add IV premium (IV typically higher than HV)
        annualized_hv = hv * math.sqrt(252)
        iv_estimate = annualized_hv * 1.1  # Add 10% premium
        
        return iv_estimate
    
    def calculate_delta_from_prob(self, probability_otm: float) -> float:
        """Approximate delta from probability OTM"""
        # Delta ≈ -probability ITM for puts
        return -(1 - probability_otm)
    
    def estimate_premium(self, spot: float, strike: float, days_to_expiry: int,
                         iv: float, risk_free_rate: float = 0.05) -> float:
        """
        Simplified Black-Scholes put premium estimation
        """
        if days_to_expiry <= 0:
            return max(0, strike - spot)
        
        t = days_to_expiry / 365
        
        # Simplified intrinsic + time value estimate
        intrinsic = max(0, strike - spot)
        
        # Time value approximation
        time_value = spot * iv * math.sqrt(t) * 0.4
        
        # Adjust for moneyness
        moneyness = (spot - strike) / spot
        if moneyness > 0:  # OTM put
            time_value *= math.exp(-moneyness * 5)
        
        return intrinsic + time_value
    
    def should_enter(self, spot_price: float, closes: List[float],
                     volumes: List[float] = None) -> Tuple[bool, str]:
        """
        Check if conditions are favorable for put credit spread
        
        Returns: (should_enter, reason)
        """
        # Check regime
        regime = self.detect_regime(closes, volumes)
        if regime == MarketRegime.BEARISH:
            return False, "Market regime BEARISH - avoid put credit spreads"
        
        # Check RSI (want oversold for better entry)
        rsi = self.calculate_rsi(closes)
        
        # Check support
        support = self.find_support_level(closes)
        distance_to_support = (spot_price - support) / spot_price * 100
        
        # Ideal: sideways market, price at support, oversold
        if regime == MarketRegime.SIDEWAYS and rsi < 40:
            return True, f"Ideal setup: SIDEWAYS regime, RSI={rsi:.1f}, {distance_to_support:.1f}% above support"
        
        if regime == MarketRegime.BULLISH and rsi < 50:
            return True, f"Good setup: BULLISH regime, RSI={rsi:.1f}"
        
        if regime == MarketRegime.VOLATILE:
            # High IV is good for premium, but be careful
            iv = self.estimate_iv(closes)
            if iv > 0.30 and rsi < 40:
                return True, f"Elevated IV ({iv:.1%}) with oversold RSI - proceed with caution"
        
        return False, f"Suboptimal conditions: {regime.value}, RSI={rsi:.1f}"
    
    def construct_spread(self, spot_price: float, closes: List[float],
                        account_equity: float, 
                        risk_per_trade: float = 0.02) -> Optional[SpreadPosition]:
        """
        Construct optimal put credit spread
        
        Returns: SpreadPosition or None
        """
        # Check entry conditions
        should_enter, reason = self.should_enter(spot_price, closes)
        if not should_enter:
            return None
        
        # Estimate IV
        iv = self.estimate_iv(closes)
        
        # Find support for short strike placement
        support = self.find_support_level(closes)
        
        # Short strike: at or below support, with target probability OTM
        # Use support level as guide, round to nearest $5
        short_strike = math.floor(support / self.spread_width) * self.spread_width
        
        # Ensure short strike gives desired probability OTM
        while short_strike >= spot_price * (1 - 0.05):  # At least 5% OTM
            short_strike -= self.spread_width
        
        # Long strike: spread_width below short strike
        long_strike = short_strike - self.spread_width
        
        # Estimate premiums
        short_premium = self.estimate_premium(spot_price, short_strike, 
                                              self.days_to_expiry, iv)
        long_premium = self.estimate_premium(spot_price, long_strike,
                                             self.days_to_expiry, iv)
        
        net_credit = short_premium - long_premium
        
        if net_credit <= 0:
            return None
        
        max_profit = net_credit
        max_loss = self.spread_width - net_credit
        
        # Calculate number of contracts based on risk
        max_risk_amount = account_equity * risk_per_trade
        num_contracts = int(max_risk_amount / (max_loss * 100))  # *100 for contract multiplier
        
        if num_contracts < 1:
            return None
        
        # Probability of profit approximation
        prob_profit = 1 - (net_credit / self.spread_width)
        
        # Create position
        expiration = datetime.now() + timedelta(days=self.days_to_expiry)
        
        short_leg = OptionLeg(
            strike=short_strike,
            expiration=expiration,
            option_type="PUT",
            position="SHORT",
            premium=short_premium,
            delta=self.calculate_delta_from_prob(0.70),
            iv=iv
        )
        
        long_leg = OptionLeg(
            strike=long_strike,
            expiration=expiration,
            option_type="PUT",
            position="LONG",
            premium=long_premium,
            delta=self.calculate_delta_from_prob(0.85),
            iv=iv
        )
        
        return SpreadPosition(
            symbol=f"SPREAD_{short_strike}/{long_strike}",
            entry_time=datetime.now(),
            legs=[short_leg, long_leg],
            net_credit=net_credit * num_contracts * 100,
            max_profit=max_profit * num_contracts * 100,
            max_loss=max_loss * num_contracts * 100,
            breakeven=short_strike - net_credit,
            probability_profit=prob_profit,
            days_to_expiry=self.days_to_expiry
        )
    
    def manage_position(self, position: SpreadPosition, 
                       current_price: float,
                       days_remaining: int) -> Tuple[str, str]:
        """
        Manage existing position
        
        Returns: (action, reason)
        - action: "HOLD", "CLOSE_PROFIT", "CLOSE_LOSS", "ROLL"
        """
        
        # Calculate current P&L (simplified)
        # In reality, would need to reprice both options
        
        # If price is above short strike, spread is profitable
        short_strike = position.legs[0].strike
        long_strike = position.legs[1].strike
        
        if current_price > short_strike:
            # Profitable
            estimated_value = position.net_credit * 0.2  # Estimate 80% profit
            current_profit = position.net_credit - estimated_value
            profit_pct = current_profit / position.net_credit
            
            if profit_pct >= self.profit_target_pct:
                return "CLOSE_PROFIT", f"Target reached: {profit_pct:.0%} profit"
            
            if days_remaining <= 7:
                return "CLOSE_PROFIT", "Approaching expiration with profit"
        
        elif current_price < long_strike:
            # Max loss scenario
            return "CLOSE_LOSS", "Price below long strike - max loss"
        
        else:
            # Between strikes - potential loss
            loss_estimate = (short_strike - current_price) / self.spread_width
            if loss_estimate > self.loss_limit_pct:
                return "CLOSE_LOSS", f"Loss limit exceeded: {loss_estimate:.0%}"
            
            # Consider rolling if 14+ days remaining and regime still favorable
            if days_remaining >= 14:
                return "HOLD", "Manageable loss, holding for recovery"
            else:
                return "CLOSE_LOSS", "Time decay working against - close"
        
        return "HOLD", "Within parameters"


class IronCondor:
    """
    Iron Condor Strategy (extension of put credit spread concept)
    
    Combines:
    - Bull put spread (below current price)
    - Bear call spread (above current price)
    
    Best for: Low volatility, range-bound markets
    """
    
    def __init__(self, 
                 wing_width: float = 5.0,
                 target_delta: float = 0.15,
                 days_to_expiry: int = 45):
        self.wing_width = wing_width
        self.target_delta = target_delta
        self.days_to_expiry = days_to_expiry
        self.put_spread = PutCreditSpread(spread_width=wing_width)
    
    def should_enter(self, spot_price: float, closes: List[float]) -> Tuple[bool, str]:
        """Check if iron condor is appropriate"""
        regime = self.put_spread.detect_regime(closes)
        
        if regime == MarketRegime.SIDEWAYS:
            iv = self.put_spread.estimate_iv(closes)
            if iv > 0.15:  # Need some premium
                return True, f"SIDEWAYS regime with IV={iv:.1%} - ideal for iron condor"
        
        return False, f"Market regime {regime.value} not ideal for iron condor"


if __name__ == "__main__":
    print("Options Strategies - Demo")
    print("=" * 50)
    
    # Generate sample price data
    import random
    
    closes = [100.0]
    for _ in range(100):
        change = random.gauss(0, 0.01)
        closes.append(closes[-1] * (1 + change))
    
    spot = closes[-1]
    print(f"Current Spot: ${spot:.2f}")
    
    # Create put credit spread strategy
    pcs = PutCreditSpread()
    
    # Check conditions
    should_enter, reason = pcs.should_enter(spot, closes)
    print(f"\nShould Enter: {should_enter}")
    print(f"Reason: {reason}")
    
    if should_enter:
        spread = pcs.construct_spread(spot, closes, account_equity=100000)
        if spread:
            print(f"\nSpread Constructed:")
            print(f"  Short Strike: ${spread.legs[0].strike:.2f}")
            print(f"  Long Strike: ${spread.legs[1].strike:.2f}")
            print(f"  Net Credit: ${spread.net_credit:.2f}")
            print(f"  Max Profit: ${spread.max_profit:.2f}")
            print(f"  Max Loss: ${spread.max_loss:.2f}")
            print(f"  Probability of Profit: {spread.probability_profit:.0%}")
            print(f"  Breakeven: ${spread.breakeven:.2f}")
