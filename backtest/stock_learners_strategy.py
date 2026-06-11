"""
Stock Learners / Gautam Jha Style Trading Strategy

Institutional Zone + Liquidity Trap + Reversal Confirmation

Key Concepts:
1. Mark institutional zones (PDH/PDL, swing H/L, demand/supply)
2. Wait for liquidity trap (fake breakout that hunts stops)
3. Enter on reversal confirmation (rejection candle, engulfing)
4. SL beyond the trap zone, target next liquidity zone
5. Risk: 0.5-1% per trade (conservative)

Day Schedule:
- Monday & Tuesday: NIFTY
- Wednesday & Thursday: BANKNIFTY  
- Friday: No trade
"""

import os
import sys
from datetime import datetime, timedelta, time as dt_time, date
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import pandas as pd
import numpy as np

sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from kiteconnect import KiteConnect
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Zone:
    """Institutional zone"""
    type: str  # 'demand', 'supply', 'pdh', 'pdl', 'swing_high', 'swing_low'
    price: float
    strength: float  # 0-1
    timestamp: datetime
    tested: int = 0  # Number of times tested


@dataclass
class LiquidityTrap:
    """Liquidity trap / fake breakout detection"""
    type: str  # 'bull_trap', 'bear_trap'
    trap_price: float  # Price that broke the zone
    reclaim_price: float  # Price that reclaimed
    zone_broken: Zone
    timestamp: datetime
    confirmation: bool = False


@dataclass 
class ReversalSignal:
    """Reversal confirmation signal"""
    type: str  # 'engulfing', 'pin_bar', 'rejection_wick', 'failed_breakout'
    direction: str  # 'long', 'short'
    entry_price: float
    stop_loss: float
    target: float
    risk_reward: float
    confidence: float


class InstitutionalZoneAgent:
    """
    Marks institutional zones where big players may have orders:
    - Previous Day High/Low (PDH/PDL)
    - Swing Highs/Lows
    - Demand/Supply zones (consolidation before big move)
    - Round numbers
    """
    
    def __init__(self):
        self.zones: List[Zone] = []
        self.pdh = None
        self.pdl = None
        self.current_date = None
        self.day_high = None
        self.day_low = None
        
    def update_daily(self, dt: datetime, high: float, low: float):
        """Update PDH/PDL at start of new day"""
        if self.current_date != dt.date():
            # Store previous day's high/low
            if self.day_high is not None and self.day_low is not None:
                self.pdh = self.day_high
                self.pdl = self.day_low
                
                # Add as zones
                self.zones.append(Zone('pdh', self.pdh, 0.9, dt))
                self.zones.append(Zone('pdl', self.pdl, 0.9, dt))
            
            self.current_date = dt.date()
            self.day_high = high
            self.day_low = low
        else:
            self.day_high = max(self.day_high, high) if self.day_high else high
            self.day_low = min(self.day_low, low) if self.day_low else low
    
    def detect_swing_points(self, highs: List[float], lows: List[float], 
                           closes: List[float], dt: datetime):
        """Detect swing highs and lows"""
        if len(highs) < 5:
            return
        
        # Swing high: higher than 2 candles before and after
        for i in range(2, len(highs) - 2):
            if (highs[i] > highs[i-1] and highs[i] > highs[i-2] and
                highs[i] > highs[i+1] and highs[i] > highs[i+2]):
                # Check if this swing is already marked
                if not any(abs(z.price - highs[i]) < 5 and z.type == 'swing_high' for z in self.zones):
                    self.zones.append(Zone('swing_high', highs[i], 0.7, dt))
        
        # Swing low
        for i in range(2, len(lows) - 2):
            if (lows[i] < lows[i-1] and lows[i] < lows[i-2] and
                lows[i] < lows[i+1] and lows[i] < lows[i+2]):
                if not any(abs(z.price - lows[i]) < 5 and z.type == 'swing_low' for z in self.zones):
                    self.zones.append(Zone('swing_low', lows[i], 0.7, dt))
    
    def detect_demand_supply_zones(self, opens: List[float], highs: List[float],
                                   lows: List[float], closes: List[float], dt: datetime):
        """
        Detect demand/supply zones:
        - Demand: Consolidation followed by strong up move
        - Supply: Consolidation followed by strong down move
        """
        if len(closes) < 10:
            return
        
        # Look for consolidation (small range) followed by big move
        for i in range(5, len(closes) - 3):
            # Check for consolidation (3-5 candles with small range)
            consol_range = max(highs[i-4:i+1]) - min(lows[i-4:i+1])
            avg_candle = sum(abs(closes[j] - opens[j]) for j in range(i-4, i+1)) / 5
            
            if consol_range < avg_candle * 3:  # Tight consolidation
                # Check for breakout
                if i + 2 < len(closes):
                    move_after = closes[i+2] - closes[i]
                    
                    if move_after > consol_range * 1.5:  # Strong up move = demand zone
                        zone_low = min(lows[i-4:i+1])
                        if not any(abs(z.price - zone_low) < 10 and z.type == 'demand' for z in self.zones):
                            self.zones.append(Zone('demand', zone_low, 0.8, dt))
                    
                    elif move_after < -consol_range * 1.5:  # Strong down move = supply zone
                        zone_high = max(highs[i-4:i+1])
                        if not any(abs(z.price - zone_high) < 10 and z.type == 'supply' for z in self.zones):
                            self.zones.append(Zone('supply', zone_high, 0.8, dt))
    
    def get_nearest_zones(self, price: float, n: int = 5) -> List[Zone]:
        """Get nearest zones to current price"""
        if not self.zones:
            return []
        
        # Sort by distance to price
        sorted_zones = sorted(self.zones, key=lambda z: abs(z.price - price))
        return sorted_zones[:n]
    
    def get_zone_above(self, price: float) -> Optional[Zone]:
        """Get nearest resistance zone above price"""
        above = [z for z in self.zones if z.price > price]
        if above:
            return min(above, key=lambda z: z.price - price)
        return None
    
    def get_zone_below(self, price: float) -> Optional[Zone]:
        """Get nearest support zone below price"""
        below = [z for z in self.zones if z.price < price]
        if below:
            return max(below, key=lambda z: price - z.price)
        return None
    
    def cleanup_old_zones(self, dt: datetime, max_age_days: int = 5):
        """Remove zones older than max_age_days"""
        cutoff = dt - timedelta(days=max_age_days)
        self.zones = [z for z in self.zones if z.timestamp > cutoff or z.type in ['pdh', 'pdl']]


class LiquidityTrapAgent:
    """
    Detects liquidity traps / fake breakouts:
    - Bull trap: Price breaks above resistance, then falls back (short signal)
    - Bear trap: Price breaks below support, then rises back (long signal)
    
    Key insight: Big players hunt retail stop-losses, then reverse
    """
    
    def __init__(self, zone_agent: InstitutionalZoneAgent):
        self.zone_agent = zone_agent
        self.potential_traps: List[LiquidityTrap] = []
        self.confirmed_traps: List[LiquidityTrap] = []
        
    def check_for_trap(self, o: float, h: float, l: float, c: float,
                       prev_h: float, prev_l: float, prev_c: float,
                       dt: datetime) -> Optional[LiquidityTrap]:
        """
        Check if current price action forms a liquidity trap
        """
        
        # Get nearby zones
        zones_above = [z for z in self.zone_agent.zones if z.price > prev_c and z.price < h + 20]
        zones_below = [z for z in self.zone_agent.zones if z.price < prev_c and z.price > l - 20]
        
        # BEAR TRAP: Broke below support but reclaimed (LONG opportunity)
        for zone in zones_below:
            if zone.type in ['pdl', 'swing_low', 'demand']:
                # Price broke below zone
                if l < zone.price:
                    # But closed above it (reclaimed)
                    if c > zone.price:
                        # Strong reversal candle
                        if c > o and (c - l) > (h - c) * 1.5:  # Bullish with strong lower wick
                            trap = LiquidityTrap(
                                type='bear_trap',
                                trap_price=l,
                                reclaim_price=c,
                                zone_broken=zone,
                                timestamp=dt,
                                confirmation=True
                            )
                            self.confirmed_traps.append(trap)
                            return trap
        
        # BULL TRAP: Broke above resistance but fell back (SHORT opportunity)
        for zone in zones_above:
            if zone.type in ['pdh', 'swing_high', 'supply']:
                # Price broke above zone
                if h > zone.price:
                    # But closed below it (rejection)
                    if c < zone.price:
                        # Strong reversal candle
                        if c < o and (h - c) > (c - l) * 1.5:  # Bearish with strong upper wick
                            trap = LiquidityTrap(
                                type='bull_trap',
                                trap_price=h,
                                reclaim_price=c,
                                zone_broken=zone,
                                timestamp=dt,
                                confirmation=True
                            )
                            self.confirmed_traps.append(trap)
                            return trap
        
        return None
    
    def get_recent_traps(self, minutes: int = 30) -> List[LiquidityTrap]:
        """Get traps from last N minutes"""
        cutoff = datetime.now() - timedelta(minutes=minutes)
        return [t for t in self.confirmed_traps if t.timestamp > cutoff]


class ReversalConfirmationAgent:
    """
    Confirms reversal after liquidity trap or at key zone:
    - Engulfing candle
    - Pin bar / Hammer / Shooting star
    - Strong rejection wick
    - Failed breakout with volume
    """
    
    def __init__(self, zone_agent: InstitutionalZoneAgent):
        self.zone_agent = zone_agent
    
    def check_reversal(self, opens: List[float], highs: List[float],
                       lows: List[float], closes: List[float],
                       volumes: List[float], dt: datetime) -> Optional[ReversalSignal]:
        """
        Check for reversal confirmation at current candle
        """
        if len(closes) < 3:
            return None
        
        o, h, l, c = opens[-1], highs[-1], lows[-1], closes[-1]
        prev_o, prev_h, prev_l, prev_c = opens[-2], highs[-2], lows[-2], closes[-2]
        
        candle_body = abs(c - o)
        candle_range = h - l
        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l
        
        avg_volume = sum(volumes[-10:]) / 10 if len(volumes) >= 10 else volumes[-1]
        volume_spike = volumes[-1] > avg_volume * 1.3
        
        signal = None
        
        # Get nearest zones for target calculation
        zone_above = self.zone_agent.get_zone_above(c)
        zone_below = self.zone_agent.get_zone_below(c)
        
        # BULLISH ENGULFING
        if (c > o and  # Green candle
            prev_c < prev_o and  # Previous red candle
            c > prev_o and  # Body engulfs previous
            o < prev_c and
            candle_body > abs(prev_c - prev_o) * 1.2):  # Larger body
            
            if zone_below:  # Near support zone
                stop_loss = min(l, zone_below.price) - 5
                target = zone_above.price if zone_above else c + (c - stop_loss) * 2
                risk = c - stop_loss
                reward = target - c
                
                if risk > 0:
                    signal = ReversalSignal(
                        type='engulfing',
                        direction='long',
                        entry_price=c,
                        stop_loss=stop_loss,
                        target=target,
                        risk_reward=reward / risk,
                        confidence=0.75 + (0.1 if volume_spike else 0)
                    )
        
        # BEARISH ENGULFING
        elif (c < o and  # Red candle
              prev_c > prev_o and  # Previous green candle
              c < prev_o and  # Body engulfs previous
              o > prev_c and
              candle_body > abs(prev_c - prev_o) * 1.2):
            
            if zone_above:  # Near resistance zone
                stop_loss = max(h, zone_above.price) + 5
                target = zone_below.price if zone_below else c - (stop_loss - c) * 2
                risk = stop_loss - c
                reward = c - target
                
                if risk > 0:
                    signal = ReversalSignal(
                        type='engulfing',
                        direction='short',
                        entry_price=c,
                        stop_loss=stop_loss,
                        target=target,
                        risk_reward=reward / risk,
                        confidence=0.75 + (0.1 if volume_spike else 0)
                    )
        
        # BULLISH PIN BAR / HAMMER
        elif (lower_wick > candle_body * 2 and  # Long lower wick
              upper_wick < candle_body * 0.5 and  # Short upper wick
              candle_range > 0):
            
            if zone_below and abs(l - zone_below.price) < 20:  # Near support
                stop_loss = l - 5
                target = zone_above.price if zone_above else c + (c - stop_loss) * 2
                risk = c - stop_loss
                reward = target - c
                
                if risk > 0:
                    signal = ReversalSignal(
                        type='pin_bar',
                        direction='long',
                        entry_price=c,
                        stop_loss=stop_loss,
                        target=target,
                        risk_reward=reward / risk,
                        confidence=0.70 + (0.1 if volume_spike else 0)
                    )
        
        # BEARISH PIN BAR / SHOOTING STAR
        elif (upper_wick > candle_body * 2 and  # Long upper wick
              lower_wick < candle_body * 0.5 and  # Short lower wick
              candle_range > 0):
            
            if zone_above and abs(h - zone_above.price) < 20:  # Near resistance
                stop_loss = h + 5
                target = zone_below.price if zone_below else c - (stop_loss - c) * 2
                risk = stop_loss - c
                reward = c - target
                
                if risk > 0:
                    signal = ReversalSignal(
                        type='pin_bar',
                        direction='short',
                        entry_price=c,
                        stop_loss=stop_loss,
                        target=target,
                        risk_reward=reward / risk,
                        confidence=0.70 + (0.1 if volume_spike else 0)
                    )
        
        # REJECTION WICK AT ZONE
        elif candle_range > 0:
            # Bullish rejection at support
            if zone_below and l <= zone_below.price and c > zone_below.price:
                if lower_wick > candle_range * 0.5:  # Strong rejection
                    stop_loss = l - 5
                    target = zone_above.price if zone_above else c + (c - stop_loss) * 2
                    risk = c - stop_loss
                    reward = target - c
                    
                    if risk > 0:
                        signal = ReversalSignal(
                            type='rejection_wick',
                            direction='long',
                            entry_price=c,
                            stop_loss=stop_loss,
                            target=target,
                            risk_reward=reward / risk,
                            confidence=0.65
                        )
            
            # Bearish rejection at resistance
            elif zone_above and h >= zone_above.price and c < zone_above.price:
                if upper_wick > candle_range * 0.5:  # Strong rejection
                    stop_loss = h + 5
                    target = zone_below.price if zone_below else c - (stop_loss - c) * 2
                    risk = stop_loss - c
                    reward = c - target
                    
                    if risk > 0:
                        signal = ReversalSignal(
                            type='rejection_wick',
                            direction='short',
                            entry_price=c,
                            stop_loss=stop_loss,
                            target=target,
                            risk_reward=reward / risk,
                            confidence=0.65
                        )
        
        # Filter: Only take signals with good risk-reward
        if signal and signal.risk_reward < 1.5:
            return None
        
        return signal


class StockLearnersOrchestrator:
    """
    Orchestrates the Gautam Jha / Stock Learners strategy:
    1. Zone Agent marks institutional levels
    2. Trap Agent detects liquidity hunts
    3. Reversal Agent confirms entry
    4. Final decision with proper risk management
    """
    
    def __init__(self):
        self.zone_agent = InstitutionalZoneAgent()
        self.trap_agent = LiquidityTrapAgent(self.zone_agent)
        self.reversal_agent = ReversalConfirmationAgent(self.zone_agent)
        
    def process_candle(self, opens: List[float], highs: List[float],
                       lows: List[float], closes: List[float],
                       volumes: List[float], dt: datetime) -> Optional[ReversalSignal]:
        """
        Process a candle through all agents and return trade signal if valid
        """
        if len(closes) < 10:
            return None
        
        o, h, l, c = opens[-1], highs[-1], lows[-1], closes[-1]
        prev_o, prev_h, prev_l, prev_c = opens[-2], highs[-2], lows[-2], closes[-2]
        
        # Update zones
        self.zone_agent.update_daily(dt, h, l)
        self.zone_agent.detect_swing_points(highs[-20:], lows[-20:], closes[-20:], dt)
        self.zone_agent.detect_demand_supply_zones(opens[-15:], highs[-15:], lows[-15:], closes[-15:], dt)
        
        # Check for liquidity trap
        trap = self.trap_agent.check_for_trap(o, h, l, c, prev_h, prev_l, prev_c, dt)
        
        # Check for reversal confirmation
        reversal = self.reversal_agent.check_reversal(opens, highs, lows, closes, volumes, dt)
        
        # Decision logic
        if trap and trap.confirmation:
            # Strong signal: Trap confirmed
            if trap.type == 'bear_trap':
                # Create long signal
                zone_above = self.zone_agent.get_zone_above(c)
                stop_loss = trap.trap_price - 5
                target = zone_above.price if zone_above else c + (c - stop_loss) * 2
                risk = c - stop_loss
                
                if risk > 0:
                    return ReversalSignal(
                        type='liquidity_trap',
                        direction='long',
                        entry_price=c,
                        stop_loss=stop_loss,
                        target=target,
                        risk_reward=(target - c) / risk,
                        confidence=0.85
                    )
            
            elif trap.type == 'bull_trap':
                # Create short signal
                zone_below = self.zone_agent.get_zone_below(c)
                stop_loss = trap.trap_price + 5
                target = zone_below.price if zone_below else c - (stop_loss - c) * 2
                risk = stop_loss - c
                
                if risk > 0:
                    return ReversalSignal(
                        type='liquidity_trap',
                        direction='short',
                        entry_price=c,
                        stop_loss=stop_loss,
                        target=target,
                        risk_reward=(c - target) / risk,
                        confidence=0.85
                    )
        
        # If no trap, check for reversal at zone
        if reversal and reversal.confidence >= 0.65:
            return reversal
        
        return None


class StockLearnersBacktest:
    """
    Backtest the Stock Learners strategy with real Kite data
    """
    
    def __init__(self, api_key: str, access_token: str):
        self.kite = KiteConnect(api_key=api_key)
        self.kite.set_access_token(access_token)
        
        self.initial_capital = 500000
        self.capital = self.initial_capital
        
        # CONSERVATIVE risk per Gautam Jha style
        self.risk_per_trade = 0.01  # 1% risk per trade
        self.max_daily_loss = 0.03  # 3% max daily loss
        self.daily_target = 0.05   # 5% daily target (realistic)
        
        self.lot_sizes = {'NIFTY': 50, 'BANKNIFTY': 15}
        
        self.orchestrator = StockLearnersOrchestrator()
        
        self.spot_cache = {}
        self.options_cache = {}
        
    def get_trading_index(self, dt: datetime) -> Optional[str]:
        """Get trading index based on day"""
        day = dt.weekday()
        if day in [0, 1]:  # Mon, Tue
            return 'NIFTY'
        elif day in [2, 3]:  # Wed, Thu
            return 'BANKNIFTY'
        return None  # Friday, Weekend
    
    def load_data(self):
        """Load spot and options data"""
        print("Loading data from Kite...")
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=60)
        
        # Load spot data
        self.spot_cache['NIFTY'] = self.kite.historical_data(
            256265, start_date, end_date, '5minute'
        )
        self.spot_cache['BANKNIFTY'] = self.kite.historical_data(
            260105, start_date, end_date, '5minute'
        )
        
        print(f"  NIFTY: {len(self.spot_cache['NIFTY'])} candles")
        print(f"  BANKNIFTY: {len(self.spot_cache['BANKNIFTY'])} candles")
        
        # Load options
        instruments = self.kite.instruments('NFO')
        
        for index in ['NIFTY', 'BANKNIFTY']:
            opts = [i for i in instruments if i['name'] == index and i['instrument_type'] in ['CE', 'PE']]
            expiries = sorted(set(i['expiry'] for i in opts))
            
            if not expiries:
                continue
            
            target_expiry = expiries[min(1, len(expiries)-1)]
            spot_price = self.spot_cache[index][-1]['close']
            
            if index == 'NIFTY':
                atm = round(spot_price / 50) * 50
                strikes = range(int(atm - 300), int(atm + 300), 50)
            else:
                atm = round(spot_price / 100) * 100
                strikes = range(int(atm - 1000), int(atm + 1000), 100)
            
            loaded = 0
            for strike in strikes:
                for opt_type in ['CE', 'PE']:
                    opt = [i for i in opts if i['strike'] == strike and 
                           i['instrument_type'] == opt_type and i['expiry'] == target_expiry]
                    if opt:
                        try:
                            data = self.kite.historical_data(
                                opt[0]['instrument_token'], start_date, end_date, '5minute'
                            )
                            if data:
                                df = pd.DataFrame(data)
                                df['datetime'] = pd.to_datetime(df['date']).dt.tz_localize(None)
                                self.options_cache[(index, strike, opt_type)] = df
                                loaded += 1
                        except:
                            pass
            
            print(f"  {index} options: {loaded} contracts")
    
    def run_backtest(self) -> Dict:
        """Run the Stock Learners backtest"""
        
        print("=" * 80)
        print("STOCK LEARNERS / GAUTAM JHA STYLE BACKTEST")
        print("Institutional Zones + Liquidity Traps + Reversal Confirmation")
        print("NIFTY: Mon/Tue | BANKNIFTY: Wed/Thu | Friday: No Trade")
        print("=" * 80)
        
        self.load_data()
        
        trades = []
        daily_pnl = {}
        
        position = None
        entry_data = None
        lots = 0
        
        # Data arrays per index
        data = {
            'NIFTY': {'opens': [], 'highs': [], 'lows': [], 'closes': [], 'volumes': []},
            'BANKNIFTY': {'opens': [], 'highs': [], 'lows': [], 'closes': [], 'volumes': []},
        }
        
        # Orchestrators per index
        orchestrators = {
            'NIFTY': StockLearnersOrchestrator(),
            'BANKNIFTY': StockLearnersOrchestrator(),
        }
        
        current_date = None
        daily_pnl_val = 0
        daily_trades = 0
        last_trade_time = None
        daily_target_hit = False
        daily_loss_hit = False
        
        # Build BANKNIFTY index for lookup
        bn_df = pd.DataFrame(self.spot_cache['BANKNIFTY'])
        bn_df['datetime'] = pd.to_datetime(bn_df['date']).dt.tz_localize(None)
        bn_df = bn_df.set_index('datetime')
        
        print("\nRunning Stock Learners strategy...")
        print("-" * 80)
        
        for candle in self.spot_cache['NIFTY'][50:]:
            ts = candle['date']
            if hasattr(ts, 'tzinfo') and ts.tzinfo:
                ts = ts.replace(tzinfo=None)
            
            candle_date = ts.date()
            candle_time = ts.time()
            
            index = self.get_trading_index(ts)
            
            # New day
            if current_date != candle_date:
                if current_date and daily_trades > 0:
                    daily_pnl[str(current_date)] = daily_pnl_val
                    pnl_pct = daily_pnl_val / self.initial_capital * 100
                    day_name = current_date.strftime('%a')
                    marker = ' 🎯' if pnl_pct >= 5 else (' ✅' if pnl_pct >= 2 else '')
                    if daily_loss_hit:
                        marker = ' ❌'
                    idx = self.get_trading_index(datetime.combine(current_date, dt_time(10, 0)))
                    print(f"{current_date} ({day_name}) [{idx}]: {daily_trades} trades, P&L ₹{daily_pnl_val:,.0f} ({pnl_pct:+.1f}%){marker}")
                
                current_date = candle_date
                daily_pnl_val = 0
                daily_trades = 0
                daily_target_hit = False
                daily_loss_hit = False
            
            # Skip Friday / weekend
            if index is None:
                continue
            
            # Skip if daily limits hit
            if daily_target_hit or daily_loss_hit:
                continue
            
            if candle_time < dt_time(9, 20) or candle_time > dt_time(15, 15):
                continue
            
            # Get correct candle for index
            if index == 'BANKNIFTY':
                try:
                    bn_candle = bn_df.loc[ts]
                    o, h, l, c = bn_candle['open'], bn_candle['high'], bn_candle['low'], bn_candle['close']
                    v = bn_candle.get('volume', 1)
                except:
                    continue
            else:
                o, h, l, c = candle['open'], candle['high'], candle['low'], candle['close']
                v = candle.get('volume', 1)
            
            # Update data arrays
            d = data[index]
            d['opens'].append(o)
            d['highs'].append(h)
            d['lows'].append(l)
            d['closes'].append(c)
            d['volumes'].append(v)
            
            if len(d['closes']) > 100:
                d['opens'].pop(0)
                d['highs'].pop(0)
                d['lows'].pop(0)
                d['closes'].pop(0)
                d['volumes'].pop(0)
            
            lot_size = self.lot_sizes[index]
            gap = 50 if index == 'NIFTY' else 100
            atm = round(c / gap) * gap
            
            # ============================================
            # EXIT LOGIC
            # ============================================
            if position and entry_data and entry_data['index'] == index:
                key = (entry_data['index'], entry_data['strike'], entry_data['opt_type'])
                
                if key in self.options_cache:
                    opt_df = self.options_cache[key]
                    curr = opt_df[opt_df['datetime'] >= ts].head(1)
                    
                    if not curr.empty:
                        curr_prem = curr.iloc[0]['close']
                        pnl = (curr_prem - entry_data['premium']) * lot_size * lots
                        
                        # Calculate based on original risk
                        should_exit = False
                        exit_reason = ''
                        
                        # Target hit
                        if entry_data['direction'] == 'long':
                            if c >= entry_data['target']:
                                should_exit = True
                                exit_reason = 'target'
                        else:
                            if c <= entry_data['target']:
                                should_exit = True
                                exit_reason = 'target'
                        
                        # Stop loss hit
                        if entry_data['direction'] == 'long':
                            if c <= entry_data['stop_loss']:
                                should_exit = True
                                exit_reason = 'stoploss'
                        else:
                            if c >= entry_data['stop_loss']:
                                should_exit = True
                                exit_reason = 'stoploss'
                        
                        # EOD exit
                        if candle_time >= dt_time(15, 10):
                            should_exit = True
                            exit_reason = 'eod'
                        
                        # Trail after 50% of target
                        target_dist = abs(entry_data['target'] - entry_data['entry'])
                        current_dist = abs(c - entry_data['entry'])
                        if current_dist >= target_dist * 0.5:
                            entry_data['trailing'] = True
                            if 'trail_high' not in entry_data:
                                entry_data['trail_high'] = c if entry_data['direction'] == 'long' else c
                            else:
                                if entry_data['direction'] == 'long':
                                    entry_data['trail_high'] = max(entry_data['trail_high'], c)
                                    # Trail stop at 50% giveback
                                    if c < entry_data['trail_high'] - (entry_data['trail_high'] - entry_data['entry']) * 0.5:
                                        should_exit = True
                                        exit_reason = 'trail'
                                else:
                                    entry_data['trail_high'] = min(entry_data['trail_high'], c)
                                    if c > entry_data['trail_high'] + (entry_data['entry'] - entry_data['trail_high']) * 0.5:
                                        should_exit = True
                                        exit_reason = 'trail'
                        
                        if should_exit:
                            trades.append({
                                'time': entry_data['time'],
                                'exit_time': ts,
                                'index': index,
                                'strike': entry_data['strike'],
                                'type': entry_data['opt_type'],
                                'entry': entry_data['premium'],
                                'exit': curr_prem,
                                'lots': lots,
                                'pnl': pnl,
                                'signal': entry_data['signal'],
                                'direction': entry_data['direction'],
                                'exit_reason': exit_reason,
                            })
                            
                            daily_pnl_val += pnl
                            self.capital += pnl
                            daily_trades += 1
                            position = None
                            entry_data = None
                            last_trade_time = ts
                            
                            if daily_pnl_val >= self.initial_capital * self.daily_target:
                                daily_target_hit = True
                            if daily_pnl_val <= -self.initial_capital * self.max_daily_loss:
                                daily_loss_hit = True
            
            # ============================================
            # ENTRY LOGIC - Stock Learners Style
            # ============================================
            if position is None and candle_time >= dt_time(9, 30) and candle_time < dt_time(14, 30):
                if len(d['closes']) < 20:
                    continue
                
                # Cooldown
                if last_trade_time and (ts - last_trade_time).total_seconds() < 300:
                    continue
                
                # Get signal from orchestrator
                signal = orchestrators[index].process_candle(
                    d['opens'], d['highs'], d['lows'], d['closes'], d['volumes'], ts
                )
                
                if signal and signal.risk_reward >= 1.5 and signal.confidence >= 0.65:
                    opt_type = 'CE' if signal.direction == 'long' else 'PE'
                    key = (index, atm, opt_type)
                    
                    if key in self.options_cache:
                        opt_df = self.options_cache[key]
                        entry_opt = opt_df[opt_df['datetime'] >= ts].head(1)
                        
                        if not entry_opt.empty:
                            entry_prem = entry_opt.iloc[0]['close']
                            
                            # CONSERVATIVE position sizing: 1% risk
                            risk_amount = self.initial_capital * self.risk_per_trade
                            
                            # Calculate lots based on stop loss distance
                            sl_distance = abs(signal.entry_price - signal.stop_loss)
                            # Rough option delta estimate
                            delta = 0.5  # ATM option
                            option_sl_points = sl_distance * delta
                            
                            if option_sl_points > 0:
                                lots = max(1, min(int(risk_amount / (option_sl_points * lot_size)), 10))
                            else:
                                lots = 1
                            
                            position = signal.direction
                            entry_data = {
                                'time': ts,
                                'index': index,
                                'strike': atm,
                                'opt_type': opt_type,
                                'premium': entry_prem,
                                'signal': signal.type,
                                'direction': signal.direction,
                                'entry': signal.entry_price,
                                'stop_loss': signal.stop_loss,
                                'target': signal.target,
                                'risk_reward': signal.risk_reward,
                                'confidence': signal.confidence,
                                'trailing': False,
                            }
        
        # Final day
        if current_date and daily_trades > 0:
            daily_pnl[str(current_date)] = daily_pnl_val
            print(f"{current_date}: {daily_trades} trades, P&L ₹{daily_pnl_val:,.0f}")
        
        return self._compile_results(trades, daily_pnl)
    
    def _compile_results(self, trades: List[Dict], daily_pnl: Dict) -> Dict:
        """Compile and display results"""
        
        print("\n" + "=" * 80)
        print("STOCK LEARNERS STRATEGY RESULTS")
        print("=" * 80)
        
        if not trades:
            print("No trades executed")
            return {"error": "No trades"}
        
        trades_df = pd.DataFrame(trades)
        total_pnl = trades_df['pnl'].sum()
        wins = len(trades_df[trades_df['pnl'] > 0])
        losses = len(trades_df[trades_df['pnl'] <= 0])
        
        avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if wins > 0 else 0
        avg_loss = trades_df[trades_df['pnl'] <= 0]['pnl'].mean() if losses > 0 else 0
        
        gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
        gross_loss = abs(trades_df[trades_df['pnl'] <= 0]['pnl'].sum())
        pf = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        
        daily_returns = list(daily_pnl.values())
        trading_days = len([d for d in daily_returns if d != 0])
        target_5 = sum(1 for p in daily_returns if p >= self.initial_capital * 0.05)
        target_2 = sum(1 for p in daily_returns if p >= self.initial_capital * 0.02)
        profitable = sum(1 for p in daily_returns if p > 0)
        
        print(f"""
╔════════════════════════════════════════════════════════════════════════════════╗
║                        STOCK LEARNERS PERFORMANCE                               ║
╠════════════════════════════════════════════════════════════════════════════════╣
║  Initial Capital:        ₹{self.initial_capital:>14,}                                   ║
║  Final Capital:          ₹{self.capital:>14,.0f}                                   ║
║  Total P&L:              ₹{total_pnl:>14,.0f}                                   ║
║  Return:                 {total_pnl/self.initial_capital*100:>14.2f}%                                   ║
╠════════════════════════════════════════════════════════════════════════════════╣
║  Trading Days:           {trading_days:>14}                                   ║
║  5%+ Days:               {target_5:>14} ({target_5/max(1,trading_days)*100:.0f}%)                            ║
║  2%+ Days:               {target_2:>14} ({target_2/max(1,trading_days)*100:.0f}%)                            ║
║  Profitable Days:        {profitable:>14} ({profitable/max(1,trading_days)*100:.0f}%)                            ║
╠════════════════════════════════════════════════════════════════════════════════╣
║  Total Trades:           {len(trades_df):>14}                                   ║
║  Win Rate:               {wins/len(trades_df)*100:>14.1f}%                                   ║
║  Profit Factor:          {pf:>14.2f}                                   ║
║  Avg Win:                ₹{avg_win:>14,.0f}                                   ║
║  Avg Loss:               ₹{avg_loss:>14,.0f}                                   ║
╚════════════════════════════════════════════════════════════════════════════════╝
""")
        
        # By Signal Type
        print("💡 BY SIGNAL TYPE:")
        by_sig = trades_df.groupby('signal').agg({
            'pnl': ['count', 'sum', lambda x: (x > 0).sum()]
        })
        by_sig.columns = ['Trades', 'P&L', 'Wins']
        for sig, row in by_sig.iterrows():
            wr = row['Wins'] / row['Trades'] * 100 if row['Trades'] > 0 else 0
            emoji = '✅' if row['P&L'] > 0 else '❌'
            print(f"   {emoji} {sig:<18} {int(row['Trades']):>3} trades  {wr:>4.0f}% win  ₹{row['P&L']:>10,.0f}")
        
        # By Index
        print("\n📊 BY INDEX:")
        by_idx = trades_df.groupby('index').agg({
            'pnl': ['count', 'sum', lambda x: (x > 0).sum()]
        })
        by_idx.columns = ['Trades', 'P&L', 'Wins']
        for idx, row in by_idx.iterrows():
            wr = row['Wins'] / row['Trades'] * 100 if row['Trades'] > 0 else 0
            emoji = '✅' if row['P&L'] > 0 else '❌'
            print(f"   {emoji} {idx:<12} {int(row['Trades']):>3} trades  {wr:>4.0f}% win  ₹{row['P&L']:>10,.0f}")
        
        # By Day
        print("\n📅 BY DAY OF WEEK:")
        trades_df['day'] = pd.to_datetime(trades_df['time']).dt.day_name()
        by_day = trades_df.groupby('day').agg({
            'pnl': ['count', 'sum', lambda x: (x > 0).sum()]
        })
        by_day.columns = ['Trades', 'P&L', 'Wins']
        for day in ['Monday', 'Tuesday', 'Wednesday', 'Thursday']:
            if day in by_day.index:
                row = by_day.loc[day]
                wr = row['Wins'] / row['Trades'] * 100 if row['Trades'] > 0 else 0
                idx_for_day = 'NIFTY' if day in ['Monday', 'Tuesday'] else 'BANKNIFTY'
                emoji = '✅' if row['P&L'] > 0 else '❌'
                print(f"   {emoji} {day:<12} ({idx_for_day:<10}) {int(row['Trades']):>3} trades  {wr:>4.0f}% win  ₹{row['P&L']:>10,.0f}")
        
        # Top Days
        print("\n🏆 TOP 5 DAYS:")
        sorted_days = sorted([(k, v) for k, v in daily_pnl.items()], 
                            key=lambda x: x[1], reverse=True)[:5]
        for d, p in sorted_days:
            print(f"   {d}: ₹{p:>10,.0f} ({p/self.initial_capital*100:+.2f}%)")
        
        # Risk metrics
        if daily_returns:
            avg_daily = sum(daily_returns) / len(daily_returns)
            print(f"\n💡 REALISTIC EXPECTATIONS:")
            print(f"   Average Daily P&L: ₹{avg_daily:,.0f} ({avg_daily/self.initial_capital*100:.2f}%)")
            print(f"   Projected Monthly: ₹{avg_daily*22:,.0f} ({avg_daily*22/self.initial_capital*100:.1f}%)")
        
        return {
            'total_pnl': total_pnl,
            'return_pct': total_pnl / self.initial_capital * 100,
            'trades': len(trades_df),
            'win_rate': wins / len(trades_df) * 100,
            'profit_factor': pf,
        }


def main():
    """Run the Stock Learners backtest"""
    
    api_key = os.getenv("KITE_API_KEY", "5ez5dl2gxcbuskpm")
    access_token = os.getenv("KITE_ACCESS_TOKEN", "uylarTo0gSRxAtWyugFu2ejUI3wm8r33")
    
    if not access_token:
        print("ERROR: KITE_ACCESS_TOKEN not set")
        return
    
    backtest = StockLearnersBacktest(api_key, access_token)
    results = backtest.run_backtest()
    
    return results


if __name__ == "__main__":
    main()
