"""
Ultra-Aggressive Weekly Expiry Strategy with Agentic Setup

Key Features:
- Weekly expiry options for maximum leverage (theta decay works FOR us on expiry day)
- Day-based index switching: 
  * Monday & Tuesday: NIFTY
  * Wednesday & Thursday: SENSEX (BANKEX/BANKNIFTY)
  * Friday: No trade
- Multi-agent consensus for high-conviction entries
- Aggressive position sizing for 10%+ daily target

Risk Warning: This is an extremely high-risk strategy designed for maximum returns.
Capital preservation is secondary to profit maximization.
"""

import os
import sys
from datetime import datetime, timedelta, time as dt_time, date
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import pandas as pd
import numpy as np

# Add parent to path
sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from kiteconnect import KiteConnect
from dotenv import load_dotenv

load_dotenv()


class TradingDay(Enum):
    """Which index to trade based on day"""
    MONDAY = "NIFTY"
    TUESDAY = "NIFTY"
    WEDNESDAY = "BANKNIFTY"
    THURSDAY = "BANKNIFTY"
    FRIDAY = None  # No trade


@dataclass
class AgentSignal:
    """Signal from a trading agent"""
    agent_name: str
    direction: str  # 'long', 'short', 'neutral'
    confidence: float  # 0-1
    signal_type: str
    reasoning: str


@dataclass
class ConsensusResult:
    """Multi-agent consensus"""
    direction: str
    overall_confidence: float
    signals: List[AgentSignal]
    should_trade: bool
    setup_type: str


class MarketAnalystAgent:
    """Analyzes market regime and trend"""
    
    def analyze(self, prices: List[float], ema_9: float, ema_20: float, 
                ema_50: float, rsi: float, momentum: float) -> AgentSignal:
        
        # Determine regime
        trend_up = ema_9 > ema_20 > ema_50
        trend_down = ema_9 < ema_20 < ema_50
        
        if trend_up and rsi > 50 and momentum > 0:
            direction = 'long'
            confidence = min(0.9, 0.5 + (rsi - 50) / 100 + momentum / 2)
            regime = "STRONG_UPTREND"
        elif trend_down and rsi < 50 and momentum < 0:
            direction = 'short'
            confidence = min(0.9, 0.5 + (50 - rsi) / 100 + abs(momentum) / 2)
            regime = "STRONG_DOWNTREND"
        elif ema_9 > ema_20:
            direction = 'long'
            confidence = 0.5 + (rsi - 50) / 200
            regime = "MILD_UPTREND"
        elif ema_9 < ema_20:
            direction = 'short'
            confidence = 0.5 + (50 - rsi) / 200
            regime = "MILD_DOWNTREND"
        else:
            direction = 'neutral'
            confidence = 0.3
            regime = "SIDEWAYS"
        
        return AgentSignal(
            agent_name="MarketAnalyst",
            direction=direction,
            confidence=max(0, min(1, confidence)),
            signal_type=regime,
            reasoning=f"EMA alignment: {regime}, RSI: {rsi:.1f}, Mom: {momentum:.2f}%"
        )


class PatternRecognitionAgent:
    """Detects chart patterns and candlestick formations"""
    
    def analyze(self, prices: List[float], highs: List[float], lows: List[float],
                opens: List[float], current_close: float, current_open: float,
                current_high: float, current_low: float) -> AgentSignal:
        
        if len(prices) < 10:
            return AgentSignal("PatternRecognition", "neutral", 0.3, "NO_PATTERN", "Insufficient data")
        
        # Bullish patterns
        bullish_engulfing = (
            current_close > current_open and
            prices[-2] < opens[-2] if len(opens) > 1 else False and
            current_close > opens[-2] if len(opens) > 1 else False and
            current_open < prices[-2]
        )
        
        hammer = (
            (current_high - current_low) > 0 and
            (current_close - current_low) / (current_high - current_low) > 0.6 and
            (current_high - max(current_open, current_close)) / (current_high - current_low) < 0.2
        )
        
        # Bearish patterns
        bearish_engulfing = (
            current_close < current_open and
            prices[-2] > opens[-2] if len(opens) > 1 else False and
            current_close < opens[-2] if len(opens) > 1 else False and
            current_open > prices[-2]
        )
        
        shooting_star = (
            (current_high - current_low) > 0 and
            (current_high - max(current_open, current_close)) / (current_high - current_low) > 0.6 and
            (min(current_open, current_close) - current_low) / (current_high - current_low) < 0.2
        )
        
        # Breakout detection
        recent_high = max(highs[-10:]) if len(highs) >= 10 else current_high
        recent_low = min(lows[-10:]) if len(lows) >= 10 else current_low
        
        breakout_up = current_close > recent_high
        breakout_down = current_close < recent_low
        
        if bullish_engulfing or (hammer and current_close > prices[-2]):
            return AgentSignal(
                "PatternRecognition", "long", 0.75,
                "BULLISH_ENGULFING" if bullish_engulfing else "HAMMER",
                "Bullish reversal pattern detected"
            )
        elif bearish_engulfing or (shooting_star and current_close < prices[-2]):
            return AgentSignal(
                "PatternRecognition", "short", 0.75,
                "BEARISH_ENGULFING" if bearish_engulfing else "SHOOTING_STAR",
                "Bearish reversal pattern detected"
            )
        elif breakout_up:
            return AgentSignal(
                "PatternRecognition", "long", 0.7,
                "BREAKOUT_UP", f"Price broke above {recent_high:.0f}"
            )
        elif breakout_down:
            return AgentSignal(
                "PatternRecognition", "short", 0.7,
                "BREAKOUT_DOWN", f"Price broke below {recent_low:.0f}"
            )
        
        return AgentSignal("PatternRecognition", "neutral", 0.4, "NO_PATTERN", "No clear pattern")


class MomentumAgent:
    """Analyzes momentum and RSI extremes"""
    
    def analyze(self, prices: List[float], rsi: float, momentum_3: float,
                momentum_5: float, volume_spike: bool) -> AgentSignal:
        
        # RSI extremes - strongest signals
        if rsi < 20:
            return AgentSignal(
                "MomentumAgent", "long", 0.85,
                "RSI_OVERSOLD", f"RSI at extreme oversold: {rsi:.1f}"
            )
        elif rsi > 80:
            return AgentSignal(
                "MomentumAgent", "short", 0.85,
                "RSI_OVERBOUGHT", f"RSI at extreme overbought: {rsi:.1f}"
            )
        
        # Strong momentum with volume
        if momentum_3 > 0.2 and volume_spike:
            return AgentSignal(
                "MomentumAgent", "long", 0.75,
                "STRONG_MOMENTUM_UP", f"Strong upward momentum: {momentum_3:.2f}% with volume"
            )
        elif momentum_3 < -0.2 and volume_spike:
            return AgentSignal(
                "MomentumAgent", "short", 0.75,
                "STRONG_MOMENTUM_DOWN", f"Strong downward momentum: {momentum_3:.2f}% with volume"
            )
        
        # Moderate momentum
        if momentum_3 > 0.1:
            return AgentSignal(
                "MomentumAgent", "long", 0.55,
                "MOMENTUM_UP", f"Upward momentum: {momentum_3:.2f}%"
            )
        elif momentum_3 < -0.1:
            return AgentSignal(
                "MomentumAgent", "short", 0.55,
                "MOMENTUM_DOWN", f"Downward momentum: {momentum_3:.2f}%"
            )
        
        return AgentSignal("MomentumAgent", "neutral", 0.4, "NO_MOMENTUM", "No clear momentum")


class EMAStrategyAgent:
    """9/20 EMA crossover strategy"""
    
    def __init__(self):
        self.prev_ema_9 = None
        self.prev_ema_20 = None
    
    def analyze(self, ema_9: float, ema_20: float, current_price: float,
                momentum: float) -> AgentSignal:
        
        signal = AgentSignal("EMAStrategy", "neutral", 0.4, "NO_CROSS", "No EMA crossover")
        
        if self.prev_ema_9 is not None and self.prev_ema_20 is not None:
            # Bullish crossover
            if self.prev_ema_9 <= self.prev_ema_20 and ema_9 > ema_20:
                if current_price > ema_9 and momentum > 0.05:
                    signal = AgentSignal(
                        "EMAStrategy", "long", 0.80,
                        "EMA_BULLISH_CROSS", f"9 EMA crossed above 20 EMA, price {current_price:.0f} > EMA9 {ema_9:.0f}"
                    )
            # Bearish crossover
            elif self.prev_ema_9 >= self.prev_ema_20 and ema_9 < ema_20:
                if current_price < ema_9 and momentum < -0.05:
                    signal = AgentSignal(
                        "EMAStrategy", "short", 0.80,
                        "EMA_BEARISH_CROSS", f"9 EMA crossed below 20 EMA, price {current_price:.0f} < EMA9 {ema_9:.0f}"
                    )
        
        # Store for next iteration
        self.prev_ema_9 = ema_9
        self.prev_ema_20 = ema_20
        
        return signal


class AgentOrchestrator:
    """Orchestrates multi-agent consensus for trading decisions"""
    
    def __init__(self):
        self.market_analyst = MarketAnalystAgent()
        self.pattern_agent = PatternRecognitionAgent()
        self.momentum_agent = MomentumAgent()
        self.ema_agent = EMAStrategyAgent()
        
        # Agent weights for consensus
        self.weights = {
            "MarketAnalyst": 1.0,
            "PatternRecognition": 1.3,  # Patterns are high value
            "MomentumAgent": 1.2,       # Momentum important for weekly expiry
            "EMAStrategy": 1.5,         # EMA crossover is primary signal
        }
    
    def get_consensus(self, prices: List[float], highs: List[float], lows: List[float],
                      opens: List[float], volumes: List[float], current_candle: dict,
                      ema_9: float, ema_20: float, ema_50: float, rsi: float) -> ConsensusResult:
        
        c = current_candle['close']
        o = current_candle['open']
        h = current_candle['high']
        l = current_candle['low']
        v = current_candle.get('volume', 0)
        
        # Calculate momentum
        momentum_3 = (c - prices[-3]) / prices[-3] * 100 if len(prices) >= 3 else 0
        momentum_5 = (c - prices[-5]) / prices[-5] * 100 if len(prices) >= 5 else 0
        momentum = (c - prices[0]) / prices[0] * 100 if len(prices) > 0 else 0
        
        # Volume spike
        avg_vol = sum(volumes) / len(volumes) if volumes else v
        volume_spike = v > avg_vol * 1.5
        
        # Collect signals from all agents
        signals = [
            self.market_analyst.analyze(prices, ema_9, ema_20, ema_50, rsi, momentum),
            self.pattern_agent.analyze(prices, highs, lows, opens, c, o, h, l),
            self.momentum_agent.analyze(prices, rsi, momentum_3, momentum_5, volume_spike),
            self.ema_agent.analyze(ema_9, ema_20, c, momentum_3),
        ]
        
        # Calculate weighted consensus
        long_score = 0
        short_score = 0
        total_weight = 0
        
        for signal in signals:
            weight = self.weights.get(signal.agent_name, 1.0)
            total_weight += weight
            
            if signal.direction == 'long':
                long_score += signal.confidence * weight
            elif signal.direction == 'short':
                short_score += signal.confidence * weight
        
        # Normalize
        if total_weight > 0:
            long_score /= total_weight
            short_score /= total_weight
        
        # Determine direction
        if long_score > short_score and long_score > 0.5:
            direction = 'long'
            confidence = long_score
        elif short_score > long_score and short_score > 0.5:
            direction = 'short'
            confidence = short_score
        else:
            direction = 'neutral'
            confidence = max(long_score, short_score)
        
        # Find primary setup type
        best_signal = max(signals, key=lambda s: s.confidence if s.direction == direction else 0)
        
        # Should trade? Need high confidence for aggressive strategy
        should_trade = (
            direction != 'neutral' and
            confidence >= 0.55 and  # Lower threshold for more trades
            sum(1 for s in signals if s.direction == direction) >= 2  # At least 2 agents agree
        )
        
        return ConsensusResult(
            direction=direction,
            overall_confidence=confidence,
            signals=signals,
            should_trade=should_trade,
            setup_type=best_signal.signal_type
        )


class WeeklyExpiryBacktest:
    """
    Ultra-aggressive weekly expiry backtest with agentic setup
    """
    
    def __init__(self, api_key: str, access_token: str):
        self.kite = KiteConnect(api_key=api_key)
        self.kite.set_access_token(access_token)
        
        self.initial_capital = 500000
        self.capital = self.initial_capital
        
        # Aggressive settings
        self.risk_per_trade = 0.12  # 12% risk per trade
        self.daily_target = 0.10   # 10% daily target
        self.max_daily_loss = 0.08 # 8% max daily loss
        
        # Lot sizes
        self.lot_sizes = {
            "NIFTY": 50,
            "BANKNIFTY": 15,
        }
        
        # Agent orchestrator
        self.orchestrator = AgentOrchestrator()
        
        # Data caches
        self.spot_cache = {}
        self.options_cache = {}
        
    def get_trading_index(self, dt: datetime) -> Optional[str]:
        """Get which index to trade based on day of week"""
        day = dt.weekday()
        day_map = {
            0: "NIFTY",      # Monday
            1: "NIFTY",      # Tuesday
            2: "BANKNIFTY",  # Wednesday
            3: "BANKNIFTY",  # Thursday
            4: None,         # Friday - No trade
            5: None,         # Saturday
            6: None,         # Sunday
        }
        return day_map.get(day)
    
    def get_weekly_expiry(self, dt: datetime, index: str) -> date:
        """Get the current week's expiry date"""
        # NIFTY expires Thursday, BANKNIFTY expires Wednesday
        if index == "NIFTY":
            expiry_weekday = 3  # Thursday
        else:
            expiry_weekday = 2  # Wednesday
        
        days_until = (expiry_weekday - dt.weekday()) % 7
        if days_until == 0 and dt.time() > dt_time(15, 30):
            days_until = 7
        
        return (dt + timedelta(days=days_until)).date()
    
    def load_data(self, start_date: datetime, end_date: datetime):
        """Load spot and options data for both indices"""
        print("Loading data from Kite...")
        
        # NIFTY spot
        nifty_data = self.kite.historical_data(
            256265, start_date, end_date, '5minute'
        )
        self.spot_cache['NIFTY'] = nifty_data
        print(f"  NIFTY spot: {len(nifty_data)} candles")
        
        # BANKNIFTY spot
        banknifty_data = self.kite.historical_data(
            260105, start_date, end_date, '5minute'
        )
        self.spot_cache['BANKNIFTY'] = banknifty_data
        print(f"  BANKNIFTY spot: {len(banknifty_data)} candles")
        
        # Load options for both
        instruments = self.kite.instruments('NFO')
        
        if not hasattr(self, 'monthly_expiry'):
            self.monthly_expiry = {}
        
        for index in ['NIFTY', 'BANKNIFTY']:
            opts = [i for i in instruments if i['name'] == index and i['instrument_type'] in ['CE', 'PE']]
            expiries = sorted(set(i['expiry'] for i in opts))
            
            if not expiries:
                print(f"  {index} options: No expiries found")
                continue
            
            # Use second expiry (first one might be today/expiring)
            target_expiry = expiries[min(1, len(expiries)-1)]
            self.monthly_expiry[index] = target_expiry
            
            spot_price = self.spot_cache[index][-1]['close'] if self.spot_cache[index] else 24000
            print(f"  {index} spot price: {spot_price}")
            
            # Round to nearest strike
            if index == 'NIFTY':
                atm = round(spot_price / 50) * 50
                strikes = list(range(int(atm - 300), int(atm + 300), 50))
            else:
                atm = round(spot_price / 100) * 100
                strikes = list(range(int(atm - 1000), int(atm + 1000), 100))
            
            print(f"  {index} ATM: {atm}, loading strikes {min(strikes)} to {max(strikes)}")
            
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
                                self.options_cache[(index, strike, opt_type, target_expiry)] = df
                                loaded += 1
                        except Exception as e:
                            pass
            
            print(f"  {index} options: {loaded} contracts (expiry: {target_expiry})")
    
    def run_backtest(self) -> Dict:
        """Run the ultra-aggressive weekly expiry backtest"""
        
        print("=" * 80)
        print("ULTRA-AGGRESSIVE WEEKLY EXPIRY BACKTEST")
        print("Agentic Multi-Signal Consensus System")
        print("NIFTY: Mon/Tue | BANKNIFTY: Wed/Thu | Friday: No Trade")
        print("=" * 80)
        
        # Load last 60 days of data
        end_date = datetime.now()
        start_date = end_date - timedelta(days=60)
        
        self.load_data(start_date, end_date)
        
        trades = []
        daily_pnl = {}
        
        # State
        position = None
        entry_data = None
        lots = 0
        
        # Indicators per index
        indicators = {
            'NIFTY': {'ema_9': None, 'ema_20': None, 'ema_50': None, 
                      'prices': [], 'highs': [], 'lows': [], 'opens': [], 'volumes': []},
            'BANKNIFTY': {'ema_9': None, 'ema_20': None, 'ema_50': None,
                          'prices': [], 'highs': [], 'lows': [], 'opens': [], 'volumes': []},
        }
        
        current_date = None
        daily_pnl_val = 0
        daily_trades = 0
        daily_target_hit = False
        daily_loss_hit = False
        last_trade_time = None
        
        print("\nRunning backtest with multi-agent consensus...")
        print("-" * 80)
        
        # Process NIFTY data (it has all timestamps)
        for candle in self.spot_cache['NIFTY'][50:]:
            ts = candle['date']
            if hasattr(ts, 'tzinfo') and ts.tzinfo:
                ts = ts.replace(tzinfo=None)
            
            candle_date = ts.date()
            candle_time = ts.time()
            
            # Get trading index for today
            trading_index = self.get_trading_index(ts)
            
            # New day
            if current_date != candle_date:
                if current_date:
                    daily_pnl[str(current_date)] = daily_pnl_val
                    if daily_trades > 0:
                        pnl_pct = daily_pnl_val / self.initial_capital * 100
                        marker = ' 🎯 TARGET!' if pnl_pct >= 10 else (' ✅ 5%+' if pnl_pct >= 5 else '')
                        if daily_loss_hit:
                            marker = ' ❌ LOSS CAP'
                        day_name = current_date.strftime('%a')
                        print(f"{current_date} ({day_name}): {daily_trades} trades, P&L ₹{daily_pnl_val:,.0f} ({pnl_pct:+.1f}%){marker}")
                
                current_date = candle_date
                daily_pnl_val = 0
                daily_trades = 0
                daily_target_hit = False
                daily_loss_hit = False
                
                # Reset EMA agent for new day
                self.orchestrator.ema_agent.prev_ema_9 = None
                self.orchestrator.ema_agent.prev_ema_20 = None
            
            # Skip if no trading today (Friday)
            if trading_index is None:
                continue
            
            # Skip if daily limits hit
            if daily_target_hit or daily_loss_hit:
                continue
            
            # Skip outside trading hours
            if candle_time < dt_time(9, 20) or candle_time > dt_time(15, 15):
                continue
            
            # Get the right candle for trading index
            if trading_index == 'BANKNIFTY':
                # Find matching BANKNIFTY candle
                bn_candles = []
                for bn_c in self.spot_cache['BANKNIFTY']:
                    bn_ts = bn_c['date']
                    if hasattr(bn_ts, 'tzinfo') and bn_ts.tzinfo:
                        bn_ts = bn_ts.replace(tzinfo=None)
                    if bn_ts == ts:
                        bn_candles.append(bn_c)
                        break
                if not bn_candles:
                    continue
                candle = bn_candles[0]
            
            o, h, l, c, v = candle['open'], candle['high'], candle['low'], candle['close'], candle.get('volume', 1)
            
            # Update indicators for trading index
            ind = indicators[trading_index]
            ind['prices'].append(c)
            ind['highs'].append(h)
            ind['lows'].append(l)
            ind['opens'].append(o)
            ind['volumes'].append(v)
            
            if len(ind['prices']) > 50:
                ind['prices'].pop(0)
                ind['highs'].pop(0)
                ind['lows'].pop(0)
                ind['opens'].pop(0)
                ind['volumes'].pop(0)
            
            # Update EMAs
            if ind['ema_9'] is None:
                ind['ema_9'] = ind['ema_20'] = ind['ema_50'] = c
            else:
                ind['ema_9'] = (c - ind['ema_9']) * (2/10) + ind['ema_9']
                ind['ema_20'] = (c - ind['ema_20']) * (2/21) + ind['ema_20']
                ind['ema_50'] = (c - ind['ema_50']) * (2/51) + ind['ema_50']
            
            # RSI
            rsi = 50
            if len(ind['prices']) >= 15:
                deltas = [ind['prices'][i] - ind['prices'][i-1] for i in range(1, len(ind['prices']))]
                gains = [d if d > 0 else 0 for d in deltas[-14:]]
                losses_rsi = [-d if d < 0 else 0 for d in deltas[-14:]]
                avg_gain = sum(gains) / 14
                avg_loss = sum(losses_rsi) / 14
                if avg_loss > 0:
                    rsi = 100 - (100 / (1 + avg_gain / avg_loss))
            
            # ATM strike
            strike_gap = 50 if trading_index == 'NIFTY' else 100
            atm = round(c / strike_gap) * strike_gap
            
            # Get expiry (use monthly for backtesting)
            weekly_expiry = self.monthly_expiry.get(trading_index, self.get_weekly_expiry(ts, trading_index))
            
            # ============================================
            # EXIT LOGIC
            # ============================================
            if position and entry_data and entry_data['index'] == trading_index:
                key = (entry_data['index'], entry_data['strike'], entry_data['opt_type'], entry_data['expiry'])
                
                if key in self.options_cache:
                    opt_df = self.options_cache[key]
                    curr = opt_df[opt_df['datetime'] >= ts].head(1)
                    
                    if not curr.empty:
                        curr_prem = curr.iloc[0]['close']
                        pnl = (curr_prem - entry_data['premium']) * self.lot_sizes[trading_index] * lots
                        
                        # Aggressive targets for weekly expiry
                        take_profit = lots * self.lot_sizes[trading_index] * entry_data['premium'] * 0.25  # 25% target
                        stop_loss = -lots * self.lot_sizes[trading_index] * entry_data['premium'] * 0.12  # 12% stop
                        
                        # Trail after good profit
                        if pnl >= take_profit * 0.6:
                            entry_data['trailing'] = True
                            entry_data['trail_high'] = max(entry_data.get('trail_high', 0), pnl)
                        
                        should_exit = False
                        exit_reason = ""
                        
                        if entry_data.get('trailing') and pnl < entry_data['trail_high'] * 0.4:
                            should_exit = True
                            exit_reason = "trail"
                        elif pnl >= take_profit:
                            should_exit = True
                            exit_reason = "target"
                        elif pnl <= stop_loss:
                            should_exit = True
                            exit_reason = "stop"
                        elif candle_time >= dt_time(15, 10):
                            should_exit = True
                            exit_reason = "eod"
                        
                        if should_exit:
                            trades.append({
                                'time': entry_data['time'],
                                'exit': ts,
                                'index': trading_index,
                                'strike': entry_data['strike'],
                                'type': entry_data['opt_type'],
                                'expiry': str(entry_data['expiry']),
                                'entry': entry_data['premium'],
                                'exit_p': curr_prem,
                                'lots': lots,
                                'pnl': pnl,
                                'signal': entry_data['signal'],
                                'confidence': entry_data['confidence'],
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
            # ENTRY LOGIC - Multi-Agent Consensus
            # ============================================
            if position is None and candle_time >= dt_time(9, 25) and candle_time < dt_time(14, 45):
                if len(ind['prices']) < 15:
                    continue
                
                # Cooldown
                if last_trade_time and (ts - last_trade_time).total_seconds() < 180:
                    continue
                
                # Get multi-agent consensus
                consensus = self.orchestrator.get_consensus(
                    prices=ind['prices'],
                    highs=ind['highs'],
                    lows=ind['lows'],
                    opens=ind['opens'],
                    volumes=ind['volumes'],
                    current_candle={'open': o, 'high': h, 'low': l, 'close': c, 'volume': v},
                    ema_9=ind['ema_9'],
                    ema_20=ind['ema_20'],
                    ema_50=ind['ema_50'],
                    rsi=rsi
                )
                
                if consensus.should_trade:
                    opt_type = 'CE' if consensus.direction == 'long' else 'PE'
                    key = (trading_index, atm, opt_type, weekly_expiry)
                    
                    if key in self.options_cache:
                        opt_df = self.options_cache[key]
                        entry_opt = opt_df[opt_df['datetime'] >= ts].head(1)
                        
                        if not entry_opt.empty:
                            entry_prem = entry_opt.iloc[0]['close']
                            
                            # AGGRESSIVE position sizing based on confidence
                            position_capital = self.initial_capital * self.risk_per_trade
                            confidence_mult = 1 + (consensus.overall_confidence - 0.5)  # 1.0 to 1.5x
                            position_capital *= confidence_mult
                            
                            max_lots = 30 if trading_index == 'NIFTY' else 50
                            lots = max(1, min(int(position_capital / (entry_prem * self.lot_sizes[trading_index])), max_lots))
                            
                            position = consensus.direction
                            entry_data = {
                                'time': ts,
                                'index': trading_index,
                                'strike': atm,
                                'opt_type': opt_type,
                                'expiry': weekly_expiry,
                                'premium': entry_prem,
                                'signal': consensus.setup_type,
                                'confidence': consensus.overall_confidence,
                                'direction': consensus.direction,
                                'trailing': False,
                            }
        
        # Final day
        if current_date:
            daily_pnl[str(current_date)] = daily_pnl_val
            if daily_trades > 0:
                pnl_pct = daily_pnl_val / self.initial_capital * 100
                day_name = current_date.strftime('%a')
                print(f"{current_date} ({day_name}): {daily_trades} trades, P&L ₹{daily_pnl_val:,.0f} ({pnl_pct:+.1f}%)")
        
        return self._compile_results(trades, daily_pnl)
    
    def _compile_results(self, trades: List[Dict], daily_pnl: Dict) -> Dict:
        """Compile and display results"""
        
        print("\n" + "=" * 80)
        print("ULTRA-AGGRESSIVE WEEKLY EXPIRY - RESULTS")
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
        
        # Daily stats
        daily_returns = list(daily_pnl.values())
        trading_days = len([d for d in daily_returns if d != 0])
        target_10 = sum(1 for p in daily_returns if p >= self.initial_capital * 0.10)
        target_5 = sum(1 for p in daily_returns if p >= self.initial_capital * 0.05)
        profitable_days = sum(1 for p in daily_returns if p > 0)
        
        print(f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                        PERFORMANCE SUMMARY                                    ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Initial Capital:        ₹{self.initial_capital:>14,}                                  ║
║  Final Capital:          ₹{self.capital:>14,.0f}                                  ║
║  Total P&L:              ₹{total_pnl:>14,.0f}                                  ║
║  Return:                 {total_pnl/self.initial_capital*100:>14.2f}%                                  ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                         DAILY PERFORMANCE                                     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Trading Days:           {trading_days:>14}                                  ║
║  10%+ Days:              {target_10:>14} ({target_10/max(1,trading_days)*100:.0f}%) 🎯                        ║
║  5%+ Days:               {target_5:>14} ({target_5/max(1,trading_days)*100:.0f}%)                           ║
║  Profitable Days:        {profitable_days:>14} ({profitable_days/max(1,trading_days)*100:.0f}%)                           ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                         TRADE STATISTICS                                      ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Total Trades:           {len(trades_df):>14}                                  ║
║  Win Rate:               {wins/len(trades_df)*100:>14.1f}%                                  ║
║  Profit Factor:          {pf:>14.2f}                                  ║
║  Avg Win:                ₹{avg_win:>14,.0f}                                  ║
║  Avg Loss:               ₹{avg_loss:>14,.0f}                                  ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")
        
        # By Index
        print("\n📊 BY INDEX:")
        by_index = trades_df.groupby('index').agg({
            'pnl': ['count', 'sum', lambda x: (x > 0).sum()]
        })
        by_index.columns = ['Trades', 'P&L', 'Wins']
        for idx, row in by_index.iterrows():
            wr = row['Wins'] / row['Trades'] * 100 if row['Trades'] > 0 else 0
            emoji = '✅' if row['P&L'] > 0 else '❌'
            print(f"   {emoji} {idx:<12} {int(row['Trades']):>3} trades  {wr:>4.0f}% win  ₹{row['P&L']:>12,.0f}")
        
        # By Signal
        print("\n💡 BY SIGNAL TYPE:")
        by_signal = trades_df.groupby('signal').agg({
            'pnl': ['count', 'sum', lambda x: (x > 0).sum()]
        })
        by_signal.columns = ['Trades', 'P&L', 'Wins']
        for sig, row in by_signal.iterrows():
            wr = row['Wins'] / row['Trades'] * 100 if row['Trades'] > 0 else 0
            emoji = '✅' if row['P&L'] > 0 else '❌'
            print(f"   {emoji} {sig:<20} {int(row['Trades']):>3} trades  {wr:>4.0f}% win  ₹{row['P&L']:>10,.0f}")
        
        # By Day of Week
        print("\n📅 BY DAY OF WEEK:")
        trades_df['day'] = pd.to_datetime(trades_df['time']).dt.day_name()
        by_day = trades_df.groupby('day').agg({
            'pnl': ['count', 'sum', lambda x: (x > 0).sum()]
        })
        by_day.columns = ['Trades', 'P&L', 'Wins']
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday']
        for day in day_order:
            if day in by_day.index:
                row = by_day.loc[day]
                wr = row['Wins'] / row['Trades'] * 100 if row['Trades'] > 0 else 0
                expected_index = "NIFTY" if day in ['Monday', 'Tuesday'] else "BANKNIFTY"
                emoji = '✅' if row['P&L'] > 0 else '❌'
                print(f"   {emoji} {day:<12} ({expected_index:<10}) {int(row['Trades']):>3} trades  {wr:>4.0f}% win  ₹{row['P&L']:>10,.0f}")
        
        # Top 5 Days
        print("\n🏆 TOP 5 DAYS:")
        sorted_days = sorted([(k, v) for k, v in daily_pnl.items() if v != 0], 
                            key=lambda x: x[1], reverse=True)[:5]
        for d, p in sorted_days:
            dt_obj = datetime.strptime(d, '%Y-%m-%d')
            day_name = dt_obj.strftime('%a')
            print(f"   {d} ({day_name}): ₹{p:>10,.0f} ({p/self.initial_capital*100:+.2f}%)")
        
        return {
            'total_pnl': total_pnl,
            'return_pct': total_pnl / self.initial_capital * 100,
            'trades': len(trades_df),
            'win_rate': wins / len(trades_df) * 100,
            'profit_factor': pf,
            'daily_pnl': daily_pnl,
        }


def main():
    """Run the ultra-aggressive weekly expiry backtest"""
    
    # Load credentials
    api_key = os.getenv("KITE_API_KEY", "5ez5dl2gxcbuskpm")
    access_token = os.getenv("KITE_ACCESS_TOKEN", "uylarTo0gSRxAtWyugFu2ejUI3wm8r33")
    
    if not access_token:
        print("ERROR: KITE_ACCESS_TOKEN not set. Run kite_auth.py first.")
        return
    
    backtest = WeeklyExpiryBacktest(api_key, access_token)
    results = backtest.run_backtest()
    
    return results


if __name__ == "__main__":
    main()
