"""
LIVE CRYPTO TRADING DASHBOARD - WEB APPLICATION
================================================

A deployable web application for real-time crypto trading signals.

Deployment Options:
1. Local: python app.py
2. Render: Connect GitHub repo
3. Railway: railway up
4. Heroku: git push heroku main
5. AWS/GCP/Azure: Use Docker

Run locally: python app.py
Then open: http://localhost:5000
"""

from flask import Flask, render_template_string, jsonify
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional
import threading
import time
import json
import requests
import sys
import os

# Add strategies path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

app = Flask(__name__)

# Use CoinGecko API (works globally, no restrictions)
COINGECKO_API = "https://api.coingecko.com/api/v3"

# Import Market Wizards strategies
try:
    from strategies.market_wizards import (
        MarketData, SignalType,
        SeykotaEMACrossover, TurtleBreakout, PTJDefensiveMacro,
        RiskParameters
    )
    STRATEGIES_AVAILABLE = True
except ImportError:
    STRATEGIES_AVAILABLE = False
    print("Market Wizards strategies not available")

# Global state
trading_state = {
    "prices": {},
    "indicators": {},
    "signals": [],
    "open_trades": {},
    "completed_trades": [],
    "last_update": None,
    "running": False
}


@dataclass
class LiveCandle:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    is_closed: bool = False


class TradingEngine:
    def __init__(self, symbols: List[str] = None):
        self.symbols = symbols or ["BTCUSDT", "ETHUSDT"]
        self.use_coingecko = True  # Use CoinGecko by default (works globally)
        
        # Try Binance first, fall back to CoinGecko
        try:
            from binance.client import Client
            self.client = Client()
            # Test if Binance works
            self.client.get_symbol_ticker(symbol="BTCUSDT")
            self.use_coingecko = False
            print("Using Binance API")
        except Exception as e:
            print(f"Binance unavailable ({e}), using CoinGecko")
            self.client = None
            self.use_coingecko = True
        
        self.candles: Dict[str, List[dict]] = {s: [] for s in self.symbols}
        self.ema_5: Dict[str, float] = {}
        self.ema_9: Dict[str, float] = {}
        self.ema_20: Dict[str, float] = {}
        self.prev_ema_9: Dict[str, float] = {}
        self.prev_ema_20: Dict[str, float] = {}
        
        self.alert_candle_sell: Dict[str, Optional[dict]] = {s: None for s in self.symbols}
        self.alert_candle_buy: Dict[str, Optional[dict]] = {s: None for s in self.symbols}
        
        self.signals: List[dict] = []
        self.open_trades: Dict[str, dict] = {}
        self.completed_trades: List[dict] = []
        self.last_signal_time: Dict[str, datetime] = {}
        self.cooldown_seconds = 900
        
        # Market Wizards strategies
        self.mw_strategies = []
        if STRATEGIES_AVAILABLE:
            self.mw_strategies = [
                SeykotaEMACrossover(),
                TurtleBreakout(system=1),
                PTJDefensiveMacro(),
            ]
            self.risk_params = RiskParameters(
                account_equity=100000,
                max_risk_per_trade=0.01,
                max_position_size=0.10
            )
            self.mw_history: Dict[str, List] = {s: [] for s in self.symbols}
        
    def calculate_ema(self, prices: List[float], period: int) -> float:
        if not prices:
            return 0
        # If we don't have enough data, use available data for approximation
        if len(prices) < period:
            # Use simple average for approximation when not enough data
            return sum(prices) / len(prices)
        multiplier = 2 / (period + 1)
        ema = prices[0]
        for price in prices[1:]:
            ema = (price * multiplier) + (ema * (1 - multiplier))
        return ema
    
    def update_indicators(self, symbol: str):
        candles = self.candles[symbol]
        if len(candles) < 1:
            return
        
        closes = [c['close'] for c in candles]
        
        if symbol in self.ema_9:
            self.prev_ema_9[symbol] = self.ema_9[symbol]
            self.prev_ema_20[symbol] = self.ema_20[symbol]
        
        self.ema_5[symbol] = self.calculate_ema(closes, 5)
        self.ema_9[symbol] = self.calculate_ema(closes, 9)
        self.ema_20[symbol] = self.calculate_ema(closes, 20)
    
    def check_5ema_signal(self, symbol: str, candle: dict) -> Optional[dict]:
        if symbol not in self.ema_5:
            return None
        
        ema5 = self.ema_5[symbol]
        
        if candle['low'] > ema5:
            if self.alert_candle_sell[symbol] is None:
                self.alert_candle_sell[symbol] = {
                    'high': candle['high'],
                    'low': candle['low'],
                    'time': candle['timestamp']
                }
            else:
                if candle['low'] >= self.alert_candle_sell[symbol]['low']:
                    self.alert_candle_sell[symbol] = {
                        'high': candle['high'],
                        'low': candle['low'],
                        'time': candle['timestamp']
                    }
        
        if candle['high'] < ema5:
            if self.alert_candle_buy[symbol] is None:
                self.alert_candle_buy[symbol] = {
                    'high': candle['high'],
                    'low': candle['low'],
                    'time': candle['timestamp']
                }
            else:
                if candle['high'] <= self.alert_candle_buy[symbol]['high']:
                    self.alert_candle_buy[symbol] = {
                        'high': candle['high'],
                        'low': candle['low'],
                        'time': candle['timestamp']
                    }
        
        if self.alert_candle_sell[symbol] and candle['low'] <= ema5:
            if candle['close'] < self.alert_candle_sell[symbol]['low']:
                alert = self.alert_candle_sell[symbol]
                sl = alert['high'] + (candle['close'] * 0.002)
                risk = sl - candle['close']
                target = candle['close'] - (risk * 3)
                
                self.alert_candle_sell[symbol] = None
                
                return {
                    'timestamp': candle['timestamp'],
                    'symbol': symbol,
                    'action': 'SELL',
                    'strategy': '5 EMA Reversal SELL',
                    'entry_price': candle['close'],
                    'stop_loss': sl,
                    'target': target,
                    'confidence': 0.88
                }
        
        if self.alert_candle_buy[symbol] and candle['high'] >= ema5:
            if candle['close'] > self.alert_candle_buy[symbol]['high']:
                alert = self.alert_candle_buy[symbol]
                sl = alert['low'] - (candle['close'] * 0.002)
                risk = candle['close'] - sl
                target = candle['close'] + (risk * 3)
                
                self.alert_candle_buy[symbol] = None
                
                return {
                    'timestamp': candle['timestamp'],
                    'symbol': symbol,
                    'action': 'BUY',
                    'strategy': '5 EMA Reversal BUY',
                    'entry_price': candle['close'],
                    'stop_loss': sl,
                    'target': target,
                    'confidence': 0.75
                }
        
        return None
    
    def check_ema_crossover(self, symbol: str, candle: dict) -> Optional[dict]:
        if symbol not in self.ema_9 or symbol not in self.prev_ema_9:
            return None
        
        ema9 = self.ema_9[symbol]
        ema20 = self.ema_20[symbol]
        prev_ema9 = self.prev_ema_9[symbol]
        prev_ema20 = self.prev_ema_20[symbol]
        
        if prev_ema9 >= prev_ema20 and ema9 < ema20:
            if candle['close'] < ema9 and candle['close'] < ema20:
                if candle['close'] < candle['open']:
                    sl = candle['high'] + (candle['close'] * 0.002)
                    risk = sl - candle['close']
                    target = candle['close'] - (risk * 2)
                    
                    return {
                        'timestamp': candle['timestamp'],
                        'symbol': symbol,
                        'action': 'SELL',
                        'strategy': '9/20 EMA Bearish Cross',
                        'entry_price': candle['close'],
                        'stop_loss': sl,
                        'target': target,
                        'confidence': 0.80
                    }
        
        if prev_ema9 <= prev_ema20 and ema9 > ema20:
            if candle['close'] > ema9 and candle['close'] > ema20:
                if candle['close'] > candle['open']:
                    sl = candle['low'] - (candle['close'] * 0.002)
                    risk = candle['close'] - sl
                    target = candle['close'] + (risk * 2)
                    
                    return {
                        'timestamp': candle['timestamp'],
                        'symbol': symbol,
                        'action': 'BUY',
                        'strategy': '9/20 EMA Bullish Cross',
                        'entry_price': candle['close'],
                        'stop_loss': sl,
                        'target': target,
                        'confidence': 0.70
                    }
        
        return None
    
    def check_signals(self, symbol: str, candle: dict) -> Optional[dict]:
        now = datetime.now()
        if symbol in self.last_signal_time:
            if (now - self.last_signal_time[symbol]).total_seconds() < self.cooldown_seconds:
                return None
        
        if symbol in self.open_trades:
            return None
        
        signal = self.check_5ema_signal(symbol, candle)
        if signal:
            self.last_signal_time[symbol] = now
            return signal
        
        signal = self.check_ema_crossover(symbol, candle)
        if signal:
            self.last_signal_time[symbol] = now
            return signal
        
        return None
    
    def check_open_trades(self, symbol: str, candle: dict):
        if symbol not in self.open_trades:
            return
        
        trade = self.open_trades[symbol]
        
        if trade['action'] == 'BUY':
            if candle['low'] <= trade['stop_loss']:
                trade['status'] = 'LOSS'
                trade['exit_price'] = trade['stop_loss']
                trade['exit_time'] = candle['timestamp']
                trade['pnl'] = (trade['exit_price'] - trade['entry_price']) / trade['entry_price'] * 100
                del self.open_trades[symbol]
                self.completed_trades.append(trade)
            elif candle['high'] >= trade['target']:
                trade['status'] = 'WIN'
                trade['exit_price'] = trade['target']
                trade['exit_time'] = candle['timestamp']
                trade['pnl'] = (trade['exit_price'] - trade['entry_price']) / trade['entry_price'] * 100
                del self.open_trades[symbol]
                self.completed_trades.append(trade)
        
        elif trade['action'] == 'SELL':
            if candle['high'] >= trade['stop_loss']:
                trade['status'] = 'LOSS'
                trade['exit_price'] = trade['stop_loss']
                trade['exit_time'] = candle['timestamp']
                trade['pnl'] = (trade['entry_price'] - trade['exit_price']) / trade['entry_price'] * 100
                del self.open_trades[symbol]
                self.completed_trades.append(trade)
            elif candle['low'] <= trade['target']:
                trade['status'] = 'WIN'
                trade['exit_price'] = trade['target']
                trade['exit_time'] = candle['timestamp']
                trade['pnl'] = (trade['entry_price'] - trade['exit_price']) / trade['entry_price'] * 100
                del self.open_trades[symbol]
                self.completed_trades.append(trade)
    
    def fetch_coingecko_data(self):
        """Fetch data from CoinGecko API (works globally)"""
        symbol_map = {
            "BTCUSDT": "bitcoin",
            "ETHUSDT": "ethereum"
        }
        
        # Use simple price endpoint (more reliable, less rate limited)
        try:
            url = f"{COINGECKO_API}/simple/price?ids=bitcoin,ethereum&vs_currencies=usd&include_24hr_change=true&include_24hr_vol=true&include_high_low_24h=true"
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
            prices_data = resp.json()
        except Exception as e:
            print(f"CoinGecko simple price error: {e}")
            return
        
        for symbol in self.symbols:
            coin_id = symbol_map.get(symbol, "bitcoin")
            
            try:
                data = prices_data.get(coin_id, {})
                
                # Simple price endpoint format
                current_price = data.get('usd', 0)
                change_24h = data.get('usd_24h_change', 0) or 0
                high_24h = data.get('usd_24h_high', current_price * 1.02 if current_price else 0)
                low_24h = data.get('usd_24h_low', current_price * 0.98 if current_price else 0)
                volume_24h = data.get('usd_24h_vol', 0) or 0
                
                trading_state['prices'][symbol] = {
                    'price': current_price,
                    'change_24h': change_24h,
                    'high_24h': high_24h,
                    'low_24h': low_24h,
                    'volume_24h': volume_24h
                }
                
                # Generate synthetic candle for indicators
                candle = {
                    'timestamp': datetime.now().isoformat(),
                    'open': current_price * 0.999,
                    'high': high_24h,
                    'low': low_24h,
                    'close': current_price,
                    'volume': volume_24h
                }
                
                self.candles[symbol].append(candle)
                if len(self.candles[symbol]) > 50:
                    self.candles[symbol].pop(0)
                
                self.update_indicators(symbol)
                self.check_open_trades(symbol, candle)
                
                # Run Market Wizards strategies
                self.run_market_wizards_strategies(symbol, candle)
                
                signal = self.check_signals(symbol, candle)
                if signal:
                    signal['timestamp'] = signal['timestamp'] if isinstance(signal['timestamp'], str) else signal['timestamp'].isoformat()
                    self.signals.append(signal)
                    self.open_trades[symbol] = {
                        'entry_time': signal['timestamp'],
                        'symbol': symbol,
                        'action': signal['action'],
                        'entry_price': signal['entry_price'],
                        'stop_loss': signal['stop_loss'],
                        'target': signal['target'],
                        'strategy': signal['strategy'],
                        'status': 'OPEN'
                    }
                
                trading_state['indicators'][symbol] = {
                    'ema_5': round(self.ema_5.get(symbol, 0), 2),
                    'ema_9': round(self.ema_9.get(symbol, 0), 2),
                    'ema_20': round(self.ema_20.get(symbol, 0), 2),
                    'trend': 'BULLISH' if self.ema_9.get(symbol, 0) > self.ema_20.get(symbol, 0) else 'BEARISH',
                    'alert_sell': self.alert_candle_sell[symbol],
                    'alert_buy': self.alert_candle_buy[symbol]
                }
                
            except Exception as e:
                print(f"CoinGecko error for {symbol}: {e}")

    def fetch_binance_data(self):
        """Fetch data from Binance API"""
        for symbol in self.symbols:
            klines = self.client.get_klines(
                symbol=symbol,
                interval='15m',
                limit=50
            )
            
            if not klines:
                continue
            
            self.candles[symbol] = []
            for kline in klines[:-1]:
                candle = {
                    'timestamp': datetime.fromtimestamp(kline[0] / 1000).isoformat(),
                    'open': float(kline[1]),
                    'high': float(kline[2]),
                    'low': float(kline[3]),
                    'close': float(kline[4]),
                    'volume': float(kline[5])
                }
                self.candles[symbol].append(candle)
                self.update_indicators(symbol)
                self.check_open_trades(symbol, candle)
                
                signal = self.check_signals(symbol, candle)
                if signal:
                    signal['timestamp'] = signal['timestamp'] if isinstance(signal['timestamp'], str) else signal['timestamp'].isoformat()
                    self.signals.append(signal)
                    self.open_trades[symbol] = {
                        'entry_time': signal['timestamp'],
                        'symbol': symbol,
                        'action': signal['action'],
                        'entry_price': signal['entry_price'],
                        'stop_loss': signal['stop_loss'],
                        'target': signal['target'],
                        'strategy': signal['strategy'],
                        'status': 'OPEN'
                    }
            
            current = klines[-1]
            current_price = float(current[4])
            
            ticker = self.client.get_ticker(symbol=symbol)
            change_24h = float(ticker['priceChangePercent'])
            
            trading_state['prices'][symbol] = {
                'price': current_price,
                'change_24h': change_24h,
                'high_24h': float(ticker['highPrice']),
                'low_24h': float(ticker['lowPrice']),
                'volume_24h': float(ticker['volume'])
            }
            
            trading_state['indicators'][symbol] = {
                'ema_5': round(self.ema_5.get(symbol, 0), 2),
                'ema_9': round(self.ema_9.get(symbol, 0), 2),
                'ema_20': round(self.ema_20.get(symbol, 0), 2),
                'trend': 'BULLISH' if self.ema_9.get(symbol, 0) > self.ema_20.get(symbol, 0) else 'BEARISH',
                'alert_sell': self.alert_candle_sell[symbol],
                'alert_buy': self.alert_candle_buy[symbol]
            }

    def run_market_wizards_strategies(self, symbol: str, candle: dict):
        """Run Market Wizards strategies on the data"""
        if not STRATEGIES_AVAILABLE or not self.mw_strategies:
            return
        
        # Build MarketData object
        try:
            md = MarketData(
                timestamp=datetime.fromisoformat(candle['timestamp']) if isinstance(candle['timestamp'], str) else candle['timestamp'],
                open=candle['open'],
                high=candle['high'],
                low=candle['low'],
                close=candle['close'],
                volume=candle.get('volume', 0)
            )
            
            # Add to history
            if symbol not in self.mw_history:
                self.mw_history[symbol] = []
            self.mw_history[symbol].append(md)
            
            # Keep last 250 bars
            if len(self.mw_history[symbol]) > 250:
                self.mw_history[symbol] = self.mw_history[symbol][-250:]
            
            # Need at least 200 bars for strategies
            if len(self.mw_history[symbol]) < 200:
                return
            
            # Run each strategy
            for strategy in self.mw_strategies:
                try:
                    signal = strategy.generate_signal(md, self.mw_history[symbol][:-1], self.risk_params)
                    if signal:
                        # Add to signals
                        sig_dict = {
                            'timestamp': signal.timestamp.isoformat(),
                            'symbol': symbol,
                            'action': 'BUY' if signal.signal_type == SignalType.LONG else 'SELL',
                            'strategy': f"MW: {signal.strategy_name}",
                            'entry_price': signal.entry_price,
                            'stop_loss': signal.stop_loss,
                            'target': signal.target,
                            'confidence': signal.confidence,
                            'reason': signal.reason
                        }
                        self.signals.append(sig_dict)
                        
                        # Create trade
                        trade_key = f"{symbol}_{strategy.name}"
                        if trade_key not in self.open_trades:
                            self.open_trades[trade_key] = {
                                'entry_time': signal.timestamp.isoformat(),
                                'symbol': symbol,
                                'action': sig_dict['action'],
                                'entry_price': signal.entry_price,
                                'stop_loss': signal.stop_loss,
                                'target': signal.target,
                                'strategy': sig_dict['strategy'],
                                'status': 'OPEN'
                            }
                except Exception as e:
                    print(f"Strategy {strategy.name} error: {e}")
        except Exception as e:
            print(f"Market Wizards error: {e}")

    def fetch_and_update(self):
        global trading_state
        
        try:
            if self.use_coingecko:
                self.fetch_coingecko_data()
            else:
                self.fetch_binance_data()
            
            trading_state['signals'] = self.signals[-20:]
            trading_state['open_trades'] = self.open_trades
            trading_state['completed_trades'] = self.completed_trades[-20:]
            trading_state['last_update'] = datetime.now().isoformat()
            trading_state['running'] = True
            trading_state['data_source'] = 'CoinGecko' if self.use_coingecko else 'Binance'
            trading_state['strategies_active'] = len(self.mw_strategies) if STRATEGIES_AVAILABLE else 0
            
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
            trading_state['error'] = str(e)


engine = TradingEngine()


def background_updater():
    while True:
        try:
            engine.fetch_and_update()
        except Exception as e:
            print(f"Update error: {e}")
        time.sleep(30)


HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Market Wizards Crypto Signals</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: #fff;
            min-height: 100vh;
            padding: 20px;
        }
        .container { max-width: 1400px; margin: 0 auto; }
        header {
            text-align: center;
            padding: 20px;
            margin-bottom: 30px;
        }
        h1 {
            font-size: 2.5rem;
            background: linear-gradient(90deg, #00d9ff, #00ff88);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 10px;
        }
        .subtitle { color: #8892b0; font-size: 1rem; }
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(350px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }
        .card {
            background: rgba(255,255,255,0.05);
            border-radius: 16px;
            padding: 24px;
            border: 1px solid rgba(255,255,255,0.1);
            backdrop-filter: blur(10px);
        }
        .card-title {
            font-size: 1.1rem;
            color: #8892b0;
            margin-bottom: 16px;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .price-card { text-align: center; }
        .symbol { font-size: 1.4rem; font-weight: 600; color: #fff; }
        .price {
            font-size: 2.5rem;
            font-weight: 700;
            margin: 10px 0;
        }
        .change {
            font-size: 1.2rem;
            padding: 6px 16px;
            border-radius: 20px;
            display: inline-block;
        }
        .change.positive { background: rgba(0,255,136,0.2); color: #00ff88; }
        .change.negative { background: rgba(255,68,68,0.2); color: #ff4444; }
        .indicators {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 10px;
            margin-top: 16px;
        }
        .indicator {
            background: rgba(255,255,255,0.05);
            padding: 12px;
            border-radius: 8px;
            text-align: center;
        }
        .indicator-label { font-size: 0.8rem; color: #8892b0; }
        .indicator-value { font-size: 1.1rem; font-weight: 600; margin-top: 4px; }
        .trend-badge {
            display: inline-block;
            padding: 6px 16px;
            border-radius: 20px;
            font-size: 0.9rem;
            font-weight: 600;
            margin-top: 12px;
        }
        .trend-badge.bullish { background: rgba(0,255,136,0.2); color: #00ff88; }
        .trend-badge.bearish { background: rgba(255,68,68,0.2); color: #ff4444; }
        .signal-list { max-height: 400px; overflow-y: auto; }
        .signal-item {
            background: rgba(255,255,255,0.03);
            border-radius: 12px;
            padding: 16px;
            margin-bottom: 12px;
            border-left: 4px solid;
        }
        .signal-item.buy { border-color: #00ff88; }
        .signal-item.sell { border-color: #ff4444; }
        .signal-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
        }
        .signal-action {
            font-weight: 700;
            font-size: 1.1rem;
        }
        .signal-action.buy { color: #00ff88; }
        .signal-action.sell { color: #ff4444; }
        .signal-details {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 8px;
            font-size: 0.85rem;
            color: #8892b0;
        }
        .trade-item {
            background: rgba(255,255,255,0.03);
            border-radius: 12px;
            padding: 16px;
            margin-bottom: 12px;
        }
        .trade-pnl {
            font-size: 1.2rem;
            font-weight: 700;
        }
        .trade-pnl.positive { color: #00ff88; }
        .trade-pnl.negative { color: #ff4444; }
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 16px;
        }
        .stat-box {
            background: rgba(255,255,255,0.05);
            padding: 20px;
            border-radius: 12px;
            text-align: center;
        }
        .stat-value {
            font-size: 2rem;
            font-weight: 700;
            color: #00d9ff;
        }
        .stat-label {
            font-size: 0.9rem;
            color: #8892b0;
            margin-top: 8px;
        }
        .status-bar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 12px 20px;
            background: rgba(255,255,255,0.05);
            border-radius: 12px;
            margin-bottom: 20px;
        }
        .status-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            display: inline-block;
            margin-right: 8px;
            animation: pulse 2s infinite;
        }
        .status-dot.active { background: #00ff88; }
        .status-dot.inactive { background: #ff4444; }
        .status-dot { transition: transform 0.2s ease; }
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }
        .alert-badge {
            background: rgba(255,193,7,0.2);
            color: #ffc107;
            padding: 4px 10px;
            border-radius: 12px;
            font-size: 0.8rem;
            margin-top: 8px;
            display: inline-block;
        }
        @media (max-width: 768px) {
            .stats-grid { grid-template-columns: repeat(2, 1fr); }
            .price { font-size: 2rem; }
            h1 { font-size: 1.8rem; }
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>Market Wizards Crypto Signals</h1>
            <p class="subtitle">Real-time signals using Market Wizards strategies: Seykota EMA, Turtle Breakout, PTJ Defensive + Indian Traders</p>
        </header>
        
        <div class="status-bar">
            <div>
                <span class="status-dot" id="status-dot"></span>
                <span id="status-text">Connecting...</span>
            </div>
            <div id="last-update">Last update: --</div>
            <div id="update-counter" style="font-size: 0.8rem; color: #00d9ff;">Updates: 0</div>
        </div>
        
        <div class="grid" id="prices-grid"></div>
        
        <div class="card" style="margin-bottom: 20px;">
            <div class="stats-grid" id="stats-grid">
                <div class="stat-box">
                    <div class="stat-value" id="total-signals">0</div>
                    <div class="stat-label">Total Signals</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value" id="win-rate">0%</div>
                    <div class="stat-label">Win Rate</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value" id="total-pnl">0%</div>
                    <div class="stat-label">Total P&L</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value" id="open-trades">0</div>
                    <div class="stat-label">Open Trades</div>
                </div>
            </div>
        </div>
        
        <div class="grid">
            <div class="card">
                <div class="card-title">📡 Recent Signals</div>
                <div class="signal-list" id="signals-list">
                    <p style="color: #8892b0; text-align: center; padding: 40px;">Waiting for signals...</p>
                </div>
            </div>
            
            <div class="card">
                <div class="card-title">📊 Open & Completed Trades</div>
                <div class="signal-list" id="trades-list">
                    <p style="color: #8892b0; text-align: center; padding: 40px;">No trades yet...</p>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        function formatPrice(price) {
            return price >= 1000 ? '$' + price.toLocaleString('en-US', {minimumFractionDigits: 2, maximumFractionDigits: 2}) 
                                 : '$' + price.toFixed(4);
        }
        
        function formatTime(isoString) {
            // Server sends UTC time without 'Z', so we need to treat it as UTC
            const date = new Date(isoString + 'Z');  // Add Z to parse as UTC
            return date.toLocaleTimeString('en-IN', {hour: '2-digit', minute: '2-digit', hour12: true, timeZone: 'Asia/Kolkata'});
        }
        
        function timeAgo(isoString) {
            // Server sends UTC time without 'Z', so we need to treat it as UTC
            const date = new Date(isoString + 'Z');  // Add Z to parse as UTC
            const now = new Date();
            const seconds = Math.floor((now - date) / 1000);
            
            if (seconds < 0) return 'just now';  // Handle slight clock differences
            if (seconds < 60) return seconds + 's ago';
            if (seconds < 3600) return Math.floor(seconds / 60) + 'm ago';
            return Math.floor(seconds / 3600) + 'h ago';
        }
        
        async function fetchData() {
            try {
                const response = await fetch('/api/status');
                const data = await response.json();
                
                // Update status
                const statusDot = document.getElementById('status-dot');
                const statusText = document.getElementById('status-text');
                if (data.running) {
                    statusDot.className = 'status-dot active';
                    statusText.textContent = 'Live';
                } else {
                    statusDot.className = 'status-dot inactive';
                    statusText.textContent = 'Disconnected';
                }
                
                if (data.last_update) {
                    document.getElementById('last-update').textContent = 'Last update: ' + formatTime(data.last_update) + ' (' + timeAgo(data.last_update) + ')';
                }
                
                // Update prices
                const pricesGrid = document.getElementById('prices-grid');
                let pricesHtml = '';
                for (const [symbol, priceData] of Object.entries(data.prices || {})) {
                    const indicators = data.indicators[symbol] || {};
                    const changeClass = priceData.change_24h >= 0 ? 'positive' : 'negative';
                    const changeSign = priceData.change_24h >= 0 ? '+' : '';
                    const trendClass = indicators.trend === 'BULLISH' ? 'bullish' : 'bearish';
                    const trendIcon = indicators.trend === 'BULLISH' ? '📈' : '📉';
                    
                    let alertHtml = '';
                    if (indicators.alert_sell) {
                        alertHtml += '<div class="alert-badge">🔔 Sell Alert @ $' + indicators.alert_sell.low.toFixed(2) + '</div>';
                    }
                    if (indicators.alert_buy) {
                        alertHtml += '<div class="alert-badge">🔔 Buy Alert @ $' + indicators.alert_buy.high.toFixed(2) + '</div>';
                    }
                    
                    pricesHtml += `
                        <div class="card price-card">
                            <div class="symbol">${symbol}</div>
                            <div class="price">${formatPrice(priceData.price)}</div>
                            <div class="change ${changeClass}">${changeSign}${priceData.change_24h.toFixed(2)}%</div>
                            <div class="trend-badge ${trendClass}">${trendIcon} ${indicators.trend || 'N/A'}</div>
                            ${alertHtml}
                            <div class="indicators">
                                <div class="indicator">
                                    <div class="indicator-label">EMA 5</div>
                                    <div class="indicator-value">${formatPrice(indicators.ema_5 || 0)}</div>
                                </div>
                                <div class="indicator">
                                    <div class="indicator-label">EMA 9</div>
                                    <div class="indicator-value">${formatPrice(indicators.ema_9 || 0)}</div>
                                </div>
                                <div class="indicator">
                                    <div class="indicator-label">EMA 20</div>
                                    <div class="indicator-value">${formatPrice(indicators.ema_20 || 0)}</div>
                                </div>
                            </div>
                        </div>
                    `;
                }
                pricesGrid.innerHTML = pricesHtml || '<div class="card"><p style="color: #8892b0;">Loading prices...</p></div>';
                
                // Update signals
                const signalsList = document.getElementById('signals-list');
                const signals = data.signals || [];
                if (signals.length > 0) {
                    let signalsHtml = '';
                    for (const signal of signals.slice().reverse()) {
                        const actionClass = signal.action.toLowerCase();
                        const rr = Math.abs(signal.target - signal.entry_price) / Math.abs(signal.stop_loss - signal.entry_price);
                        signalsHtml += `
                            <div class="signal-item ${actionClass}">
                                <div class="signal-header">
                                    <span class="signal-action ${actionClass}">${signal.action} ${signal.symbol}</span>
                                    <span style="color: #8892b0; font-size: 0.85rem;">${formatTime(signal.timestamp)}</span>
                                </div>
                                <div style="color: #fff; margin-bottom: 8px;">${signal.strategy}</div>
                                <div class="signal-details">
                                    <div>Entry: ${formatPrice(signal.entry_price)}</div>
                                    <div>SL: ${formatPrice(signal.stop_loss)}</div>
                                    <div>Target: ${formatPrice(signal.target)}</div>
                                </div>
                                <div style="color: #8892b0; font-size: 0.8rem; margin-top: 8px;">
                                    R:R 1:${rr.toFixed(1)} | Confidence: ${(signal.confidence * 100).toFixed(0)}%
                                </div>
                            </div>
                        `;
                    }
                    signalsList.innerHTML = signalsHtml;
                }
                
                // Update trades
                const tradesList = document.getElementById('trades-list');
                const openTrades = Object.values(data.open_trades || {});
                const completedTrades = data.completed_trades || [];
                
                let tradesHtml = '';
                
                // Open trades first
                for (const trade of openTrades) {
                    const priceData = data.prices[trade.symbol];
                    let currentPnl = 0;
                    if (priceData) {
                        if (trade.action === 'BUY') {
                            currentPnl = ((priceData.price - trade.entry_price) / trade.entry_price) * 100;
                        } else {
                            currentPnl = ((trade.entry_price - priceData.price) / trade.entry_price) * 100;
                        }
                    }
                    const pnlClass = currentPnl >= 0 ? 'positive' : 'negative';
                    const pnlSign = currentPnl >= 0 ? '+' : '';
                    
                    tradesHtml += `
                        <div class="trade-item" style="border-left: 4px solid #ffc107;">
                            <div style="display: flex; justify-content: space-between; align-items: center;">
                                <div>
                                    <span style="font-weight: 600;">${trade.action} ${trade.symbol}</span>
                                    <span style="color: #ffc107; margin-left: 8px;">OPEN</span>
                                </div>
                                <div class="trade-pnl ${pnlClass}">${pnlSign}${currentPnl.toFixed(2)}%</div>
                            </div>
                            <div style="color: #8892b0; font-size: 0.85rem; margin-top: 8px;">
                                Entry: ${formatPrice(trade.entry_price)} | SL: ${formatPrice(trade.stop_loss)} | Target: ${formatPrice(trade.target)}
                            </div>
                        </div>
                    `;
                }
                
                // Completed trades
                for (const trade of completedTrades.slice().reverse()) {
                    const statusColor = trade.status === 'WIN' ? '#00ff88' : '#ff4444';
                    const pnlClass = trade.pnl >= 0 ? 'positive' : 'negative';
                    const pnlSign = trade.pnl >= 0 ? '+' : '';
                    
                    tradesHtml += `
                        <div class="trade-item" style="border-left: 4px solid ${statusColor};">
                            <div style="display: flex; justify-content: space-between; align-items: center;">
                                <div>
                                    <span style="font-weight: 600;">${trade.action} ${trade.symbol}</span>
                                    <span style="color: ${statusColor}; margin-left: 8px;">${trade.status}</span>
                                </div>
                                <div class="trade-pnl ${pnlClass}">${pnlSign}${trade.pnl.toFixed(2)}%</div>
                            </div>
                            <div style="color: #8892b0; font-size: 0.85rem; margin-top: 8px;">
                                ${trade.strategy} | Entry: ${formatPrice(trade.entry_price)} → Exit: ${formatPrice(trade.exit_price)}
                            </div>
                        </div>
                    `;
                }
                
                if (tradesHtml) {
                    tradesList.innerHTML = tradesHtml;
                }
                
                // Update stats
                document.getElementById('total-signals').textContent = signals.length;
                document.getElementById('open-trades').textContent = openTrades.length;
                
                const wins = completedTrades.filter(t => t.status === 'WIN').length;
                const total = completedTrades.length;
                const winRate = total > 0 ? ((wins / total) * 100).toFixed(1) : '0';
                document.getElementById('win-rate').textContent = winRate + '%';
                
                const totalPnl = completedTrades.reduce((sum, t) => sum + (t.pnl || 0), 0);
                const pnlSign = totalPnl >= 0 ? '+' : '';
                document.getElementById('total-pnl').textContent = pnlSign + totalPnl.toFixed(2) + '%';
                document.getElementById('total-pnl').style.color = totalPnl >= 0 ? '#00ff88' : '#ff4444';
                
            } catch (error) {
                console.error('Fetch error:', error);
            }
        }
        
        // Update counter
        let updateCount = 0;
        
        async function fetchAndCount() {
            await fetchData();
            updateCount++;
            document.getElementById('update-counter').textContent = 'Updates: ' + updateCount;
            
            // Flash the status dot to show update
            const dot = document.getElementById('status-dot');
            dot.style.transform = 'scale(1.5)';
            setTimeout(() => { dot.style.transform = 'scale(1)'; }, 200);
        }
        
        // Initial fetch and then every 5 seconds
        fetchAndCount();
        setInterval(fetchAndCount, 5000);
    </script>
</body>
</html>
'''


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/api/status')
def api_status():
    return jsonify(trading_state)


@app.route('/api/signals')
def api_signals():
    return jsonify({
        'signals': trading_state.get('signals', []),
        'open_trades': trading_state.get('open_trades', {}),
        'completed_trades': trading_state.get('completed_trades', [])
    })


# Start background updater when module loads (works with gunicorn)
def start_background_updater():
    updater_thread = threading.Thread(target=background_updater, daemon=True)
    updater_thread.start()
    print("Background updater started!")

# Start on module import (for gunicorn)
start_background_updater()


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("   CRYPTO TRADING SIGNALS - WEB DASHBOARD")
    print("=" * 60)
    print("\n   Starting server...")
    print("   Open in browser: http://localhost:8080")
    print("=" * 60 + "\n")
    
    import os
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port, debug=False)
