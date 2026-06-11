"""
LIVE CRYPTO SIGNALS - REAL-TIME TRADING MONITOR
================================================

Connects to Binance real-time data and generates live trading signals
using the Indian trader strategies (5 EMA Reversal, 9/20 EMA Crossover).

Features:
- Real-time price monitoring
- Live signal generation
- Sound alerts for new signals
- Paper trading P&L tracking

Requirements:
- pip install python-binance websocket-client
"""

import sys
import time
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from dataclasses import dataclass, field
import os

sys.path.append('/Users/tusharaggarwal/Documents/AgenticTrading')


@dataclass
class LiveCandle:
    """Real-time candle data"""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    is_closed: bool = False


@dataclass
class LiveSignal:
    """Trading signal"""
    timestamp: datetime
    symbol: str
    action: str  # "BUY" or "SELL"
    strategy: str
    entry_price: float
    stop_loss: float
    target: float
    confidence: float


@dataclass
class PaperTrade:
    """Paper trade for tracking"""
    entry_time: datetime
    symbol: str
    action: str
    entry_price: float
    stop_loss: float
    target: float
    strategy: str
    status: str = "OPEN"  # OPEN, WIN, LOSS
    exit_price: Optional[float] = None
    exit_time: Optional[datetime] = None
    pnl: float = 0.0


class LiveCryptoTrader:
    """
    Live crypto trading signal generator using Indian trader strategies.
    """
    
    def __init__(self, symbols: List[str] = None, capital: float = 100000):
        self.symbols = symbols or ["BTCUSDT", "ETHUSDT"]
        self.capital = capital
        
        # Candle storage
        self.candles: Dict[str, List[LiveCandle]] = {s: [] for s in self.symbols}
        self.current_candle: Dict[str, LiveCandle] = {}
        
        # Indicators
        self.ema_5: Dict[str, float] = {}
        self.ema_9: Dict[str, float] = {}
        self.ema_20: Dict[str, float] = {}
        self.prev_ema_9: Dict[str, float] = {}
        self.prev_ema_20: Dict[str, float] = {}
        
        # 5 EMA Alert candles
        self.alert_candle_sell: Dict[str, Optional[Dict]] = {s: None for s in self.symbols}
        self.alert_candle_buy: Dict[str, Optional[Dict]] = {s: None for s in self.symbols}
        
        # Signals and trades
        self.signals: List[LiveSignal] = []
        self.paper_trades: List[PaperTrade] = []
        self.open_trades: Dict[str, PaperTrade] = {}
        
        # State
        self.running = False
        self.last_signal_time: Dict[str, datetime] = {}
        self.cooldown_seconds = 900  # 15 min cooldown between signals
        
    def calculate_ema(self, prices: List[float], period: int) -> float:
        """Calculate EMA"""
        if len(prices) < period:
            return prices[-1] if prices else 0
        
        multiplier = 2 / (period + 1)
        ema = prices[0]
        for price in prices[1:]:
            ema = (price * multiplier) + (ema * (1 - multiplier))
        return ema
    
    def update_indicators(self, symbol: str):
        """Update all indicators for a symbol"""
        candles = self.candles[symbol]
        if len(candles) < 20:
            return
        
        closes = [c.close for c in candles]
        
        # Store previous EMAs for crossover detection
        if symbol in self.ema_9:
            self.prev_ema_9[symbol] = self.ema_9[symbol]
            self.prev_ema_20[symbol] = self.ema_20[symbol]
        
        # Calculate new EMAs
        self.ema_5[symbol] = self.calculate_ema(closes, 5)
        self.ema_9[symbol] = self.calculate_ema(closes, 9)
        self.ema_20[symbol] = self.calculate_ema(closes, 20)
    
    def check_5ema_signal(self, symbol: str, candle: LiveCandle) -> Optional[LiveSignal]:
        """
        Check for Subhashish Pani's 5 EMA Reversal signal
        """
        if symbol not in self.ema_5:
            return None
        
        ema5 = self.ema_5[symbol]
        
        # Check for SELL alert candle (completely ABOVE 5 EMA)
        if candle.low > ema5:
            if self.alert_candle_sell[symbol] is None:
                self.alert_candle_sell[symbol] = {
                    'high': candle.high,
                    'low': candle.low,
                    'time': candle.timestamp
                }
            else:
                # Shift if new candle doesn't break previous low
                if candle.low >= self.alert_candle_sell[symbol]['low']:
                    self.alert_candle_sell[symbol] = {
                        'high': candle.high,
                        'low': candle.low,
                        'time': candle.timestamp
                    }
        
        # Check for BUY alert candle (completely BELOW 5 EMA)
        if candle.high < ema5:
            if self.alert_candle_buy[symbol] is None:
                self.alert_candle_buy[symbol] = {
                    'high': candle.high,
                    'low': candle.low,
                    'time': candle.timestamp
                }
            else:
                if candle.high <= self.alert_candle_buy[symbol]['high']:
                    self.alert_candle_buy[symbol] = {
                        'high': candle.high,
                        'low': candle.low,
                        'time': candle.timestamp
                    }
        
        # Check for SELL signal (break of alert low)
        if self.alert_candle_sell[symbol] and candle.low <= ema5:
            if candle.close < self.alert_candle_sell[symbol]['low']:
                alert = self.alert_candle_sell[symbol]
                sl = alert['high'] + (candle.close * 0.002)  # SL at alert high + buffer
                risk = sl - candle.close
                target = candle.close - (risk * 3)  # 1:3 R:R
                
                self.alert_candle_sell[symbol] = None
                
                return LiveSignal(
                    timestamp=candle.timestamp,
                    symbol=symbol,
                    action="SELL",
                    strategy="5 EMA Reversal SELL",
                    entry_price=candle.close,
                    stop_loss=sl,
                    target=target,
                    confidence=0.88
                )
        
        # Check for BUY signal (break of alert high)
        if self.alert_candle_buy[symbol] and candle.high >= ema5:
            if candle.close > self.alert_candle_buy[symbol]['high']:
                alert = self.alert_candle_buy[symbol]
                sl = alert['low'] - (candle.close * 0.002)
                risk = candle.close - sl
                target = candle.close + (risk * 3)
                
                self.alert_candle_buy[symbol] = None
                
                return LiveSignal(
                    timestamp=candle.timestamp,
                    symbol=symbol,
                    action="BUY",
                    strategy="5 EMA Reversal BUY",
                    entry_price=candle.close,
                    stop_loss=sl,
                    target=target,
                    confidence=0.75
                )
        
        return None
    
    def check_ema_crossover(self, symbol: str, candle: LiveCandle) -> Optional[LiveSignal]:
        """
        Check for Stock Burner's 9/20 EMA Crossover signal
        """
        if symbol not in self.ema_9 or symbol not in self.prev_ema_9:
            return None
        
        ema9 = self.ema_9[symbol]
        ema20 = self.ema_20[symbol]
        prev_ema9 = self.prev_ema_9[symbol]
        prev_ema20 = self.prev_ema_20[symbol]
        
        # Bearish crossover
        if prev_ema9 >= prev_ema20 and ema9 < ema20:
            if candle.close < ema9 and candle.close < ema20:
                if candle.close < candle.open:  # Red candle
                    sl = candle.high + (candle.close * 0.002)
                    risk = sl - candle.close
                    target = candle.close - (risk * 2)
                    
                    return LiveSignal(
                        timestamp=candle.timestamp,
                        symbol=symbol,
                        action="SELL",
                        strategy="9/20 EMA Bearish Cross",
                        entry_price=candle.close,
                        stop_loss=sl,
                        target=target,
                        confidence=0.80
                    )
        
        # Bullish crossover
        if prev_ema9 <= prev_ema20 and ema9 > ema20:
            if candle.close > ema9 and candle.close > ema20:
                if candle.close > candle.open:  # Green candle
                    sl = candle.low - (candle.close * 0.002)
                    risk = candle.close - sl
                    target = candle.close + (risk * 2)
                    
                    return LiveSignal(
                        timestamp=candle.timestamp,
                        symbol=symbol,
                        action="BUY",
                        strategy="9/20 EMA Bullish Cross",
                        entry_price=candle.close,
                        stop_loss=sl,
                        target=target,
                        confidence=0.70
                    )
        
        return None
    
    def check_signals(self, symbol: str, candle: LiveCandle) -> Optional[LiveSignal]:
        """Check all strategies for signals"""
        
        # Cooldown check
        if symbol in self.last_signal_time:
            if (candle.timestamp - self.last_signal_time[symbol]).total_seconds() < self.cooldown_seconds:
                return None
        
        # Check if we already have an open trade for this symbol
        if symbol in self.open_trades:
            return None
        
        # Check 5 EMA first (primary strategy)
        signal = self.check_5ema_signal(symbol, candle)
        if signal:
            self.last_signal_time[symbol] = candle.timestamp
            return signal
        
        # Check 9/20 EMA crossover
        signal = self.check_ema_crossover(symbol, candle)
        if signal:
            self.last_signal_time[symbol] = candle.timestamp
            return signal
        
        return None
    
    def check_open_trades(self, symbol: str, candle: LiveCandle):
        """Check if any open trades should be closed"""
        if symbol not in self.open_trades:
            return
        
        trade = self.open_trades[symbol]
        
        if trade.action == "BUY":
            # Check stop loss
            if candle.low <= trade.stop_loss:
                trade.status = "LOSS"
                trade.exit_price = trade.stop_loss
                trade.exit_time = candle.timestamp
                trade.pnl = (trade.exit_price - trade.entry_price) / trade.entry_price * 100
                del self.open_trades[symbol]
                self.paper_trades.append(trade)
                print(f"\n🔴 STOP LOSS HIT: {symbol} | Loss: {trade.pnl:.2f}%")
            # Check target
            elif candle.high >= trade.target:
                trade.status = "WIN"
                trade.exit_price = trade.target
                trade.exit_time = candle.timestamp
                trade.pnl = (trade.exit_price - trade.entry_price) / trade.entry_price * 100
                del self.open_trades[symbol]
                self.paper_trades.append(trade)
                print(f"\n🟢 TARGET HIT: {symbol} | Profit: {trade.pnl:.2f}%")
        
        elif trade.action == "SELL":
            # Check stop loss
            if candle.high >= trade.stop_loss:
                trade.status = "LOSS"
                trade.exit_price = trade.stop_loss
                trade.exit_time = candle.timestamp
                trade.pnl = (trade.entry_price - trade.exit_price) / trade.entry_price * 100
                del self.open_trades[symbol]
                self.paper_trades.append(trade)
                print(f"\n🔴 STOP LOSS HIT: {symbol} | Loss: {trade.pnl:.2f}%")
            # Check target
            elif candle.low <= trade.target:
                trade.status = "WIN"
                trade.exit_price = trade.target
                trade.exit_time = candle.timestamp
                trade.pnl = (trade.entry_price - trade.exit_price) / trade.entry_price * 100
                del self.open_trades[symbol]
                self.paper_trades.append(trade)
                print(f"\n🟢 TARGET HIT: {symbol} | Profit: {trade.pnl:.2f}%")
    
    def process_candle(self, symbol: str, candle: LiveCandle):
        """Process a completed candle"""
        # Add to history
        self.candles[symbol].append(candle)
        if len(self.candles[symbol]) > 100:
            self.candles[symbol].pop(0)
        
        # Update indicators
        self.update_indicators(symbol)
        
        # Check open trades
        self.check_open_trades(symbol, candle)
        
        # Check for new signals
        signal = self.check_signals(symbol, candle)
        
        if signal:
            self.signals.append(signal)
            
            # Create paper trade
            trade = PaperTrade(
                entry_time=signal.timestamp,
                symbol=signal.symbol,
                action=signal.action,
                entry_price=signal.entry_price,
                stop_loss=signal.stop_loss,
                target=signal.target,
                strategy=signal.strategy
            )
            self.open_trades[symbol] = trade
            
            # Print signal
            self.print_signal(signal)
    
    def print_signal(self, signal: LiveSignal):
        """Print a trading signal"""
        action_emoji = "🟢 BUY" if signal.action == "BUY" else "🔴 SELL"
        risk = abs(signal.entry_price - signal.stop_loss)
        reward = abs(signal.target - signal.entry_price)
        rr = reward / risk if risk > 0 else 0
        
        print("\n" + "=" * 60)
        print(f"🚨 NEW SIGNAL - {signal.timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 60)
        print(f"   Symbol: {signal.symbol}")
        print(f"   Action: {action_emoji}")
        print(f"   Strategy: {signal.strategy}")
        print(f"   Confidence: {signal.confidence:.0%}")
        print("-" * 40)
        print(f"   Entry: ${signal.entry_price:,.2f}")
        print(f"   Stop Loss: ${signal.stop_loss:,.2f}")
        print(f"   Target: ${signal.target:,.2f}")
        print(f"   Risk:Reward: 1:{rr:.1f}")
        print("=" * 60)
        
    
    def print_status(self):
        """Print current status"""
        os.system('clear' if os.name == 'posix' else 'cls')
        
        print("=" * 70)
        print("   LIVE CRYPTO TRADING SIGNALS")
        print(f"   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 70)
        
        # Current prices
        print("\n📊 CURRENT PRICES & INDICATORS:")
        print("-" * 50)
        for symbol in self.symbols:
            if symbol in self.current_candle:
                candle = self.current_candle[symbol]
                ema5 = self.ema_5.get(symbol, 0)
                ema9 = self.ema_9.get(symbol, 0)
                ema20 = self.ema_20.get(symbol, 0)
                
                trend = "📈" if ema9 > ema20 else "📉"
                
                print(f"   {symbol}: ${candle.close:,.2f} {trend}")
                print(f"      EMA 5: ${ema5:,.2f} | EMA 9: ${ema9:,.2f} | EMA 20: ${ema20:,.2f}")
                
                # Alert candle status
                if self.alert_candle_sell[symbol]:
                    print(f"      🔔 Sell Alert: Low ${self.alert_candle_sell[symbol]['low']:,.2f}")
                if self.alert_candle_buy[symbol]:
                    print(f"      🔔 Buy Alert: High ${self.alert_candle_buy[symbol]['high']:,.2f}")
        
        # Open trades
        print("\n📈 OPEN TRADES:")
        print("-" * 50)
        if self.open_trades:
            for symbol, trade in self.open_trades.items():
                current_price = self.current_candle.get(symbol)
                if current_price:
                    if trade.action == "BUY":
                        pnl = (current_price.close - trade.entry_price) / trade.entry_price * 100
                    else:
                        pnl = (trade.entry_price - current_price.close) / trade.entry_price * 100
                    pnl_emoji = "🟢" if pnl > 0 else "🔴"
                    print(f"   {symbol} {trade.action} @ ${trade.entry_price:,.2f} | {pnl_emoji} {pnl:+.2f}%")
                    print(f"      SL: ${trade.stop_loss:,.2f} | Target: ${trade.target:,.2f}")
        else:
            print("   No open trades")
        
        # Recent signals
        print("\n📋 RECENT SIGNALS:")
        print("-" * 50)
        for signal in self.signals[-5:]:
            emoji = "🟢" if signal.action == "BUY" else "🔴"
            print(f"   {signal.timestamp.strftime('%H:%M')} | {signal.symbol} {emoji} {signal.action}")
            print(f"      {signal.strategy} @ ${signal.entry_price:,.2f}")
        
        # Paper trading stats
        if self.paper_trades:
            wins = len([t for t in self.paper_trades if t.status == "WIN"])
            losses = len([t for t in self.paper_trades if t.status == "LOSS"])
            total_pnl = sum(t.pnl for t in self.paper_trades)
            
            print("\n📊 PAPER TRADING STATS:")
            print("-" * 50)
            print(f"   Trades: {len(self.paper_trades)} | Wins: {wins} | Losses: {losses}")
            print(f"   Win Rate: {wins/(wins+losses)*100:.1f}%" if (wins+losses) > 0 else "   Win Rate: N/A")
            print(f"   Total P&L: {total_pnl:+.2f}%")
        
        print("\n" + "=" * 70)
        print("   Press Ctrl+C to stop")
        print("=" * 70)
    
    def fetch_historical_data(self, symbol: str, interval: str = "15m", limit: int = 50):
        """Fetch historical candles to initialize indicators"""
        try:
            from binance.client import Client
            
            client = Client()  # No API key needed for public data
            
            klines = client.get_klines(
                symbol=symbol,
                interval=interval,
                limit=limit
            )
            
            for kline in klines:
                candle = LiveCandle(
                    timestamp=datetime.fromtimestamp(kline[0] / 1000),
                    open=float(kline[1]),
                    high=float(kline[2]),
                    low=float(kline[3]),
                    close=float(kline[4]),
                    volume=float(kline[5]),
                    is_closed=True
                )
                self.candles[symbol].append(candle)
            
            self.update_indicators(symbol)
            print(f"  ✓ Loaded {len(klines)} historical candles for {symbol}")
            
        except Exception as e:
            print(f"  ✗ Error loading history for {symbol}: {e}")
    
    def start_websocket(self, symbol: str, interval: str = "15m"):
        """Start websocket for real-time data"""
        try:
            from binance.client import Client
            from binance import ThreadedWebsocketManager
            
            def handle_socket_message(msg):
                if msg.get('e') == 'kline':
                    kline = msg['k']
                    
                    candle = LiveCandle(
                        timestamp=datetime.fromtimestamp(kline['t'] / 1000),
                        open=float(kline['o']),
                        high=float(kline['h']),
                        low=float(kline['l']),
                        close=float(kline['c']),
                        volume=float(kline['v']),
                        is_closed=kline['x']
                    )
                    
                    self.current_candle[symbol] = candle
                    
                    if candle.is_closed:
                        self.process_candle(symbol, candle)
            
            twm = ThreadedWebsocketManager()
            twm.start()
            
            stream_name = f"{symbol.lower()}@kline_{interval}"
            twm.start_kline_socket(callback=handle_socket_message, symbol=symbol, interval=interval)
            
            return twm
            
        except Exception as e:
            print(f"  ✗ Error starting websocket for {symbol}: {e}")
            return None
    
    def run_polling_mode(self, interval_seconds: int = 60):
        """Run in polling mode (no websocket required)"""
        try:
            from binance.client import Client
            
            client = Client()
            self.running = True
            
            print("\n🚀 Starting Live Crypto Monitor (Polling Mode)...")
            print(f"   Symbols: {', '.join(self.symbols)}")
            print(f"   Interval: 15 minutes")
            print(f"   Polling every: {interval_seconds} seconds")
            
            # Load historical data
            print("\n📊 Loading historical data...")
            for symbol in self.symbols:
                self.fetch_historical_data(symbol, "15m", 50)
            
            print("\n✅ Monitor started! Watching for signals...\n")
            
            last_candle_time = {}
            
            while self.running:
                try:
                    for symbol in self.symbols:
                        # Get latest klines
                        klines = client.get_klines(
                            symbol=symbol,
                            interval="15m",
                            limit=2
                        )
                        
                        if klines:
                            # Current (incomplete) candle
                            current = klines[-1]
                            candle = LiveCandle(
                                timestamp=datetime.fromtimestamp(current[0] / 1000),
                                open=float(current[1]),
                                high=float(current[2]),
                                low=float(current[3]),
                                close=float(current[4]),
                                volume=float(current[5]),
                                is_closed=False
                            )
                            self.current_candle[symbol] = candle
                            
                            # Check if previous candle is new
                            prev = klines[-2]
                            prev_time = datetime.fromtimestamp(prev[0] / 1000)
                            
                            if symbol not in last_candle_time or prev_time > last_candle_time[symbol]:
                                prev_candle = LiveCandle(
                                    timestamp=prev_time,
                                    open=float(prev[1]),
                                    high=float(prev[2]),
                                    low=float(prev[3]),
                                    close=float(prev[4]),
                                    volume=float(prev[5]),
                                    is_closed=True
                                )
                                self.process_candle(symbol, prev_candle)
                                last_candle_time[symbol] = prev_time
                            
                            # Check open trades with current price
                            self.check_open_trades(symbol, candle)
                    
                    # Print status
                    self.print_status()
                    
                    time.sleep(interval_seconds)
                    
                except KeyboardInterrupt:
                    break
                except Exception as e:
                    print(f"Error: {e}")
                    time.sleep(5)
            
        except ImportError:
            print("\n❌ python-binance not installed!")
            print("   Run: pip install python-binance")
            return
        except Exception as e:
            print(f"Error: {e}")
    
    def run_simulation(self):
        """Run a quick simulation with recent data"""
        print("\n" + "=" * 70)
        print("   LIVE SIMULATION - Using Recent Candles")
        print("=" * 70)
        
        try:
            from binance.client import Client
            
            client = Client()
            
            for symbol in self.symbols:
                print(f"\n📊 Processing {symbol}...")
                
                # Get last 100 candles
                klines = client.get_klines(
                    symbol=symbol,
                    interval="15m",
                    limit=100
                )
                
                print(f"   Loaded {len(klines)} candles")
                
                for kline in klines:
                    candle = LiveCandle(
                        timestamp=datetime.fromtimestamp(kline[0] / 1000),
                        open=float(kline[1]),
                        high=float(kline[2]),
                        low=float(kline[3]),
                        close=float(kline[4]),
                        volume=float(kline[5]),
                        is_closed=True
                    )
                    self.current_candle[symbol] = candle
                    self.process_candle(symbol, candle)
            
            # Print final stats
            print("\n" + "=" * 70)
            print("   📊 SIMULATION RESULTS")
            print("=" * 70)
            
            print(f"\n   Total Signals Generated: {len(self.signals)}")
            
            if self.paper_trades:
                wins = len([t for t in self.paper_trades if t.status == "WIN"])
                losses = len([t for t in self.paper_trades if t.status == "LOSS"])
                total_pnl = sum(t.pnl for t in self.paper_trades)
                
                print(f"   Completed Trades: {len(self.paper_trades)}")
                print(f"   Wins: {wins} | Losses: {losses}")
                print(f"   Win Rate: {wins/(wins+losses)*100:.1f}%" if (wins+losses) > 0 else "")
                print(f"   Total P&L: {total_pnl:+.2f}%")
            
            if self.open_trades:
                print(f"\n   Open Trades: {len(self.open_trades)}")
                for symbol, trade in self.open_trades.items():
                    print(f"      {symbol} {trade.action} @ ${trade.entry_price:,.2f}")
            
            print("\n   Recent Signals:")
            for signal in self.signals[-10:]:
                emoji = "🟢" if signal.action == "BUY" else "🔴"
                print(f"      {signal.timestamp.strftime('%m-%d %H:%M')} | {signal.symbol} {emoji} | {signal.strategy}")
            
        except ImportError:
            print("\n❌ python-binance not installed!")
            print("   Run: pip install python-binance")
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()


def main():
    print("=" * 70)
    print("   LIVE CRYPTO TRADING SIGNALS")
    print("   Using Indian Trader Strategies (5 EMA + 9/20 EMA)")
    print("=" * 70)
    
    trader = LiveCryptoTrader(
        symbols=["BTCUSDT", "ETHUSDT"],
        capital=100000
    )
    
    print("\nSelect mode:")
    print("  1. Quick Simulation (test with recent data)")
    print("  2. Live Polling Mode (real-time monitoring)")
    print("  3. Exit")
    
    try:
        choice = input("\nEnter choice (1/2/3): ").strip()
    except:
        choice = "1"
    
    if choice == "1":
        trader.run_simulation()
    elif choice == "2":
        trader.run_polling_mode(interval_seconds=30)
    else:
        print("Exiting...")


if __name__ == "__main__":
    main()
