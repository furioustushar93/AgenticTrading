"""
MARKET WIZARDS STRATEGY RUNNER
==============================

Runs all Market Wizards strategies on live/historical data
and generates signals with full risk management.
"""

import sys
sys.path.append('/Users/tusharaggarwal/Documents/AgenticTrading')

from datetime import datetime, timedelta
from typing import List, Dict
import time

from strategies.market_wizards import (
    MarketData, TradeSignal, SignalType,
    SeykotaEMACrossover, TurtleBreakout, PTJDefensiveMacro,
    MinerviniSEPA, DarvasBox, LivermorePivotalPoint,
    MarketWizardsOrchestrator
)
from strategies.risk_manager import PortfolioRiskManager
from strategies.options_strategies import PutCreditSpread


def fetch_crypto_data(symbol: str = "BTCUSDT", bars: int = 300):
    """Fetch real crypto data from Binance via CoinGecko/Binance"""
    try:
        from tvDatafeed import TvDatafeed, Interval
        
        tv = TvDatafeed()
        
        if symbol == "BTCUSDT":
            df = tv.get_hist("BTCUSDT", "BINANCE", Interval.in_15_minute, n_bars=bars)
        elif symbol == "ETHUSDT":
            df = tv.get_hist("ETHUSDT", "BINANCE", Interval.in_15_minute, n_bars=bars)
        else:
            df = tv.get_hist("NIFTY", "NSE", Interval.in_15_minute, n_bars=bars)
        
        if df is None or df.empty:
            raise ValueError("No data received")
        
        df = df.reset_index()
        
        history = []
        for _, row in df.iterrows():
            bar = MarketData(
                timestamp=row['datetime'],
                open=float(row['open']),
                high=float(row['high']),
                low=float(row['low']),
                close=float(row['close']),
                volume=float(row['volume'])
            )
            history.append(bar)
        
        return history
        
    except Exception as e:
        print(f"Error fetching data: {e}")
        return None


def run_backtest(history: List[MarketData], initial_capital: float = 100000):
    """Run backtest on historical data"""
    
    print("\n" + "=" * 70)
    print("MARKET WIZARDS BACKTEST")
    print("=" * 70)
    
    if not history:
        print("No data available")
        return
    
    print(f"\nData: {len(history)} bars")
    print(f"Period: {history[0].timestamp} to {history[-1].timestamp}")
    print(f"Initial Capital: ${initial_capital:,.2f}")
    
    # Initialize
    orchestrator = MarketWizardsOrchestrator(account_equity=initial_capital)
    risk_manager = PortfolioRiskManager(initial_equity=initial_capital)
    
    # Track results
    all_signals: List[TradeSignal] = []
    trades: List[dict] = []
    equity_curve = [initial_capital]
    
    # Process each bar
    for i in range(200, len(history)):  # Need 200 bars for SMAs
        current = history[i]
        past = history[:i]
        
        # Update positions with current price
        for symbol in list(risk_manager.positions.keys()):
            risk_manager.update_position(symbol, current.close)
        
        # Check exits
        exits = risk_manager.check_exits(current.timestamp)
        for symbol, reason in exits:
            result = risk_manager.close_position(symbol, current.close)
            if result:
                trades.append(result)
                orchestrator.performance[result['strategy']]['wins' if result['win'] else 'losses'] += 1
                orchestrator.performance[result['strategy']]['pnl'] += result['pnl']
        
        # Generate new signals
        signals = orchestrator.process_bar(current, past)
        
        for signal in signals:
            # Validate through risk manager
            approved, reason, size = risk_manager.validate_new_trade(
                symbol=signal.symbol,
                entry=signal.entry_price,
                stop=signal.stop_loss,
                target=signal.target,
                strategy=signal.strategy_name
            )
            
            if approved and size > 0:
                direction = "LONG" if signal.signal_type == SignalType.LONG else "SHORT"
                risk_manager.add_position(
                    symbol=signal.symbol,
                    entry=signal.entry_price,
                    stop=signal.stop_loss,
                    target=signal.target,
                    size=size,
                    direction=direction,
                    strategy=signal.strategy_name
                )
                all_signals.append(signal)
        
        # Update equity curve
        equity_curve.append(risk_manager.equity)
    
    # Close any remaining positions
    for symbol in list(risk_manager.positions.keys()):
        result = risk_manager.close_position(symbol, history[-1].close)
        if result:
            trades.append(result)
    
    # Print results
    print("\n" + "-" * 70)
    print("RESULTS")
    print("-" * 70)
    
    print(f"\nTotal Signals: {len(all_signals)}")
    print(f"Total Trades: {len(trades)}")
    
    if trades:
        wins = len([t for t in trades if t['win']])
        losses = len(trades) - wins
        total_pnl = sum(t['pnl'] for t in trades)
        
        print(f"Wins: {wins} | Losses: {losses}")
        print(f"Win Rate: {wins/len(trades)*100:.1f}%")
        print(f"Total P&L: ${total_pnl:,.2f}")
        print(f"Final Equity: ${risk_manager.equity:,.2f}")
        print(f"Return: {(risk_manager.equity/initial_capital - 1)*100:+.2f}%")
        
        # Max drawdown
        peak = initial_capital
        max_dd = 0
        for eq in equity_curve:
            peak = max(peak, eq)
            dd = (peak - eq) / peak
            max_dd = max(max_dd, dd)
        print(f"Max Drawdown: {max_dd*100:.1f}%")
    
    # Strategy breakdown
    print("\n" + "-" * 70)
    print("STRATEGY BREAKDOWN")
    print("-" * 70)
    
    for name, perf in orchestrator.performance.items():
        total = perf['wins'] + perf['losses']
        if total > 0:
            wr = perf['wins'] / total * 100
            print(f"\n{name}:")
            print(f"  Trades: {total} | Win Rate: {wr:.1f}% | P&L: ${perf['pnl']:,.2f}")
    
    # Recent signals
    print("\n" + "-" * 70)
    print("RECENT SIGNALS")
    print("-" * 70)
    
    for signal in all_signals[-10:]:
        emoji = "🟢" if signal.signal_type == SignalType.LONG else "🔴"
        print(f"\n{signal.timestamp.strftime('%Y-%m-%d %H:%M')} | {emoji} {signal.signal_type.value}")
        print(f"  Strategy: {signal.strategy_name}")
        print(f"  Entry: ${signal.entry_price:,.2f} | Stop: ${signal.stop_loss:,.2f} | Target: ${signal.target:,.2f}")
        print(f"  Confidence: {signal.confidence:.0%}")
        print(f"  Reason: {signal.reason[:80]}...")
    
    return {
        'signals': all_signals,
        'trades': trades,
        'equity_curve': equity_curve,
        'final_equity': risk_manager.equity
    }


def run_live_monitor():
    """Run live monitoring mode"""
    print("\n" + "=" * 70)
    print("MARKET WIZARDS - LIVE SIGNAL MONITOR")
    print("=" * 70)
    
    orchestrator = MarketWizardsOrchestrator(account_equity=100000)
    
    symbols = ["BTCUSDT", "ETHUSDT"]
    
    print(f"\nMonitoring: {', '.join(symbols)}")
    print("Press Ctrl+C to stop\n")
    
    while True:
        try:
            for symbol in symbols:
                history = fetch_crypto_data(symbol, bars=250)
                if not history:
                    continue
                
                current = history[-1]
                past = history[:-1]
                
                signals = orchestrator.process_bar(current, past)
                
                if signals:
                    for signal in signals:
                        emoji = "🟢 BUY" if signal.signal_type == SignalType.LONG else "🔴 SELL"
                        print(f"\n{'='*60}")
                        print(f"🚨 NEW SIGNAL - {datetime.now().strftime('%H:%M:%S')}")
                        print(f"{'='*60}")
                        print(f"  Symbol: {symbol}")
                        print(f"  Action: {emoji}")
                        print(f"  Strategy: {signal.strategy_name}")
                        print(f"  Entry: ${signal.entry_price:,.2f}")
                        print(f"  Stop: ${signal.stop_loss:,.2f}")
                        print(f"  Target: ${signal.target:,.2f}")
                        print(f"  Confidence: {signal.confidence:.0%}")
                        print(f"  Reason: {signal.reason}")
                else:
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] {symbol}: ${current.close:,.2f} - No signal")
            
            time.sleep(60)  # Check every minute
            
        except KeyboardInterrupt:
            print("\n\nStopping monitor...")
            break
        except Exception as e:
            print(f"Error: {e}")
            time.sleep(30)


def main():
    print("=" * 70)
    print("MARKET WIZARDS TRADING STRATEGIES")
    print("Implementing: Seykota, Turtle, PTJ, Minervini, Darvas, Livermore")
    print("=" * 70)
    
    print("\nSelect mode:")
    print("  1. Backtest on BTC (recommended)")
    print("  2. Backtest on ETH")
    print("  3. Backtest on NIFTY")
    print("  4. Live Monitor")
    print("  5. Demo with sample data")
    
    try:
        choice = input("\nEnter choice (1-5): ").strip()
    except:
        choice = "5"
    
    if choice == "1":
        print("\nFetching BTC data...")
        history = fetch_crypto_data("BTCUSDT", bars=500)
        if history:
            run_backtest(history)
        else:
            print("Failed to fetch data")
    
    elif choice == "2":
        print("\nFetching ETH data...")
        history = fetch_crypto_data("ETHUSDT", bars=500)
        if history:
            run_backtest(history)
        else:
            print("Failed to fetch data")
    
    elif choice == "3":
        print("\nFetching NIFTY data...")
        history = fetch_crypto_data("NIFTY", bars=500)
        if history:
            run_backtest(history)
        else:
            print("Failed to fetch data")
    
    elif choice == "4":
        run_live_monitor()
    
    else:
        # Demo with sample data
        print("\nRunning demo with synthetic data...")
        import random
        
        history = []
        price = 50000.0  # BTC-like price
        for i in range(500):
            change = random.gauss(0.0002, 0.015)  # Slight upward drift
            price *= (1 + change)
            bar = MarketData(
                timestamp=datetime.now() - timedelta(minutes=15*(500-i)),
                open=price * 0.999,
                high=price * (1 + abs(random.gauss(0, 0.005))),
                low=price * (1 - abs(random.gauss(0, 0.005))),
                close=price,
                volume=random.randint(100, 1000)
            )
            history.append(bar)
        
        run_backtest(history)


if __name__ == "__main__":
    main()
