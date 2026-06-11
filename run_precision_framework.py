"""
PRECISION OPTION BUYING FRAMEWORK - RUNNER
==========================================

Runs the agentic framework on real NIFTY data and generates performance report.
"""

import sys
from datetime import datetime, date, timedelta
from typing import List, Dict, Optional
import math

# Add paths
sys.path.append('/Users/tusharaggarwal/Documents/AgenticTrading')

from agents.precision_option_buyer import (
    PrecisionOrchestrator, FrameworkConfig, MarketData,
    OptionType, ConsensusDecision, TradeResult
)


def calculate_indicators(df):
    """Calculate all required technical indicators"""
    import pandas as pd
    import numpy as np
    
    # EMAs
    df['ema_5'] = df['close'].ewm(span=5, adjust=False).mean()
    df['ema_9'] = df['close'].ewm(span=9, adjust=False).mean()
    df['ema_13'] = df['close'].ewm(span=13, adjust=False).mean()
    df['ema_20'] = df['close'].ewm(span=20, adjust=False).mean()
    df['ema_50'] = df['close'].ewm(span=50, adjust=False).mean()
    
    # RSI
    delta = df['close'].diff()
    gain = delta.where(delta > 0, 0)
    loss = (-delta).where(delta < 0, 0)
    avg_gain = gain.ewm(span=14, adjust=False).mean()
    avg_loss = loss.ewm(span=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, 0.0001)
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # MACD
    ema_12 = df['close'].ewm(span=12, adjust=False).mean()
    ema_26 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema_12 - ema_26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    
    # ATR
    high_low = df['high'] - df['low']
    high_close = abs(df['high'] - df['close'].shift(1))
    low_close = abs(df['low'] - df['close'].shift(1))
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr'] = tr.ewm(span=14, adjust=False).mean()
    
    # VWAP (daily reset)
    df['date'] = df.index.date if hasattr(df.index, 'date') else df['datetime'].dt.date
    df['vwap'] = df.groupby('date').apply(
        lambda x: (x['close'] * x['volume']).cumsum() / x['volume'].cumsum()
    ).reset_index(level=0, drop=True)
    
    # Volume ratio
    df['vol_sma'] = df['volume'].rolling(20).mean()
    df['volume_ratio'] = df['volume'] / df['vol_sma'].replace(0, 1)
    
    # Previous day high/low/close
    daily_hlc = df.groupby('date').agg({'high': 'max', 'low': 'min', 'close': 'last'})
    df['prev_day_high'] = df['date'].map(daily_hlc['high'].shift(1))
    df['prev_day_low'] = df['date'].map(daily_hlc['low'].shift(1))
    df['prev_day_close'] = df['date'].map(daily_hlc['close'].shift(1))
    
    return df


def fetch_real_data():
    """Fetch real NIFTY 5-minute data from TradingView"""
    print("\n📊 Fetching Real NIFTY 5-minute Data...")
    
    try:
        from tvDatafeed import TvDatafeed, Interval
        
        tv = TvDatafeed()
        df = tv.get_hist(
            symbol="NIFTY",
            exchange="NSE",
            interval=Interval.in_5_minute,
            n_bars=5000
        )
        
        if df is None or df.empty:
            raise ValueError("No data received")
            
        df = df.reset_index()
        df.columns = ['datetime', 'symbol', 'open', 'high', 'low', 'close', 'volume']
        df = df[['datetime', 'open', 'high', 'low', 'close', 'volume']]
        
        # Calculate indicators
        df = calculate_indicators(df)
        
        print(f"  ✓ Fetched {len(df)} candles")
        print(f"  ✓ Date range: {df['datetime'].min()} to {df['datetime'].max()}")
        
        return df
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return None


def run_precision_backtest():
    """Run backtest with the precision agentic framework"""
    
    print("=" * 70)
    print("   PRECISION OPTION BUYING - AGENTIC FRAMEWORK BACKTEST")
    print("=" * 70)
    
    # Fetch data
    df = fetch_real_data()
    if df is None:
        print("Failed to fetch data!")
        return
    
    # Initialize framework
    config = FrameworkConfig(
        initial_capital=500000,
        max_risk_per_trade_pct=0.025,  # 2.5% risk per trade
        max_daily_loss_pct=0.05,       # 5% daily loss limit
        max_daily_profit_pct=0.08,     # 8% daily profit target
        lot_size=50,
        max_lots=4,
        min_lots=1,
        default_rr_ratio=2.5,          # 1:2.5 R:R
        min_consensus_score=0.35,      # 35% consensus needed (more trades)
        min_agents_agree=1,            # Min 1 agent (trigger on strong signals)
        cooldown_after_loss=1,
        cooldown_after_win=0,
        max_trades_per_day=8,
    )
    
    orchestrator = PrecisionOrchestrator(config)
    
    print("\n⚙️  Framework Configuration:")
    print(f"   Capital: ₹{config.initial_capital:,.0f}")
    print(f"   Risk/Trade: {config.max_risk_per_trade_pct*100:.1f}%")
    print(f"   R:R Ratio: 1:{config.default_rr_ratio}")
    print(f"   Consensus: {config.min_consensus_score*100:.0f}%")
    print(f"   Min Agents: {config.min_agents_agree}")
    print(f"\n🤖 Active Agents:")
    for agent in orchestrator.agents:
        print(f"   • {agent.name} (weight: {agent.weight})")
    
    print("\n" + "=" * 70)
    print("   RUNNING BACKTEST...")
    print("=" * 70)
    
    # Track by date for daily reporting
    daily_results: Dict[date, Dict] = {}
    current_date = None
    decisions_log: List[ConsensusDecision] = []
    
    # Process each candle
    total_candles = len(df)
    for idx, row in df.iterrows():
        # Create MarketData object
        data = MarketData(
            timestamp=row['datetime'],
            open=row['open'],
            high=row['high'],
            low=row['low'],
            close=row['close'],
            volume=int(row['volume']),
            ema_5=row.get('ema_5'),
            ema_9=row.get('ema_9'),
            ema_13=row.get('ema_13'),
            ema_20=row.get('ema_20'),
            ema_50=row.get('ema_50'),
            rsi=row.get('rsi'),
            macd=row.get('macd'),
            macd_signal=row.get('macd_signal'),
            macd_hist=row.get('macd_hist'),
            atr=row.get('atr'),
            vwap=row.get('vwap'),
            volume_ratio=row.get('volume_ratio'),
            prev_day_high=row.get('prev_day_high'),
            prev_day_low=row.get('prev_day_low'),
            prev_day_close=row.get('prev_day_close'),
        )
        
        # Check for new day
        trade_date = data.timestamp.date()
        if current_date != trade_date:
            # Save previous day stats
            if current_date and current_date in daily_results:
                daily_results[current_date]['final_pnl'] = orchestrator.risk_manager.daily_pnl
                daily_results[current_date]['trades'] = orchestrator.risk_manager.daily_trades
                
            # Reset for new day
            current_date = trade_date
            orchestrator.reset_daily()
            daily_results[trade_date] = {
                'date': trade_date,
                'trades': 0,
                'final_pnl': 0,
            }
        
        # Process candle
        decision = orchestrator.process_candle(data)
        
        if decision:
            decisions_log.append(decision)
            
            # Log entry signals
            if decision.action in ["BUY_CE", "BUY_PE"]:
                print(f"\n🔔 {decision.timestamp}")
                print(f"   {decision.action} | Entry: {decision.entry_price:.2f} | SL: {decision.stop_loss:.2f} | Target: {decision.target:.2f}")
                print(f"   Lots: {decision.position_size} | Risk: ₹{decision.risk_per_trade:,.0f} | Confidence: {decision.confidence:.1%}")
                print(f"   Agents: {', '.join(decision.contributing_agents)}")
                
            # Log exits
            if decision.metadata.get('exit'):
                pnl = decision.metadata['pnl']
                symbol = "🟢" if pnl > 0 else "🔴"
                print(f"   {symbol} EXIT ({decision.metadata['reason']}): P&L ₹{pnl:,.2f}")
    
    # Final day stats
    if current_date:
        daily_results[current_date]['final_pnl'] = orchestrator.risk_manager.daily_pnl
        daily_results[current_date]['trades'] = orchestrator.risk_manager.daily_trades
    
    # Get statistics
    stats = orchestrator.get_statistics()
    
    print("\n" + "=" * 70)
    print("   📊 PERFORMANCE SUMMARY")
    print("=" * 70)
    
    if stats.get('error'):
        print(f"\n⚠️  {stats['error']}")
        return
    
    # Trade summary
    print(f"\n📈 TRADE STATISTICS:")
    print(f"   Total Trades: {stats['total_trades']}")
    print(f"   Winners: {stats['winners']} | Losers: {stats['losers']}")
    print(f"   Win Rate: {stats['win_rate']:.1f}%")
    print(f"   Profit Factor: {stats['profit_factor']:.2f}")
    
    print(f"\n💰 P&L SUMMARY:")
    print(f"   Total P&L: ₹{stats['total_pnl']:,.2f}")
    print(f"   Average Win: ₹{stats['avg_win']:,.2f}")
    print(f"   Average Loss: ₹{stats['avg_loss']:,.2f}")
    print(f"   Max Win: ₹{stats['max_win']:,.2f}")
    print(f"   Max Loss: ₹{stats['max_loss']:,.2f}")
    
    print(f"\n📊 BY OPTION TYPE:")
    print(f"   CALL Trades: {stats['call_trades']} | P&L: ₹{stats['call_pnl']:,.2f}")
    print(f"   PUT Trades: {stats['put_trades']} | P&L: ₹{stats['put_pnl']:,.2f}")
    
    # Return metrics
    data_days = len(daily_results)
    trading_days = len([d for d in daily_results.values() if d['trades'] > 0])
    
    if trading_days > 0:
        monthly_projection = (stats['total_pnl'] / trading_days) * 22
        annual_projection = monthly_projection * 12
        monthly_return = monthly_projection / config.initial_capital * 100
        annual_return = annual_projection / config.initial_capital * 100
        
        print(f"\n📅 PROJECTIONS:")
        print(f"   Data Days: {data_days} | Trading Days: {trading_days}")
        print(f"   Monthly Projection: ₹{monthly_projection:,.2f} ({monthly_return:.1f}%)")
        print(f"   Annual Projection: ₹{annual_projection:,.2f} ({annual_return:.1f}%)")
    
    # Daily breakdown
    print(f"\n📆 DAILY BREAKDOWN:")
    print("   " + "-" * 50)
    profitable_days = 0
    loss_days = 0
    for d, info in sorted(daily_results.items())[-20:]:  # Last 20 days
        if info['trades'] > 0:
            symbol = "🟢" if info['final_pnl'] > 0 else "🔴"
            print(f"   {d} | Trades: {info['trades']} | P&L: {symbol} ₹{info['final_pnl']:,.2f}")
            if info['final_pnl'] > 0:
                profitable_days += 1
            else:
                loss_days += 1
    
    print("   " + "-" * 50)
    print(f"   Profitable Days: {profitable_days} | Loss Days: {loss_days}")
    
    # Trade log
    print(f"\n📋 TRADE LOG (Last 15):")
    print("   " + "-" * 80)
    for trade in orchestrator.trade_history[-15:]:
        symbol = "🟢" if trade.pnl_rupees > 0 else "🔴"
        print(f"   {trade.entry_time.strftime('%Y-%m-%d %H:%M')} | {trade.option_type.value} | "
              f"Entry: {trade.entry_price:.2f} → Exit: {trade.exit_price:.2f} | "
              f"{symbol} ₹{trade.pnl_rupees:,.2f} ({trade.exit_reason})")
    
    print("\n" + "=" * 70)
    print("   ✅ BACKTEST COMPLETE")
    print("=" * 70)
    
    return orchestrator


if __name__ == "__main__":
    run_precision_backtest()
