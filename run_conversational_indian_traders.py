"""
CONVERSATIONAL INDIAN TRADER AGENTS - RUNNER
=============================================

Agents communicate using strategies from:
- Subhashish Pani (5 EMA Reversal)
- Stock Burner (Big Bar + 9/20 EMA)
- Anish Singh Thakur (ORB + Bull/Bear Traps)
"""

import sys
from datetime import datetime, date, time
from typing import Dict

sys.path.append('/Users/tusharaggarwal/Documents/AgenticTrading')

from agents.conversational_indian_traders import (
    IndianTraderOrchestrator, MarketSnapshot
)


def calculate_indicators(df):
    import pandas as pd
    
    df['ema_5'] = df['close'].ewm(span=5, adjust=False).mean()
    df['ema_9'] = df['close'].ewm(span=9, adjust=False).mean()
    df['ema_20'] = df['close'].ewm(span=20, adjust=False).mean()
    df['ema_50'] = df['close'].ewm(span=50, adjust=False).mean()
    
    delta = df['close'].diff()
    gain = delta.where(delta > 0, 0)
    loss = (-delta).where(delta < 0, 0)
    avg_gain = gain.ewm(span=14, adjust=False).mean()
    avg_loss = loss.ewm(span=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, 0.0001)
    df['rsi'] = 100 - (100 / (1 + rs))
    
    ema_12 = df['close'].ewm(span=12, adjust=False).mean()
    ema_26 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema_12 - ema_26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    
    high_low = df['high'] - df['low']
    high_close = abs(df['high'] - df['close'].shift(1))
    low_close = abs(df['low'] - df['close'].shift(1))
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr'] = tr.ewm(span=14, adjust=False).mean()
    
    df['date'] = df.index.date if hasattr(df.index, 'date') else df['datetime'].dt.date
    df['vwap'] = df.groupby('date').apply(
        lambda x: (x['close'] * x['volume']).cumsum() / x['volume'].cumsum()
    ).reset_index(level=0, drop=True)
    
    df['vol_sma'] = df['volume'].rolling(20).mean()
    df['volume_ratio'] = df['volume'] / df['vol_sma'].replace(0, 1)
    
    daily_hlc = df.groupby('date').agg({'high': 'max', 'low': 'min', 'close': 'last'})
    df['prev_day_high'] = df['date'].map(daily_hlc['high'].shift(1))
    df['prev_day_low'] = df['date'].map(daily_hlc['low'].shift(1))
    
    return df


def fetch_real_data():
    print("\n📊 Fetching Real NIFTY Data (Extended Period)...")
    
    try:
        from tvDatafeed import TvDatafeed, Interval
        import pandas as pd
        import time as tm
        
        tv = TvDatafeed()
        
        all_data = []
        
        # Fetch maximum data in multiple batches
        # TradingView allows ~5000 bars per request
        # We'll fetch multiple times to get more history
        
        print("  Fetching batch 1 (most recent)...")
        df1 = tv.get_hist(
            symbol="NIFTY",
            exchange="NSE",
            interval=Interval.in_5_minute,
            n_bars=5000
        )
        if df1 is not None and not df1.empty:
            all_data.append(df1)
            print(f"    ✓ Got {len(df1)} candles")
        
        tm.sleep(1)  # Rate limiting
        
        # Try to get older data by using different approach
        # Fetch 15-min data and also combine for longer history
        print("  Fetching batch 2 (15-min for extended history)...")
        df2 = tv.get_hist(
            symbol="NIFTY",
            exchange="NSE",
            interval=Interval.in_15_minute,
            n_bars=5000
        )
        
        if df2 is not None and not df2.empty:
            print(f"    ✓ Got {len(df2)} 15-min candles (for reference)")
            # Get the date range from 15-min data
            print(f"    15-min data range: {df2.index.min()} to {df2.index.max()}")
        
        # Combine and process
        if not all_data:
            raise ValueError("No data received")
        
        df = all_data[0]
        df = df.reset_index()
        df.columns = ['datetime', 'symbol', 'open', 'high', 'low', 'close', 'volume']
        df = df[['datetime', 'open', 'high', 'low', 'close', 'volume']]
        df = calculate_indicators(df)
        
        # Calculate period
        start_date = df['datetime'].min()
        end_date = df['datetime'].max()
        trading_days = df['datetime'].dt.date.nunique()
        months = (end_date - start_date).days / 30
        
        print(f"\n  ✓ Total: {len(df)} candles")
        print(f"  ✓ Period: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
        print(f"  ✓ Duration: ~{months:.1f} months ({trading_days} trading days)")
        
        return df
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return None


def run_backtest():
    print("=" * 70)
    print("   CONVERSATIONAL INDIAN TRADER AGENTS")
    print("   Subhashish Pani | Stock Burner | Anish Singh Thakur")
    print("=" * 70)
    
    df = fetch_real_data()
    if df is None:
        return
    
    # Set verbose=False for cleaner output, True to see all conversations
    orchestrator = IndianTraderOrchestrator(capital=500000, verbose=False)
    
    print("\n🎯 Agents & Their Strategies:")
    for agent in orchestrator.agents:
        print(f"   • {agent.name}")
        print(f"     Style: {agent.trader_style}")
    
    print("\n" + "=" * 70)
    print("   RUNNING BACKTEST (Agents discussing each candle...)")
    print("=" * 70)
    
    trade_count = 0
    
    for idx, row in df.iterrows():
        data = MarketSnapshot(
            timestamp=row['datetime'],
            open=row['open'],
            high=row['high'],
            low=row['low'],
            close=row['close'],
            volume=int(row['volume']),
            ema_5=row.get('ema_5'),
            ema_9=row.get('ema_9'),
            ema_20=row.get('ema_20'),
            ema_50=row.get('ema_50'),
            rsi=row.get('rsi'),
            macd=row.get('macd'),
            macd_signal=row.get('macd_signal'),
            atr=row.get('atr'),
            vwap=row.get('vwap'),
            volume_ratio=row.get('volume_ratio'),
            prev_day_high=row.get('prev_day_high'),
            prev_day_low=row.get('prev_day_low'),
        )
        
        decision = orchestrator.process_candle(data)
        
        if decision and decision.action in ["BUY_CE", "BUY_PE"]:
            trade_count += 1
            conv = decision.conversation
            
            print(f"\n{'='*70}")
            print(f"🔔 TRADE #{trade_count} @ {decision.timestamp}")
            print(f"{'='*70}")
            print(f"📍 NIFTY: {conv.market_data.close:.2f}")
            print(f"\n💬 AGENT DISCUSSION:")
            print("-" * 50)
            
            # Show key messages
            for msg in conv.messages:
                if msg.trade_recommendation or msg.opinion.value in ["STRONGLY_BEARISH", "STRONGLY_BULLISH", "BEARISH", "BULLISH"]:
                    emoji = {
                        "STRONGLY_BULLISH": "🟢🟢", "BULLISH": "🟢",
                        "NEUTRAL": "⚪", "BEARISH": "🔴",
                        "STRONGLY_BEARISH": "🔴🔴", "NO_SETUP": "⏸️"
                    }.get(msg.opinion.value, "")
                    
                    print(f"\n[{msg.agent_name}] {emoji}")
                    print(f"  Style: {msg.trader_style}")
                    if msg.setup_name:
                        print(f"  Setup: {msg.setup_name}")
                    short_msg = msg.message[:120] + "..." if len(msg.message) > 120 else msg.message
                    print(f'  "{short_msg}"')
                    if msg.trade_recommendation:
                        print(f"  → {msg.trade_recommendation} @ {msg.entry_price:.2f}")
            
            print(f"\n{'='*50}")
            print(f"🏆 CONSENSUS DECISION:")
            print(f"   Action: {decision.action}")
            print(f"   Strategy: {decision.strategy_used}")
            print(f"   Entry: {decision.entry_price:.2f} | SL: {decision.stop_loss:.2f} | Target: {decision.target:.2f}")
            print(f"   Lots: {decision.lots}")
            print(f"   Supporting: {', '.join(decision.supporting_agents)}")
            if decision.opposing_agents:
                print(f"   Opposing: {', '.join(decision.opposing_agents)}")
    
    # Results
    stats = orchestrator.get_statistics()
    
    print("\n" + "=" * 70)
    print("   📊 PERFORMANCE SUMMARY")
    print("=" * 70)
    
    if stats.get('error'):
        print(f"\n⚠️  {stats['error']}")
        return
    
    print(f"\n📈 TRADE STATISTICS:")
    print(f"   Total Trades: {stats['total_trades']}")
    print(f"   Winners: {stats['winners']} | Losers: {stats['losers']}")
    print(f"   Win Rate: {stats['win_rate']:.1f}%")
    print(f"   Profit Factor: {stats['profit_factor']:.2f}")
    
    print(f"\n💰 P&L:")
    print(f"   Total P&L: ₹{stats['total_pnl']:,.2f}")
    print(f"   Avg Win: ₹{stats['avg_win']:,.2f}")
    print(f"   Avg Loss: ₹{stats['avg_loss']:,.2f}")
    
    print(f"\n🎯 BY STRATEGY (Indian Traders):")
    for strategy, data in stats['strategy_breakdown'].items():
        win_rate = data['wins'] / data['trades'] * 100 if data['trades'] > 0 else 0
        sym = "🟢" if data['pnl'] > 0 else "🔴"
        print(f"   {sym} {strategy}")
        print(f"      Trades: {data['trades']} | Win Rate: {win_rate:.0f}% | P&L: ₹{data['pnl']:,.2f}")
    
    # Projections
    trading_days = len(set(t['entry_time'].date() for t in orchestrator.trade_history))
    if trading_days > 0:
        monthly = (stats['total_pnl'] / trading_days) * 22
        annual = monthly * 12
        monthly_pct = monthly / 500000 * 100
        
        print(f"\n📅 PROJECTIONS:")
        print(f"   Trading Days: {trading_days}")
        print(f"   Monthly: ₹{monthly:,.2f} ({monthly_pct:.1f}%)")
        print(f"   Annual: ₹{annual:,.2f} ({annual/500000*100:.1f}%)")
    
    # Sample conversation
    print("\n" + "=" * 70)
    print("   📜 SAMPLE FULL CONVERSATION")
    print("=" * 70)
    
    trade_convs = [c for c in orchestrator.conversations if c.consensus_reached]
    if trade_convs:
        print(trade_convs[0].get_transcript())
    
    print("\n" + "=" * 70)
    print("   ✅ BACKTEST COMPLETE")
    print("=" * 70)
    
    return orchestrator


if __name__ == "__main__":
    run_backtest()
