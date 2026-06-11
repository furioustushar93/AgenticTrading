"""
CONVERSATIONAL MULTI-AGENT TRADING SYSTEM - RUNNER
==================================================

Runs the multi-agent system where agents communicate and debate.
"""

import sys
from datetime import datetime, date, time
from typing import Dict

sys.path.append('/Users/tusharaggarwal/Documents/AgenticTrading')

from agents.conversational_agents import (
    ConversationalOrchestrator, MarketSnapshot
)


def calculate_indicators(df):
    """Calculate all required technical indicators"""
    import pandas as pd
    
    df['ema_5'] = df['close'].ewm(span=5, adjust=False).mean()
    df['ema_9'] = df['close'].ewm(span=9, adjust=False).mean()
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
    
    # ATR
    high_low = df['high'] - df['low']
    high_close = abs(df['high'] - df['close'].shift(1))
    low_close = abs(df['low'] - df['close'].shift(1))
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr'] = tr.ewm(span=14, adjust=False).mean()
    
    # VWAP
    df['date'] = df.index.date if hasattr(df.index, 'date') else df['datetime'].dt.date
    df['vwap'] = df.groupby('date').apply(
        lambda x: (x['close'] * x['volume']).cumsum() / x['volume'].cumsum()
    ).reset_index(level=0, drop=True)
    
    # Volume ratio
    df['vol_sma'] = df['volume'].rolling(20).mean()
    df['volume_ratio'] = df['volume'] / df['vol_sma'].replace(0, 1)
    
    # Previous day
    daily_hlc = df.groupby('date').agg({'high': 'max', 'low': 'min', 'close': 'last'})
    df['prev_day_high'] = df['date'].map(daily_hlc['high'].shift(1))
    df['prev_day_low'] = df['date'].map(daily_hlc['low'].shift(1))
    
    return df


def fetch_real_data():
    """Fetch real NIFTY 5-minute data"""
    print("\n📊 Fetching Real NIFTY Data...")
    
    try:
        from tvDatafeed import TvDatafeed, Interval
        
        tv = TvDatafeed()
        df = tv.get_hist(
            symbol="NIFTY",
            exchange="NSE",
            interval=Interval.in_5_minute,
            n_bars=2000  # Fewer bars for faster demo
        )
        
        if df is None or df.empty:
            raise ValueError("No data")
            
        df = df.reset_index()
        df.columns = ['datetime', 'symbol', 'open', 'high', 'low', 'close', 'volume']
        df = df[['datetime', 'open', 'high', 'low', 'close', 'volume']]
        df = calculate_indicators(df)
        
        print(f"  ✓ {len(df)} candles fetched")
        print(f"  ✓ {df['datetime'].min()} to {df['datetime'].max()}")
        
        return df
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return None


def run_backtest():
    """Run backtest with conversational agents"""
    
    print("=" * 70)
    print("   CONVERSATIONAL MULTI-AGENT TRADING SYSTEM")
    print("   Agents Talking, Debating, and Making Decisions Together")
    print("=" * 70)
    
    df = fetch_real_data()
    if df is None:
        return
    
    # Initialize with verbose=False for cleaner output during backtest
    # Set verbose=True to see all agent conversations
    orchestrator = ConversationalOrchestrator(capital=500000, verbose=False)
    
    print("\n🤖 Agents in the Room:")
    for agent in orchestrator.agents:
        print(f"   • {agent.name}")
        print(f"     Personality: {agent.personality}")
    
    print("\n" + "=" * 70)
    print("   RUNNING BACKTEST (Agents are discussing each candle...)")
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
            print(f"\n{'='*60}")
            print(f"🔔 TRADE #{trade_count} @ {decision.timestamp}")
            print(f"{'='*60}")
            
            # Show abbreviated conversation
            conv = decision.conversation
            print(f"\n📍 NIFTY: {conv.market_data.close:.2f}")
            print(f"\n💬 AGENT DISCUSSION:")
            print("-" * 40)
            
            for msg in conv.messages[:6]:  # Show first 6 messages
                opinion_emoji = {
                    "STRONGLY_BULLISH": "🟢🟢",
                    "BULLISH": "🟢",
                    "NEUTRAL": "⚪",
                    "BEARISH": "🔴",
                    "STRONGLY_BEARISH": "🔴🔴",
                    "UNCERTAIN": "❓"
                }.get(msg.opinion.value, "")
                
                print(f"\n[{msg.agent_name}] {opinion_emoji} ({msg.confidence:.0%})")
                # Truncate long messages
                short_msg = msg.message[:150] + "..." if len(msg.message) > 150 else msg.message
                print(f'  "{short_msg}"')
                if msg.trade_recommendation:
                    print(f"  → {msg.trade_recommendation}")
            
            print(f"\n{'='*40}")
            print(f"📊 CONSENSUS DECISION:")
            print(f"   Action: {decision.action}")
            print(f"   Entry: {decision.entry_price:.2f}")
            print(f"   Stop Loss: {decision.stop_loss:.2f}")
            print(f"   Target: {decision.target:.2f}")
            print(f"   Lots: {decision.lots}")
            print(f"   Consensus: {decision.consensus_score:.0%}")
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
    
    # Show sample conversation in full
    if orchestrator.conversations:
        print("\n" + "=" * 70)
        print("   📜 SAMPLE FULL CONVERSATION")
        print("=" * 70)
        
        # Find a conversation that led to a trade
        trade_convs = [c for c in orchestrator.conversations if c.consensus_reached]
        if trade_convs:
            print(trade_convs[0].get_transcript())
    
    print("\n" + "=" * 70)
    print("   ✅ BACKTEST COMPLETE")
    print("=" * 70)
    
    return orchestrator


if __name__ == "__main__":
    run_backtest()
