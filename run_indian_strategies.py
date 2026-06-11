"""
INDIAN TRADER STRATEGIES - BACKTEST RUNNER
==========================================

Tests strategies from:
- Subhashish Pani (5 EMA Reversal)
- Stock Burner (Big Bar + 9/20 EMA)
- Anish Singh Thakur (ORB + Bull/Bear Trap)
"""

import sys
from datetime import datetime, date, time
from typing import Dict

sys.path.append('/Users/tusharaggarwal/Documents/AgenticTrading')

from agents.indian_trader_strategies import (
    IndianTraderOrchestrator, IndianTraderConfig, MarketData, OptionType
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
    
    # ADX (simplified)
    df['adx'] = 25  # Placeholder, would need proper calculation
    
    # Volume ratio
    df['vol_sma'] = df['volume'].rolling(20).mean()
    df['volume_ratio'] = df['volume'] / df['vol_sma'].replace(0, 1)
    
    # Previous day
    daily_hlc = df.groupby('date').agg({'high': 'max', 'low': 'min', 'close': 'last'})
    df['prev_day_high'] = df['date'].map(daily_hlc['high'].shift(1))
    df['prev_day_low'] = df['date'].map(daily_hlc['low'].shift(1))
    df['prev_day_close'] = df['date'].map(daily_hlc['close'].shift(1))
    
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
            n_bars=5000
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
    """Run backtest with Indian trader strategies"""
    
    print("=" * 70)
    print("   INDIAN TRADER STRATEGIES - BACKTEST")
    print("   Subhashish Pani | Stock Burner | Anish Singh Thakur")
    print("=" * 70)
    
    df = fetch_real_data()
    if df is None:
        return
    
    config = IndianTraderConfig(
        initial_capital=500000,
        lot_size=50,
        max_lots=3,
        min_lots=1,
        max_risk_per_trade_pct=0.025,
        max_daily_loss_pct=0.04,
        max_daily_profit_pct=0.08,
        max_trades_per_day=5,
        
        # Enable all strategies
        enable_5ema_reversal=True,
        enable_big_bar=True,
        enable_ema_crossover=True,
        enable_orb=True,
        enable_bull_bear_trap=True,
    )
    
    orchestrator = IndianTraderOrchestrator(config)
    
    print("\n⚙️  Configuration:")
    print(f"   Capital: ₹{config.initial_capital:,.0f}")
    print(f"   Max Risk/Trade: {config.max_risk_per_trade_pct*100:.1f}%")
    print(f"   Max Trades/Day: {config.max_trades_per_day}")
    print(f"   Trading: {config.trading_start} - {config.trading_end}")
    
    print(f"\n🎯 Active Strategies:")
    for s in orchestrator.strategies:
        print(f"   • {s.name}")
    
    print("\n" + "=" * 70)
    print("   RUNNING BACKTEST...")
    print("=" * 70)
    
    daily_results: Dict[date, Dict] = {}
    current_date = None
    
    for _, row in df.iterrows():
        data = MarketData(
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
            adx=row.get('adx'),
            volume_ratio=row.get('volume_ratio'),
            prev_day_high=row.get('prev_day_high'),
            prev_day_low=row.get('prev_day_low'),
            prev_day_close=row.get('prev_day_close'),
        )
        
        trade_date = data.timestamp.date()
        if current_date != trade_date:
            if current_date and current_date in daily_results:
                daily_results[current_date]['pnl'] = orchestrator.daily_pnl
                daily_results[current_date]['trades'] = orchestrator.daily_trades
                
            current_date = trade_date
            daily_results[trade_date] = {'date': trade_date, 'trades': 0, 'pnl': 0}
        
        signal = orchestrator.process_candle(data)
        
        if signal:
            if signal.metadata.get('exit'):
                pnl = signal.metadata['pnl']
                sym = "🟢" if pnl > 0 else "🔴"
                print(f"   {sym} EXIT ({signal.metadata['reason']}): ₹{pnl:,.2f} [{signal.strategy_name}]")
            else:
                print(f"\n🔔 {signal.timestamp}")
                print(f"   {signal.option_type.value} | Entry: {signal.entry_price:.2f} | SL: {signal.stop_loss:.2f} | Target: {signal.target:.2f}")
                print(f"   Strategy: {signal.strategy_name}")
                print(f"   Reason: {signal.reasoning}")
    
    if current_date:
        daily_results[current_date]['pnl'] = orchestrator.daily_pnl
        daily_results[current_date]['trades'] = orchestrator.daily_trades
    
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
    print(f"   Max Win: ₹{stats['max_win']:,.2f}")
    print(f"   Max Loss: ₹{stats['max_loss']:,.2f}")
    
    print(f"\n📊 BY TYPE:")
    print(f"   CALL: {stats['call_trades']} trades | P&L: ₹{stats['call_pnl']:,.2f}")
    print(f"   PUT:  {stats['put_trades']} trades | P&L: ₹{stats['put_pnl']:,.2f}")
    
    print(f"\n🎯 BY STRATEGY:")
    for strategy, data in stats['strategy_breakdown'].items():
        win_rate = data['wins'] / data['trades'] * 100 if data['trades'] > 0 else 0
        pnl_per_trade = data['pnl'] / data['trades'] if data['trades'] > 0 else 0
        sym = "🟢" if data['pnl'] > 0 else "🔴"
        print(f"   {sym} {strategy}")
        print(f"      Trades: {data['trades']} | Win Rate: {win_rate:.0f}% | P&L: ₹{data['pnl']:,.2f}")
    
    trading_days = len([d for d in daily_results.values() if d['trades'] > 0])
    
    if trading_days > 0:
        monthly = (stats['total_pnl'] / trading_days) * 22
        annual = monthly * 12
        monthly_pct = monthly / config.initial_capital * 100
        annual_pct = annual / config.initial_capital * 100
        
        print(f"\n📅 PROJECTIONS:")
        print(f"   Trading Days: {trading_days}")
        print(f"   Monthly: ₹{monthly:,.2f} ({monthly_pct:.1f}%)")
        print(f"   Annual: ₹{annual:,.2f} ({annual_pct:.1f}%)")
    
    print(f"\n📆 RECENT DAILY RESULTS:")
    print("   " + "-" * 50)
    profitable = 0
    loss = 0
    for d, info in sorted(daily_results.items())[-15:]:
        if info['trades'] > 0:
            sym = "🟢" if info['pnl'] > 0 else "🔴"
            print(f"   {d} | Trades: {info['trades']} | {sym} ₹{info['pnl']:,.2f}")
            if info['pnl'] > 0:
                profitable += 1
            else:
                loss += 1
    print("   " + "-" * 50)
    print(f"   Profitable: {profitable} | Loss: {loss}")
    
    print(f"\n📋 LAST 10 TRADES:")
    print("   " + "-" * 90)
    for t in orchestrator.trade_history[-10:]:
        sym = "🟢" if t.pnl_rupees > 0 else "🔴"
        print(f"   {t.entry_time.strftime('%m-%d %H:%M')} | {t.option_type.value} | "
              f"E:{t.entry_price:.0f} → X:{t.exit_price:.0f} | {sym} ₹{t.pnl_rupees:,.0f} | {t.strategy}")
    
    print("\n" + "=" * 70)
    print("   ✅ BACKTEST COMPLETE")
    print("=" * 70)
    
    return orchestrator


if __name__ == "__main__":
    run_backtest()
