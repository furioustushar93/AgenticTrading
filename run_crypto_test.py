"""
CRYPTO BACKTEST - BTC & ETH
===========================

Test the Indian trader strategies on cryptocurrency markets (BTC, ETH).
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
    
    df['date'] = df['datetime'].dt.date
    df['vwap'] = df.groupby('date').apply(
        lambda x: (x['close'] * x['volume']).cumsum() / x['volume'].cumsum()
    ).reset_index(level=0, drop=True)
    
    df['vol_sma'] = df['volume'].rolling(20).mean()
    df['volume_ratio'] = df['volume'] / df['vol_sma'].replace(0, 1)
    
    return df


def fetch_crypto_data(symbol: str, exchange: str = "BINANCE", timeframe: str = "15min"):
    """Fetch crypto data from TradingView"""
    print(f"\n📊 Fetching {symbol} Data from {exchange} ({timeframe} timeframe)...")
    
    try:
        from tvDatafeed import TvDatafeed, Interval
        
        tv = TvDatafeed()
        
        # Select interval based on timeframe
        if timeframe == "15min":
            interval = Interval.in_15_minute
        elif timeframe == "30min":
            interval = Interval.in_30_minute
        else:
            interval = Interval.in_15_minute
        
        df = tv.get_hist(
            symbol=symbol,
            exchange=exchange,
            interval=interval,
            n_bars=5000
        )
        
        if df is None or df.empty:
            raise ValueError(f"No data for {symbol}")
            
        df = df.reset_index()
        df.columns = ['datetime', 'symbol', 'open', 'high', 'low', 'close', 'volume']
        df = df[['datetime', 'open', 'high', 'low', 'close', 'volume']]
        df = calculate_indicators(df)
        
        start_date = df['datetime'].min()
        end_date = df['datetime'].max()
        days = (end_date - start_date).days
        
        print(f"  ✓ {len(df)} candles fetched")
        print(f"  ✓ Period: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
        print(f"  ✓ Duration: ~{days} days")
        print(f"  ✓ Price range: ${df['close'].min():,.2f} - ${df['close'].max():,.2f}")
        
        return df
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return None


def run_crypto_backtest(symbol: str, exchange: str, capital: float, contract_size: float, timeframe: str = "15min"):
    """Run backtest for a specific crypto"""
    
    df = fetch_crypto_data(symbol, exchange, timeframe)
    if df is None:
        return None
    
    # Custom orchestrator for crypto (24/7 trading)
    orchestrator = IndianTraderOrchestrator(capital=capital, verbose=False)
    
    # Override trading hours for crypto (24/7)
    # We'll process all candles
    
    trade_count = 0
    
    for idx, row in df.iterrows():
        # Skip if time is outside reasonable hours for demo (to reduce noise)
        hour = row['datetime'].hour
        
        data = MarketSnapshot(
            timestamp=row['datetime'],
            open=row['open'],
            high=row['high'],
            low=row['low'],
            close=row['close'],
            volume=int(row['volume']) if row['volume'] > 0 else 1,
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
        )
        
        decision = orchestrator.process_candle(data)
        
        if decision and decision.action in ["BUY_CE", "BUY_PE"]:
            trade_count += 1
            if trade_count <= 5:  # Show first 5 trades
                print(f"\n  Trade #{trade_count}: {decision.action} @ ${decision.entry_price:,.2f}")
                print(f"    Strategy: {decision.strategy_used}")
                print(f"    SL: ${decision.stop_loss:,.2f} | Target: ${decision.target:,.2f}")
    
    return orchestrator


def main():
    print("=" * 70)
    print("   CRYPTO BACKTEST - BTC & ETH")
    print("   Testing Indian Trader Strategies on Crypto Markets")
    print("=" * 70)
    
    results = {}
    
    capital = 100000  # ₹1 Lakh = ~$1,200 USD equivalent, but using for point calculation
    
    # ===== BITCOIN 15-MIN =====
    print("\n" + "=" * 70)
    print("   BITCOIN (BTC/USDT) - 15 MIN TIMEFRAME")
    print("=" * 70)
    
    btc_15_orchestrator = run_crypto_backtest(
        symbol="BTCUSDT",
        exchange="BINANCE",
        capital=capital,
        contract_size=0.01,
        timeframe="15min"
    )
    
    if btc_15_orchestrator:
        stats = btc_15_orchestrator.get_statistics()
        if not stats.get('error'):
            results['BTC_15min'] = stats
            print(f"\n📊 BTC (15-min) Results:")
            print(f"   Capital: ₹{capital:,}")
            print(f"   Trades: {stats['total_trades']}")
            print(f"   Win Rate: {stats['win_rate']:.1f}%")
            print(f"   Profit Factor: {stats['profit_factor']:.2f}")
            print(f"   Total P&L: ₹{stats['total_pnl']:,.2f}")
            
            if stats.get('strategy_breakdown'):
                print(f"\n   By Strategy:")
                for strat, data in stats['strategy_breakdown'].items():
                    sym = "🟢" if data['pnl'] > 0 else "🔴"
                    print(f"   {sym} {strat}: {data['trades']} trades, ₹{data['pnl']:,.2f}")
    
    # ===== BITCOIN 30-MIN =====
    print("\n" + "=" * 70)
    print("   BITCOIN (BTC/USDT) - 30 MIN TIMEFRAME")
    print("=" * 70)
    
    btc_30_orchestrator = run_crypto_backtest(
        symbol="BTCUSDT",
        exchange="BINANCE",
        capital=capital,
        contract_size=0.01,
        timeframe="30min"
    )
    
    if btc_30_orchestrator:
        stats = btc_30_orchestrator.get_statistics()
        if not stats.get('error'):
            results['BTC_30min'] = stats
            print(f"\n📊 BTC (30-min) Results:")
            print(f"   Capital: ₹{capital:,}")
            print(f"   Trades: {stats['total_trades']}")
            print(f"   Win Rate: {stats['win_rate']:.1f}%")
            print(f"   Profit Factor: {stats['profit_factor']:.2f}")
            print(f"   Total P&L: ₹{stats['total_pnl']:,.2f}")
            
            if stats.get('strategy_breakdown'):
                print(f"\n   By Strategy:")
                for strat, data in stats['strategy_breakdown'].items():
                    sym = "🟢" if data['pnl'] > 0 else "🔴"
                    print(f"   {sym} {strat}: {data['trades']} trades, ₹{data['pnl']:,.2f}")
    
    # ===== ETHEREUM 15-MIN =====
    print("\n" + "=" * 70)
    print("   ETHEREUM (ETH/USDT) - 15 MIN TIMEFRAME")
    print("=" * 70)
    
    eth_15_orchestrator = run_crypto_backtest(
        symbol="ETHUSDT",
        exchange="BINANCE",
        capital=capital,
        contract_size=0.1,
        timeframe="15min"
    )
    
    if eth_15_orchestrator:
        stats = eth_15_orchestrator.get_statistics()
        if not stats.get('error'):
            results['ETH_15min'] = stats
            print(f"\n📊 ETH (15-min) Results:")
            print(f"   Capital: ₹{capital:,}")
            print(f"   Trades: {stats['total_trades']}")
            print(f"   Win Rate: {stats['win_rate']:.1f}%")
            print(f"   Profit Factor: {stats['profit_factor']:.2f}")
            print(f"   Total P&L: ₹{stats['total_pnl']:,.2f}")
            
            if stats.get('strategy_breakdown'):
                print(f"\n   By Strategy:")
                for strat, data in stats['strategy_breakdown'].items():
                    sym = "🟢" if data['pnl'] > 0 else "🔴"
                    print(f"   {sym} {strat}: {data['trades']} trades, ₹{data['pnl']:,.2f}")
    
    # ===== ETHEREUM 30-MIN =====
    print("\n" + "=" * 70)
    print("   ETHEREUM (ETH/USDT) - 30 MIN TIMEFRAME")
    print("=" * 70)
    
    eth_30_orchestrator = run_crypto_backtest(
        symbol="ETHUSDT",
        exchange="BINANCE",
        capital=capital,
        contract_size=0.1,
        timeframe="30min"
    )
    
    if eth_30_orchestrator:
        stats = eth_30_orchestrator.get_statistics()
        if not stats.get('error'):
            results['ETH_30min'] = stats
            print(f"\n📊 ETH (30-min) Results:")
            print(f"   Capital: ₹{capital:,}")
            print(f"   Trades: {stats['total_trades']}")
            print(f"   Win Rate: {stats['win_rate']:.1f}%")
            print(f"   Profit Factor: {stats['profit_factor']:.2f}")
            print(f"   Total P&L: ₹{stats['total_pnl']:,.2f}")
            
            if stats.get('strategy_breakdown'):
                print(f"\n   By Strategy:")
                for strat, data in stats['strategy_breakdown'].items():
                    sym = "🟢" if data['pnl'] > 0 else "🔴"
                    print(f"   {sym} {strat}: {data['trades']} trades, ₹{data['pnl']:,.2f}")
    
    # ===== SUMMARY =====
    print("\n" + "=" * 70)
    print("   📊 COMBINED SUMMARY")
    print("=" * 70)
    
    print(f"\n   Capital Used: ₹{capital:,}")
    
    if results:
        total_pnl = sum(r['total_pnl'] for r in results.values())
        total_trades = sum(r['total_trades'] for r in results.values())
        total_wins = sum(r['winners'] for r in results.values())
        
        print(f"\n   Total P&L (All): ₹{total_pnl:,.2f}")
        print(f"   Total Trades: {total_trades}")
        print(f"   Overall Win Rate: {total_wins/total_trades*100:.1f}%" if total_trades > 0 else "")
        
        print(f"\n   Individual Performance:")
        for crypto, stats in results.items():
            sym = "🟢" if stats['total_pnl'] > 0 else "🔴"
            pct_return = stats['total_pnl'] / capital * 100
            print(f"   {sym} {crypto}: ₹{stats['total_pnl']:,.2f} ({pct_return:.1f}% return, {stats['win_rate']:.1f}% win rate)")
    
    print("\n" + "=" * 70)
    print("   ✅ CRYPTO BACKTEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
