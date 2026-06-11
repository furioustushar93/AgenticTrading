#!/usr/bin/env python3
"""
FnO Multi-Agent Trading System - Backtest Runner

Run backtests on historical data with various configurations.

Usage:
    python -m backtest.run_backtest --start 2025-01-01 --end 2025-06-30
    python -m backtest.run_backtest --months 6 --capital 500000
"""
import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backtest.data_generator import HistoricalDataGenerator
from backtest.backtest_engine import BacktestEngine, BacktestConfig
from backtest.report_generator import ReportGenerator, ReportConfig


def parse_date(date_str: str) -> date:
    """Parse date string in YYYY-MM-DD format"""
    from datetime import datetime
    return datetime.strptime(date_str, "%Y-%m-%d").date()


def main():
    parser = argparse.ArgumentParser(
        description="FnO Multi-Agent Trading System Backtest",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m backtest.run_backtest --start 2025-01-01 --end 2025-06-30
  python -m backtest.run_backtest --months 3 --capital 1000000
  python -m backtest.run_backtest --instrument BANKNIFTY --risk 0.015
        """
    )
    
    # Date range options
    parser.add_argument(
        "--start",
        type=str,
        help="Start date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end",
        type=str,
        help="End date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--months",
        type=int,
        default=6,
        help="Number of months to backtest (default: 6)",
    )
    
    # Instrument
    parser.add_argument(
        "--instrument",
        type=str,
        default="NIFTY",
        choices=["NIFTY", "BANKNIFTY", "FINNIFTY"],
        help="Instrument to backtest (default: NIFTY)",
    )
    
    # Capital and risk
    parser.add_argument(
        "--capital",
        type=float,
        default=500000,
        help="Initial capital in INR (default: 500000)",
    )
    parser.add_argument(
        "--risk",
        type=float,
        default=0.02,
        help="Risk per trade as decimal (default: 0.02 = 2%%)",
    )
    parser.add_argument(
        "--daily-cap",
        type=float,
        default=0.03,
        help="Daily loss cap as decimal (default: 0.03 = 3%%)",
    )
    
    # Output options
    parser.add_argument(
        "--output",
        type=str,
        help="Output file for report (default: stdout)",
    )
    parser.add_argument(
        "--no-details",
        action="store_true",
        help="Hide trade details in report",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    
    args = parser.parse_args()
    
    # Determine date range
    if args.start and args.end:
        start_date = parse_date(args.start)
        end_date = parse_date(args.end)
    else:
        end_date = date.today()
        start_date = end_date - timedelta(days=args.months * 30)
        
    print(f"\n{'='*60}")
    print("FnO MULTI-AGENT TRADING SYSTEM - BACKTEST")
    print(f"{'='*60}")
    print(f"Instrument:    {args.instrument}")
    print(f"Date Range:    {start_date} to {end_date}")
    print(f"Capital:       ₹{args.capital:,.0f}")
    print(f"Risk/Trade:    {args.risk*100:.1f}%")
    print(f"Daily Cap:     {args.daily_cap*100:.1f}%")
    print(f"{'='*60}\n")
    
    # Generate historical data
    print("Generating historical market data...")
    generator = HistoricalDataGenerator(
        instrument=args.instrument,
        seed=args.seed,
    )
    trading_days = generator.generate_trading_days(start_date, end_date)
    print(f"Generated {len(trading_days)} trading days\n")
    
    # Configure backtest
    config = BacktestConfig(
        initial_capital=args.capital,
        risk_per_trade_pct=args.risk,
        daily_loss_cap_pct=args.daily_cap,
    )
    
    # Run backtest
    engine = BacktestEngine(config)
    results = engine.run(trading_days)
    
    # Generate report
    report_config = ReportConfig(
        show_trade_details=not args.no_details,
    )
    report_generator = ReportGenerator(report_config)
    report = report_generator.generate_report(results)
    
    # Output report
    if args.output:
        with open(args.output, "w") as f:
            f.write(report)
        print(f"\nReport saved to: {args.output}")
    else:
        print("\n" + report)
        
    # Return summary for programmatic use
    return results


if __name__ == "__main__":
    main()
