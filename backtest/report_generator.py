"""
Backtest Report Generator

Generates comprehensive reports including:
- Summary statistics
- Setup performance breakdown
- Daily P&L analysis
- Risk metrics
- Visualizations (text-based for terminal)
"""
from dataclasses import dataclass
from datetime import date
from typing import Dict, List
import math


@dataclass
class ReportConfig:
    """Report configuration"""
    show_trade_details: bool = True
    max_trades_to_show: int = 20
    show_daily_breakdown: bool = True


class ReportGenerator:
    """Generates backtest reports"""
    
    def __init__(self, config: ReportConfig = None):
        self.config = config or ReportConfig()
        
    def generate_report(self, results: Dict) -> str:
        """Generate complete text report"""
        if "error" in results:
            return f"Error: {results['error']}"
            
        report_lines = []
        
        # Header
        report_lines.append("=" * 70)
        report_lines.append("FnO MULTI-AGENT TRADING SYSTEM - BACKTEST REPORT")
        report_lines.append("=" * 70)
        report_lines.append("")
        
        # Configuration
        report_lines.append("CONFIGURATION")
        report_lines.append("-" * 40)
        config = results.get("config", {})
        summary = results.get("summary", {})
        report_lines.append(f"Initial Capital:     ₹{config.get('initial_capital', 0):,.0f}")
        report_lines.append(f"Active Capital:      ₹{config.get('initial_capital', 0) * config.get('active_capital_pct', 0.4):,.0f}")
        report_lines.append(f"Risk per Trade:      {config.get('risk_per_trade', 0)*100:.1f}%")
        report_lines.append(f"Daily Loss Cap:      {config.get('daily_loss_cap', 0)*100:.1f}%")
        report_lines.append("")
        
        # Trading Period Stats
        report_lines.append("TRADING PERIOD")
        report_lines.append("-" * 40)
        trading_days = summary.get('trading_days', 0)
        total_trades = summary.get('total_trades', 0)
        trades_per_day = total_trades / trading_days if trading_days > 0 else 0
        target_hit_days = summary.get('target_hit_days', 0)
        profitable_days = summary.get('profitable_days', 0)
        losing_days = summary.get('losing_days', 0)
        
        report_lines.append(f"Trading Days:        {trading_days}")
        report_lines.append(f"Total Trades:        {total_trades}")
        report_lines.append(f"Trades/Day:          {trades_per_day:.1f}")
        report_lines.append(f"Winning Trades:      {summary.get('winning_trades', 0)}")
        report_lines.append(f"Losing Trades:       {summary.get('losing_trades', 0)}")
        report_lines.append(f"Win Rate:            {summary.get('win_rate', 0):.1f}%")
        report_lines.append("")
        
        # Daily Target Stats
        report_lines.append("DAILY TARGET PERFORMANCE")
        report_lines.append("-" * 40)
        report_lines.append(f"Target Hit Days:     {target_hit_days} ({target_hit_days/trading_days*100:.1f}%)" if trading_days else "Target Hit Days: 0")
        report_lines.append(f"Profitable Days:     {profitable_days} ({profitable_days/trading_days*100:.1f}%)" if trading_days else "Profitable Days: 0")
        report_lines.append(f"Losing Days:         {losing_days} ({losing_days/trading_days*100:.1f}%)" if trading_days else "Losing Days: 0")
        report_lines.append("")
        
        report_lines.append("PROFIT & LOSS")
        report_lines.append("-" * 40)
        net_pnl = summary.get('net_pnl', 0)
        initial_capital = config.get('initial_capital', 500000)
        pnl_color = "+" if net_pnl >= 0 else ""
        report_lines.append(f"Gross P&L:           ₹{summary.get('gross_pnl', 0):,.2f}")
        report_lines.append(f"Total Brokerage:     ₹{summary.get('total_brokerage', 0):,.2f}")
        report_lines.append(f"Net P&L:             ₹{pnl_color}{net_pnl:,.2f}")
        report_lines.append(f"Return on Capital:   {pnl_color}{summary.get('return_pct', 0):.2f}%")
        
        # Capital metrics
        final_capital = initial_capital + net_pnl
        report_lines.append(f"Final Capital:       ₹{final_capital:,.2f}")
        if trading_days > 0:
            daily_return = (net_pnl / trading_days)
            annualized_return = (daily_return * 252) / initial_capital * 100
            report_lines.append(f"Avg Daily P&L:       ₹{daily_return:,.2f}")
            report_lines.append(f"Annualized Return:   {annualized_return:+.1f}% (est.)")
        report_lines.append("")
        
        report_lines.append("RISK METRICS")
        report_lines.append("-" * 40)
        report_lines.append(f"Average Win:         ₹{summary.get('avg_win', 0):,.2f}")
        report_lines.append(f"Average Loss:        ₹{summary.get('avg_loss', 0):,.2f}")
        report_lines.append(f"Profit Factor:       {summary.get('profit_factor', 0):.2f}")
        report_lines.append(f"Max Drawdown:        ₹{summary.get('max_drawdown', 0):,.2f}")
        report_lines.append(f"Sharpe Ratio:        {summary.get('sharpe_ratio', 0):.2f}")
        report_lines.append("")
        
        # Expectancy calculation
        win_rate = summary.get('win_rate', 0) / 100
        avg_win = summary.get('avg_win', 0)
        avg_loss = abs(summary.get('avg_loss', 0))
        if avg_loss > 0:
            expectancy = (win_rate * avg_win) - ((1 - win_rate) * avg_loss)
            report_lines.append(f"Expectancy/Trade:    ₹{expectancy:,.2f}")
        report_lines.append("")
        
        # Orchestrator Stats
        orchestrator_stats = summary.get('orchestrator_stats', {})
        if orchestrator_stats:
            report_lines.append("AGENT ORCHESTRATION")
            report_lines.append("-" * 40)
            report_lines.append(f"Total Analysis:      {orchestrator_stats.get('total_analysis', 0)}")
            report_lines.append(f"Trade Signals:       {orchestrator_stats.get('trade_signals', 0)}")
            report_lines.append(f"No-Trade Signals:    {orchestrator_stats.get('no_trade_signals', 0)}")
            report_lines.append(f"Bullish Signals:     {orchestrator_stats.get('bullish_signals', 0)}")
            report_lines.append(f"Bearish Signals:     {orchestrator_stats.get('bearish_signals', 0)}")
            report_lines.append(f"Strong Signals:      {orchestrator_stats.get('strong_signals', 0)}")
            report_lines.append(f"Moderate Signals:    {orchestrator_stats.get('moderate_signals', 0)}")
            report_lines.append(f"Conflicting:         {orchestrator_stats.get('conflicting_signals', 0)}")
            report_lines.append(f"Avg Confidence:      {orchestrator_stats.get('avg_confidence', 0):.1%}")
            # Confluence stats
            report_lines.append(f"Pattern Confluence:  {orchestrator_stats.get('pattern_confluence_trades', 0)}")
            report_lines.append(f"Structure Confluence:{orchestrator_stats.get('structure_confluence_trades', 0)}")
            # Hybrid mode stats
            avg_hybrid = orchestrator_stats.get('avg_hybrid_score', 0)
            if avg_hybrid > 0:
                report_lines.append(f"Avg Hybrid Score:    {avg_hybrid:.1f}/100")
                report_lines.append(f"Multi-Strategy Trades:{orchestrator_stats.get('multi_strategy_trades', 0)}")
            report_lines.append("")
            
        # Smart Exit Stats
        exit_stats = summary.get('trailing_stop_stats', {})
        if exit_stats:
            report_lines.append("SMART EXIT PERFORMANCE")
            report_lines.append("-" * 40)
            report_lines.append(f"Smart Exits:         {exit_stats.get('smart_exits', 0)}")
            report_lines.append(f"Fixed SL Exits:      {exit_stats.get('fixed_sl_exits', 0)}")
            report_lines.append(f"Target Exits:        {exit_stats.get('target_exits', 0)}")
            report_lines.append(f"Time Exits:          {exit_stats.get('time_exits', 0)}")
            avg_profit = exit_stats.get('avg_smart_profit', 0)
            if avg_profit > 0:
                report_lines.append(f"Avg Smart Profit:    ₹{avg_profit:,.2f}")
            report_lines.append("")
        
        # Setup Breakdown
        report_lines.append("SETUP PERFORMANCE BREAKDOWN")
        report_lines.append("-" * 70)
        report_lines.append(f"{'Setup':<25} {'Trades':>8} {'Winners':>8} {'Win Rate':>10} {'P&L':>15}")
        report_lines.append("-" * 70)
        
        setup_stats = results.get("setup_breakdown", {})
        for setup, stats in sorted(setup_stats.items(), key=lambda x: x[1]['pnl'], reverse=True):
            pnl_str = f"₹{stats['pnl']:,.2f}"
            report_lines.append(
                f"{setup:<25} {stats['trades']:>8} {stats['winners']:>8} "
                f"{stats['win_rate']:>9.1f}% {pnl_str:>15}"
            )
        report_lines.append("-" * 70)
        report_lines.append("")
        
        # Monthly/Weekly Breakdown
        if self.config.show_daily_breakdown:
            report_lines.extend(self._generate_period_breakdown(results))
            
        # Trade Details
        if self.config.show_trade_details:
            report_lines.extend(self._generate_trade_details(results))
            
        # Equity Curve (ASCII)
        report_lines.extend(self._generate_equity_curve(results))
        
        # Recommendations
        report_lines.extend(self._generate_recommendations(results))
        
        return "\n".join(report_lines)
        
    def _generate_period_breakdown(self, results: Dict) -> List[str]:
        """Generate monthly/weekly breakdown"""
        lines = []
        lines.append("MONTHLY BREAKDOWN")
        lines.append("-" * 70)
        
        daily_results = results.get("daily_results", {})
        
        # Group by month
        monthly = {}
        for d, data in daily_results.items():
            if isinstance(d, date):
                month_key = d.strftime("%Y-%m")
            else:
                month_key = str(d)[:7]
                
            if month_key not in monthly:
                monthly[month_key] = {"trades": 0, "pnl": 0, "winners": 0, "days": 0}
                
            monthly[month_key]["trades"] += data.get("trades", 0)
            monthly[month_key]["pnl"] += data.get("pnl", 0)
            monthly[month_key]["winners"] += data.get("winners", 0)
            monthly[month_key]["days"] += 1
            
        lines.append(f"{'Month':<12} {'Trading Days':>12} {'Trades':>8} {'P&L':>15} {'Avg/Day':>12}")
        lines.append("-" * 70)
        
        for month, stats in sorted(monthly.items()):
            avg_pnl = stats["pnl"] / stats["days"] if stats["days"] > 0 else 0
            lines.append(
                f"{month:<12} {stats['days']:>12} {stats['trades']:>8} "
                f"₹{stats['pnl']:>14,.2f} ₹{avg_pnl:>11,.2f}"
            )
            
        lines.append("")
        return lines
        
    def _generate_trade_details(self, results: Dict) -> List[str]:
        """Generate trade details section"""
        lines = []
        lines.append("RECENT TRADES")
        lines.append("-" * 90)
        lines.append(
            f"{'Date':<12} {'Setup':<20} {'Entry':>8} {'Exit':>8} {'P&L':>12} {'Exit Reason':<20}"
        )
        lines.append("-" * 90)
        
        trades = results.get("trades", [])
        
        # Show last N trades
        for trade in trades[-self.config.max_trades_to_show:]:
            entry_date = trade.entry_time.strftime("%Y-%m-%d") if trade.entry_time else "N/A"
            entry_time = trade.entry_time.strftime("%H:%M") if trade.entry_time else ""
            exit_time = trade.exit_time.strftime("%H:%M") if trade.exit_time else ""
            
            pnl_str = f"₹{trade.net_pnl:,.2f}"
            if trade.net_pnl >= 0:
                pnl_str = f"+{pnl_str}"
                
            lines.append(
                f"{entry_date:<12} {trade.setup_type:<20} {entry_time:>8} {exit_time:>8} "
                f"{pnl_str:>12} {trade.exit_reason:<20}"
            )
            
        lines.append("")
        return lines
        
    def _generate_equity_curve(self, results: Dict) -> List[str]:
        """Generate ASCII equity curve"""
        lines = []
        lines.append("EQUITY CURVE")
        lines.append("-" * 70)
        
        trades = results.get("trades", [])
        if not trades:
            lines.append("No trades to display")
            return lines
            
        # Calculate cumulative P&L
        cumulative = []
        running_total = 0
        for trade in sorted(trades, key=lambda t: t.exit_time or t.entry_time):
            running_total += trade.net_pnl
            cumulative.append(running_total)
            
        if not cumulative:
            return lines
            
        # ASCII chart parameters
        width = 60
        height = 15
        
        min_val = min(cumulative)
        max_val = max(cumulative)
        range_val = max_val - min_val if max_val != min_val else 1
        
        # Create chart
        chart = [[' ' for _ in range(width)] for _ in range(height)]
        
        # Plot points
        for i, val in enumerate(cumulative):
            x = int(i * (width - 1) / max(1, len(cumulative) - 1))
            y = int((val - min_val) * (height - 1) / range_val)
            y = height - 1 - y  # Invert Y axis
            
            if 0 <= x < width and 0 <= y < height:
                chart[y][x] = '█'
                
        # Add zero line
        if min_val < 0 < max_val:
            zero_y = int((0 - min_val) * (height - 1) / range_val)
            zero_y = height - 1 - zero_y
            if 0 <= zero_y < height:
                for x in range(width):
                    if chart[zero_y][x] == ' ':
                        chart[zero_y][x] = '-'
                        
        # Render chart
        lines.append(f"  ₹{max_val:>10,.0f} ┤")
        for row in chart:
            lines.append(f"              │{''.join(row)}")
        lines.append(f"  ₹{min_val:>10,.0f} ┤")
        lines.append(f"              └{'─' * width}")
        lines.append(f"               Start{' ' * (width - 10)}End")
        lines.append("")
        
        return lines
        
    def _generate_recommendations(self, results: Dict) -> List[str]:
        """Generate recommendations based on results"""
        lines = []
        lines.append("ANALYSIS & RECOMMENDATIONS")
        lines.append("-" * 70)
        
        summary = results.get("summary", {})
        setup_stats = results.get("setup_breakdown", {})
        
        recommendations = []
        
        # Win rate analysis
        win_rate = summary.get("win_rate", 0)
        if win_rate < 50:
            recommendations.append(
                "⚠️  Win rate below 50%. Consider tightening entry criteria."
            )
        elif win_rate >= 60:
            recommendations.append(
                "✅ Strong win rate. Strategy selection is working well."
            )
            
        # Profit factor
        pf = summary.get("profit_factor", 0)
        if pf < 1.5:
            recommendations.append(
                "⚠️  Profit factor below 1.5. Consider improving risk:reward ratio."
            )
        elif pf >= 2.0:
            recommendations.append(
                "✅ Excellent profit factor. Good risk management."
            )
            
        # Sharpe ratio
        sharpe = summary.get("sharpe_ratio", 0)
        if sharpe < 1.0:
            recommendations.append(
                "⚠️  Sharpe ratio below 1.0. Returns are volatile relative to risk."
            )
        elif sharpe >= 2.0:
            recommendations.append(
                "✅ Strong risk-adjusted returns."
            )
            
        # Setup-specific recommendations
        for setup, stats in setup_stats.items():
            if stats["trades"] >= 5:  # Only analyze with enough samples
                if stats["win_rate"] < 40:
                    recommendations.append(
                        f"⚠️  {setup}: Low win rate ({stats['win_rate']:.0f}%). "
                        f"Review entry criteria for this setup."
                    )
                if stats["pnl"] < 0:
                    recommendations.append(
                        f"⚠️  {setup}: Net negative P&L. Consider disabling this setup."
                    )
                    
        # Max drawdown
        max_dd = summary.get("max_drawdown", 0)
        initial_capital = results.get("config", {}).get("initial_capital", 500000)
        dd_pct = max_dd / initial_capital * 100 if initial_capital > 0 else 0
        
        if dd_pct > 5:
            recommendations.append(
                f"⚠️  Max drawdown of {dd_pct:.1f}% exceeded 5%. "
                f"Review position sizing."
            )
            
        if not recommendations:
            recommendations.append("✅ No major issues identified.")
            
        for rec in recommendations:
            lines.append(f"  {rec}")
            
        lines.append("")
        lines.append("=" * 70)
        lines.append("END OF REPORT")
        lines.append("=" * 70)
        
        return lines


def generate_quick_report(results: Dict) -> str:
    """Quick one-line summary"""
    summary = results.get("summary", {})
    return (
        f"Trades: {summary.get('total_trades', 0)} | "
        f"Win Rate: {summary.get('win_rate', 0):.1f}% | "
        f"Net P&L: ₹{summary.get('net_pnl', 0):,.2f} | "
        f"Return: {summary.get('return_pct', 0):.2f}%"
    )
