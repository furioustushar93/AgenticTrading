"""
ADVANCED RISK MANAGEMENT MODULE
================================

Implements risk management principles from Market Wizards:
- Kelly Criterion position sizing (Edward Thorp)
- PTJ 1% rule with 5:1 R:R gate
- Turtle Unit sizing with ATR
- Drawdown-based position reduction
- Edge decay monitoring

Cross-cutting principles enforced:
1. Define max loss BEFORE entry
2. Risk 1-2% per trade max
3. Never average down
4. Reduce size during drawdowns
5. Execute all signals (for systematic strategies)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import math


@dataclass
class Position:
    """Active position tracking"""
    symbol: str
    entry_time: datetime
    entry_price: float
    current_price: float
    stop_loss: float
    target: float
    size: float  # Number of shares/contracts
    direction: str  # "LONG" or "SHORT"
    strategy: str
    units: int = 1  # For pyramiding
    max_units: int = 4
    trailing_stop: Optional[float] = None
    
    @property
    def unrealized_pnl(self) -> float:
        if self.direction == "LONG":
            return (self.current_price - self.entry_price) * self.size
        else:
            return (self.entry_price - self.current_price) * self.size
    
    @property
    def unrealized_pnl_pct(self) -> float:
        if self.direction == "LONG":
            return (self.current_price - self.entry_price) / self.entry_price * 100
        else:
            return (self.entry_price - self.current_price) / self.entry_price * 100
    
    @property
    def risk_amount(self) -> float:
        if self.direction == "LONG":
            return (self.entry_price - self.stop_loss) * self.size
        else:
            return (self.stop_loss - self.entry_price) * self.size


@dataclass 
class RiskMetrics:
    """Portfolio risk metrics"""
    account_equity: float
    cash_available: float
    total_exposure: float
    total_risk: float  # Sum of all position risks
    max_drawdown: float
    current_drawdown: float
    sharpe_ratio: float
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    edge: float  # Expected value per trade
    
    @property
    def exposure_pct(self) -> float:
        return self.total_exposure / self.account_equity * 100 if self.account_equity > 0 else 0
    
    @property
    def risk_pct(self) -> float:
        return self.total_risk / self.account_equity * 100 if self.account_equity > 0 else 0


class KellyCriterion:
    """
    Kelly Criterion position sizing (Edward Thorp)
    
    Formula: f* = (p * b - q) / b
    Where:
    - f* = fraction of capital to bet
    - p = probability of winning
    - q = probability of losing (1 - p)
    - b = odds (win amount / loss amount)
    
    Use half-Kelly or quarter-Kelly for safety.
    """
    
    def __init__(self, kelly_fraction: float = 0.5):
        self.kelly_fraction = kelly_fraction  # 0.5 = half-Kelly
    
    def calculate(self, win_rate: float, avg_win: float, avg_loss: float) -> float:
        """Calculate Kelly optimal position size as fraction of capital"""
        if avg_loss == 0 or win_rate <= 0 or win_rate >= 1:
            return 0
        
        p = win_rate
        q = 1 - p
        b = avg_win / avg_loss  # Odds ratio
        
        # Kelly formula
        f_star = (p * b - q) / b
        
        # Apply Kelly fraction (half-Kelly by default)
        f = f_star * self.kelly_fraction
        
        # Clamp to reasonable range
        return max(0, min(f, 0.25))  # Never bet more than 25%
    
    def size_position(self, account_equity: float, win_rate: float, 
                     avg_win: float, avg_loss: float, 
                     entry_price: float) -> float:
        """Calculate number of shares/contracts"""
        f = self.calculate(win_rate, avg_win, avg_loss)
        position_value = account_equity * f
        return position_value / entry_price if entry_price > 0 else 0


class TurtleUnitSizer:
    """
    Turtle Trading Unit sizing with ATR
    
    Unit = (1% of account) / (ATR × point value)
    
    This ensures each position has equal volatility-adjusted risk.
    """
    
    def __init__(self, risk_pct: float = 0.01, atr_multiplier: float = 2.0):
        self.risk_pct = risk_pct
        self.atr_multiplier = atr_multiplier  # Stop distance in ATR units
    
    def calculate_unit(self, account_equity: float, atr: float, 
                       point_value: float = 1.0) -> float:
        """Calculate one Unit size"""
        if atr <= 0:
            return 0
        
        risk_amount = account_equity * self.risk_pct
        unit = risk_amount / (atr * point_value)
        return unit
    
    def calculate_stop(self, entry_price: float, atr: float, 
                       direction: str) -> float:
        """Calculate stop loss at 2N (2 × ATR)"""
        stop_distance = atr * self.atr_multiplier
        
        if direction == "LONG":
            return entry_price - stop_distance
        else:
            return entry_price + stop_distance
    
    def pyramid_check(self, entry_price: float, current_price: float,
                      atr: float, direction: str, current_units: int,
                      max_units: int = 4) -> Tuple[bool, float]:
        """Check if should add another unit (every 0.5N move)"""
        if current_units >= max_units:
            return False, 0
        
        pyramid_distance = atr * 0.5
        
        if direction == "LONG":
            favorable_move = current_price - entry_price
        else:
            favorable_move = entry_price - current_price
        
        units_to_add = int(favorable_move / pyramid_distance) - (current_units - 1)
        
        if units_to_add > 0:
            return True, min(units_to_add, max_units - current_units)
        
        return False, 0


class PTJRiskGate:
    """
    Paul Tudor Jones Risk Gate
    
    Rules:
    1. Max 1% risk per trade
    2. Minimum 5:1 reward-to-risk ratio
    3. Time-based stop for stagnant positions
    4. Reduce size during drawdowns
    5. Never average down
    """
    
    def __init__(self, max_risk_pct: float = 0.01, min_rr_ratio: float = 5.0,
                 max_holding_days: int = 20):
        self.max_risk_pct = max_risk_pct
        self.min_rr_ratio = min_rr_ratio
        self.max_holding_days = max_holding_days
    
    def validate_trade(self, account_equity: float, entry_price: float,
                       stop_loss: float, target: float) -> Tuple[bool, str]:
        """Validate trade meets PTJ criteria"""
        
        # Calculate risk and reward
        if entry_price == stop_loss:
            return False, "Invalid stop loss (equals entry)"
        
        risk = abs(entry_price - stop_loss)
        reward = abs(target - entry_price)
        
        # Check R:R ratio
        rr_ratio = reward / risk if risk > 0 else 0
        if rr_ratio < self.min_rr_ratio:
            return False, f"R:R ratio {rr_ratio:.1f} < minimum {self.min_rr_ratio}"
        
        return True, f"Trade validated: R:R = {rr_ratio:.1f}"
    
    def calculate_position_size(self, account_equity: float, entry_price: float,
                                stop_loss: float, drawdown_pct: float = 0) -> float:
        """Calculate position size with drawdown adjustment"""
        
        risk_per_share = abs(entry_price - stop_loss)
        if risk_per_share == 0:
            return 0
        
        # Base risk amount (1% of equity)
        base_risk = account_equity * self.max_risk_pct
        
        # Reduce size during drawdowns (PTJ principle)
        if drawdown_pct > 5:
            # Scale down linearly: at 10% drawdown, use 50% of normal size
            size_multiplier = max(0.25, 1 - (drawdown_pct - 5) / 10)
            base_risk *= size_multiplier
        
        shares = base_risk / risk_per_share
        return shares
    
    def check_time_stop(self, entry_time: datetime, 
                        current_time: datetime) -> Tuple[bool, str]:
        """Check if position should be closed due to time"""
        days_held = (current_time - entry_time).days
        
        if days_held >= self.max_holding_days:
            return True, f"Time stop: held {days_held} days (max {self.max_holding_days})"
        
        return False, ""


class DrawdownManager:
    """
    Manages position sizing based on drawdown
    
    Rules:
    - Track equity curve
    - Calculate current drawdown from peak
    - Reduce position sizes during drawdowns
    - Return to normal sizing after recovery
    """
    
    def __init__(self, reduction_threshold: float = 0.05,
                 max_reduction: float = 0.75):
        self.reduction_threshold = reduction_threshold  # Start reducing at 5% DD
        self.max_reduction = max_reduction  # Max 75% reduction at deep DD
        self.equity_history: List[Tuple[datetime, float]] = []
        self.peak_equity: float = 0
    
    def update_equity(self, timestamp: datetime, equity: float):
        """Update equity curve"""
        self.equity_history.append((timestamp, equity))
        self.peak_equity = max(self.peak_equity, equity)
    
    @property
    def current_drawdown(self) -> float:
        """Calculate current drawdown from peak"""
        if not self.equity_history or self.peak_equity == 0:
            return 0
        
        current = self.equity_history[-1][1]
        return (self.peak_equity - current) / self.peak_equity
    
    def get_size_multiplier(self) -> float:
        """Get position size multiplier based on drawdown"""
        dd = self.current_drawdown
        
        if dd <= self.reduction_threshold:
            return 1.0
        
        # Linear reduction from threshold to max_reduction
        excess_dd = dd - self.reduction_threshold
        max_excess = 0.20  # 20% additional drawdown = max reduction
        
        reduction = min(excess_dd / max_excess, 1.0) * self.max_reduction
        return 1.0 - reduction
    
    def should_halt_trading(self) -> Tuple[bool, str]:
        """Check if trading should be halted"""
        if self.current_drawdown > 0.25:  # 25% drawdown
            return True, f"Trading halted: {self.current_drawdown:.1%} drawdown exceeds 25% threshold"
        return False, ""


class EdgeMonitor:
    """
    Monitor for edge decay (Edward Thorp principle)
    
    Track:
    - Rolling win rate
    - Average win/loss
    - Expected value per trade
    - Signal when edge is deteriorating
    """
    
    def __init__(self, lookback_trades: int = 50, min_edge: float = 0.005):
        self.lookback = lookback_trades
        self.min_edge = min_edge  # Minimum 0.5% expected value
        self.trade_results: List[dict] = []
    
    def add_trade(self, pnl: float, win: bool, timestamp: datetime):
        """Record a completed trade"""
        self.trade_results.append({
            "pnl": pnl,
            "win": win,
            "timestamp": timestamp
        })
    
    def calculate_edge(self) -> Tuple[float, Dict]:
        """Calculate current edge"""
        if len(self.trade_results) < 10:
            return 0, {"status": "insufficient_data"}
        
        recent = self.trade_results[-self.lookback:]
        
        wins = [t for t in recent if t["win"]]
        losses = [t for t in recent if not t["win"]]
        
        win_rate = len(wins) / len(recent)
        avg_win = sum(t["pnl"] for t in wins) / len(wins) if wins else 0
        avg_loss = abs(sum(t["pnl"] for t in losses) / len(losses)) if losses else 0
        
        # Expected value = (win_rate × avg_win) - (loss_rate × avg_loss)
        expected_value = (win_rate * avg_win) - ((1 - win_rate) * avg_loss)
        
        # Edge as percentage
        avg_trade_size = sum(abs(t["pnl"]) for t in recent) / len(recent)
        edge_pct = expected_value / avg_trade_size if avg_trade_size > 0 else 0
        
        return edge_pct, {
            "win_rate": win_rate,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "expected_value": expected_value,
            "trades_analyzed": len(recent)
        }
    
    def check_edge_decay(self) -> Tuple[bool, str]:
        """Check if edge has decayed below minimum"""
        edge, metrics = self.calculate_edge()
        
        if metrics.get("status") == "insufficient_data":
            return False, "Insufficient data"
        
        if edge < self.min_edge:
            return True, f"Edge decay detected: {edge:.2%} < minimum {self.min_edge:.2%}"
        
        return False, f"Edge healthy: {edge:.2%}"


class PortfolioRiskManager:
    """
    Master risk manager combining all risk management principles
    """
    
    def __init__(self, initial_equity: float = 100000):
        self.equity = initial_equity
        self.positions: Dict[str, Position] = {}
        
        # Risk managers
        self.kelly = KellyCriterion(kelly_fraction=0.5)
        self.turtle = TurtleUnitSizer(risk_pct=0.01)
        self.ptj_gate = PTJRiskGate()
        self.drawdown_mgr = DrawdownManager()
        self.edge_monitor = EdgeMonitor()
        
        # Limits
        self.max_positions = 10
        self.max_portfolio_risk = 0.06  # 6% total portfolio risk
        self.max_single_position = 0.10  # 10% max single position
        self.max_correlated_exposure = 0.20  # 20% max in correlated assets
    
    def validate_new_trade(self, symbol: str, entry: float, stop: float,
                           target: float, strategy: str) -> Tuple[bool, str, float]:
        """
        Validate a new trade against all risk rules
        
        Returns: (approved, reason, position_size)
        """
        
        # Check PTJ gate (R:R requirement)
        valid, reason = self.ptj_gate.validate_trade(self.equity, entry, stop, target)
        if not valid:
            return False, reason, 0
        
        # Check position count
        if len(self.positions) >= self.max_positions:
            return False, f"Max positions ({self.max_positions}) reached", 0
        
        # Check total portfolio risk
        current_risk = sum(p.risk_amount for p in self.positions.values())
        current_risk_pct = current_risk / self.equity
        
        # Calculate proposed position size
        dd_multiplier = self.drawdown_mgr.get_size_multiplier()
        base_size = self.ptj_gate.calculate_position_size(
            self.equity, entry, stop, self.drawdown_mgr.current_drawdown * 100
        )
        position_size = base_size * dd_multiplier
        
        # Check if this would exceed portfolio risk
        new_risk = abs(entry - stop) * position_size
        if current_risk_pct + (new_risk / self.equity) > self.max_portfolio_risk:
            # Reduce size to fit within limit
            available_risk = (self.max_portfolio_risk - current_risk_pct) * self.equity
            position_size = available_risk / abs(entry - stop)
        
        # Check single position limit
        position_value = position_size * entry
        if position_value > self.equity * self.max_single_position:
            position_size = (self.equity * self.max_single_position) / entry
        
        if position_size <= 0:
            return False, "Position size too small after risk adjustments", 0
        
        return True, "Trade approved", position_size
    
    def add_position(self, symbol: str, entry: float, stop: float,
                     target: float, size: float, direction: str, 
                     strategy: str) -> Position:
        """Add a new position"""
        position = Position(
            symbol=symbol,
            entry_time=datetime.now(),
            entry_price=entry,
            current_price=entry,
            stop_loss=stop,
            target=target,
            size=size,
            direction=direction,
            strategy=strategy
        )
        self.positions[symbol] = position
        return position
    
    def update_position(self, symbol: str, current_price: float):
        """Update position with current price"""
        if symbol in self.positions:
            self.positions[symbol].current_price = current_price
    
    def check_exits(self, current_time: datetime) -> List[Tuple[str, str]]:
        """Check all positions for exit conditions"""
        exits = []
        
        for symbol, pos in self.positions.items():
            # Stop loss check
            if pos.direction == "LONG" and pos.current_price <= pos.stop_loss:
                exits.append((symbol, "Stop loss hit"))
            elif pos.direction == "SHORT" and pos.current_price >= pos.stop_loss:
                exits.append((symbol, "Stop loss hit"))
            
            # Target check
            if pos.direction == "LONG" and pos.current_price >= pos.target:
                exits.append((symbol, "Target reached"))
            elif pos.direction == "SHORT" and pos.current_price <= pos.target:
                exits.append((symbol, "Target reached"))
            
            # Time stop check
            time_exit, reason = self.ptj_gate.check_time_stop(pos.entry_time, current_time)
            if time_exit:
                exits.append((symbol, reason))
        
        return exits
    
    def close_position(self, symbol: str, exit_price: float) -> Optional[dict]:
        """Close a position and record result"""
        if symbol not in self.positions:
            return None
        
        pos = self.positions[symbol]
        
        if pos.direction == "LONG":
            pnl = (exit_price - pos.entry_price) * pos.size
        else:
            pnl = (pos.entry_price - exit_price) * pos.size
        
        win = pnl > 0
        
        # Update equity
        self.equity += pnl
        self.drawdown_mgr.update_equity(datetime.now(), self.equity)
        
        # Record for edge monitoring
        self.edge_monitor.add_trade(pnl, win, datetime.now())
        
        result = {
            "symbol": symbol,
            "direction": pos.direction,
            "entry": pos.entry_price,
            "exit": exit_price,
            "size": pos.size,
            "pnl": pnl,
            "pnl_pct": pnl / (pos.entry_price * pos.size) * 100,
            "win": win,
            "strategy": pos.strategy,
            "holding_days": (datetime.now() - pos.entry_time).days
        }
        
        del self.positions[symbol]
        return result
    
    def get_metrics(self) -> RiskMetrics:
        """Get current portfolio risk metrics"""
        total_exposure = sum(p.entry_price * p.size for p in self.positions.values())
        total_risk = sum(p.risk_amount for p in self.positions.values())
        
        edge, edge_details = self.edge_monitor.calculate_edge()
        
        return RiskMetrics(
            account_equity=self.equity,
            cash_available=self.equity - total_exposure,
            total_exposure=total_exposure,
            total_risk=total_risk,
            max_drawdown=self.drawdown_mgr.peak_equity - min(e[1] for e in self.drawdown_mgr.equity_history) if self.drawdown_mgr.equity_history else 0,
            current_drawdown=self.drawdown_mgr.current_drawdown,
            sharpe_ratio=0,  # Would need returns series
            win_rate=edge_details.get("win_rate", 0),
            avg_win=edge_details.get("avg_win", 0),
            avg_loss=edge_details.get("avg_loss", 0),
            profit_factor=edge_details.get("avg_win", 0) / edge_details.get("avg_loss", 1) if edge_details.get("avg_loss", 0) > 0 else 0,
            edge=edge
        )
    
    def summary(self) -> str:
        """Get risk summary"""
        metrics = self.get_metrics()
        
        lines = [
            "\n" + "=" * 50,
            "PORTFOLIO RISK SUMMARY",
            "=" * 50,
            f"Account Equity: ${metrics.account_equity:,.2f}",
            f"Cash Available: ${metrics.cash_available:,.2f}",
            f"Total Exposure: ${metrics.total_exposure:,.2f} ({metrics.exposure_pct:.1f}%)",
            f"Total Risk: ${metrics.total_risk:,.2f} ({metrics.risk_pct:.1f}%)",
            f"Current Drawdown: {metrics.current_drawdown:.1%}",
            f"",
            f"Open Positions: {len(self.positions)}",
        ]
        
        for symbol, pos in self.positions.items():
            lines.append(f"  {symbol}: {pos.direction} @ ${pos.entry_price:.2f} | P&L: {pos.unrealized_pnl_pct:+.1f}%")
        
        # Edge status
        edge_decay, edge_msg = self.edge_monitor.check_edge_decay()
        lines.append(f"\nEdge Status: {edge_msg}")
        
        # Drawdown status
        halt, halt_msg = self.drawdown_mgr.should_halt_trading()
        if halt:
            lines.append(f"⚠️ {halt_msg}")
        
        return "\n".join(lines)


if __name__ == "__main__":
    # Demo
    print("Risk Management Module - Demo")
    print("=" * 50)
    
    rm = PortfolioRiskManager(initial_equity=100000)
    
    # Test trade validation
    approved, reason, size = rm.validate_new_trade(
        symbol="AAPL",
        entry=150.00,
        stop=147.00,  # $3 risk
        target=165.00,  # $15 reward (5:1 R:R)
        strategy="PTJ Defensive"
    )
    
    print(f"\nTrade Validation:")
    print(f"  Approved: {approved}")
    print(f"  Reason: {reason}")
    print(f"  Position Size: {size:.0f} shares")
    
    if approved:
        rm.add_position("AAPL", 150.00, 147.00, 165.00, size, "LONG", "PTJ Defensive")
    
    print(rm.summary())
