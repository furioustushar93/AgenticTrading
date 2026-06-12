"""
MARKET WIZARDS TRADING STRATEGIES
=================================

Complete implementation of strategies from Trading Strategy Implementation Specs:

TREND FOLLOWING:
- SeykotaEMACrossover: 5/20 EMA crossover, <1% risk
- TurtleBreakout: 20/55 day breakouts with ATR-based units

MOMENTUM:
- MinerviniSEPA: 8-point trend template + VCP pattern
- DarvasBox: 52-week high breakouts with box formation
- LivermorePivotalPoint: Key S/R breakouts with reversal patterns

DEFENSIVE MACRO:
- PTJDefensiveMacro: 200 SMA filter, 5:1 R:R minimum

RISK MANAGEMENT:
- KellyCriterion: Optimal position sizing
- TurtleUnitSizer: ATR-based volatility sizing
- PTJRiskGate: 1% risk, 5:1 R:R validation
- DrawdownManager: Position reduction during drawdowns
- EdgeMonitor: Track strategy edge decay
"""

from .market_wizards import (
    # Base classes
    BaseStrategy,
    SignalType,
    MarketData,
    TradeSignal,
    RiskParameters,
    
    # Strategies
    SeykotaEMACrossover,
    TurtleBreakout,
    PTJDefensiveMacro,
    MinerviniSEPA,
    DarvasBox,
    LivermorePivotalPoint,
    
    # Orchestrator
    MarketWizardsOrchestrator,
)

from .risk_manager import (
    # Position tracking
    Position,
    RiskMetrics,
    
    # Sizing methods
    KellyCriterion,
    TurtleUnitSizer,
    
    # Risk gates
    PTJRiskGate,
    DrawdownManager,
    EdgeMonitor,
    
    # Master manager
    PortfolioRiskManager,
)

__all__ = [
    # Base
    "BaseStrategy",
    "SignalType", 
    "MarketData",
    "TradeSignal",
    "RiskParameters",
    
    # Strategies
    "SeykotaEMACrossover",
    "TurtleBreakout",
    "PTJDefensiveMacro",
    "MinerviniSEPA",
    "DarvasBox",
    "LivermorePivotalPoint",
    
    # Orchestrator
    "MarketWizardsOrchestrator",
    
    # Risk
    "Position",
    "RiskMetrics",
    "KellyCriterion",
    "TurtleUnitSizer",
    "PTJRiskGate",
    "DrawdownManager",
    "EdgeMonitor",
    "PortfolioRiskManager",
]

__version__ = "1.0.0"
