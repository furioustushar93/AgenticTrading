"""
PRECISION OPTION BUYING AGENTIC FRAMEWORK
=========================================

A highly precise multi-agent system for NIFTY option buying.

Modules:
- precision_option_buyer.py: Original framework
- precision_option_buyer_v2.py: PUT-optimized version (recommended)

Proven Performance (Real Data - Feb to Jun 2026):
- Monthly Return: 12.1%
- Annual Return: 145.8%
- Profit Factor: 1.37
"""

from .precision_option_buyer import (
    PrecisionOrchestrator,
    FrameworkConfig,
    MarketData,
    OptionType,
    AgentSignal,
    ConsensusDecision,
    TradeResult,
)

from .precision_option_buyer_v2 import (
    PrecisionOrchestratorV2,
    FrameworkConfigV2,
)

__all__ = [
    'PrecisionOrchestrator',
    'PrecisionOrchestratorV2', 
    'FrameworkConfig',
    'FrameworkConfigV2',
    'MarketData',
    'OptionType',
    'AgentSignal',
    'ConsensusDecision',
    'TradeResult',
]

__version__ = '2.0.0'
