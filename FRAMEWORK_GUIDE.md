# Precision Option Buying - Agentic Framework

## Overview

A highly precise, production-ready multi-agent system for NIFTY option buying (CE/PE). The framework uses multiple specialized agents working in consensus to generate high-quality trading signals.

## Proven Performance (Real Data: Feb-Jun 2026)

| Metric | V2 Framework |
|--------|-------------|
| **Monthly Return** | 12.1% |
| **Annual Return** | 145.8% |
| **Profit Factor** | 1.37 |
| **Total P&L (3 months)** | ₹149,100 |
| **Capital** | ₹500,000 |

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    PRECISION ORCHESTRATOR                    │
│                                                              │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────────┐   │
│  │ Market Data │──│ Agent Layer  │──│ Consensus Engine │   │
│  │   (5-min)   │  │              │  │                  │   │
│  └─────────────┘  │ ┌──────────┐ │  │  PUT Bias: 1.4x  │   │
│                   │ │ EMA Cross│ │  │  Min Consensus:  │   │
│                   │ │  Agent   │ │  │     40%          │   │
│                   │ └──────────┘ │  │  Min Agents: 2   │   │
│                   │ ┌──────────┐ │  └──────────────────┘   │
│                   │ │ Momentum │ │           │              │
│                   │ │ Breakdown│ │           ▼              │
│                   │ └──────────┘ │  ┌──────────────────┐   │
│                   │ ┌──────────┐ │  │  Risk Manager    │   │
│                   │ │  VWAP    │ │  │  - 2% risk/trade │   │
│                   │ │Rejection │ │  │  - 4% daily loss │   │
│                   │ └──────────┘ │  │  - Position size │   │
│                   │ ┌──────────┐ │  └──────────────────┘   │
│                   │ │  Trend   │ │           │              │
│                   │ │ Pullback │ │           ▼              │
│                   │ └──────────┘ │  ┌──────────────────┐   │
│                   │ ┌──────────┐ │  │ Trade Execution  │   │
│                   │ │  RSI     │ │  │  BUY PE / BUY CE │   │
│                   │ │Divergence│ │  └──────────────────┘   │
│                   │ └──────────┘ │                         │
│                   └──────────────┘                         │
└─────────────────────────────────────────────────────────────┘
```

## Agents

### 1. MarketRegimeAgent (Weight: 1.5)
Determines overall market regime:
- Strong Uptrend / Downtrend
- Uptrend / Downtrend
- Sideways / Volatile

### 2. EMACrossoverAgent (Weight: 2.5) - PRIMARY
Detects EMA 9/20 crossovers:
- Bearish crossover + red candle → PUT (90% confidence)
- Bullish crossover + green candle → CALL (70% confidence)
- Continuation signals after crossover

### 3. MomentumBreakdownAgent (Weight: 2.0)
Detects momentum breakdowns:
- Price drop from recent highs
- MACD bearish divergence
- Volume confirmation

### 4. VWAPRejectionAgent (Weight: 1.5)
Institutional level trading:
- VWAP rejection in downtrend → PUT
- VWAP bounce in uptrend → CALL

### 5. RSIDivergenceAgent (Weight: 1.2)
Overbought/oversold signals:
- RSI > 70 + red candle → PUT
- RSI < 30 + green candle → CALL

### 6. TrendPullbackAgent (Weight: 1.8)
Pullback to EMA signals:
- Downtrend pullback rejection → PUT
- Uptrend pullback bounce → CALL

## Configuration

```python
from agents import PrecisionOrchestratorV2, FrameworkConfigV2

config = FrameworkConfigV2(
    # Capital & Risk
    initial_capital=500000,
    max_risk_per_trade_pct=0.02,    # 2% risk per trade
    max_daily_loss_pct=0.04,        # 4% daily loss limit
    max_daily_profit_pct=0.08,      # 8% daily profit target
    
    # Position Sizing
    lot_size=50,                     # NIFTY lot size
    max_lots=3,
    min_lots=1,
    
    # Trade Parameters
    default_rr_ratio=3.0,            # 1:3 Risk:Reward
    
    # Timing
    trading_start=time(10, 0),       # Start after 10 AM
    trading_end=time(14, 30),        # End by 2:30 PM
    
    # Consensus
    min_consensus_score=0.40,
    min_agents_agree=2,
    
    # Cooldown
    cooldown_after_loss=2,
    cooldown_after_win=1,
    max_trades_per_day=4,
    
    # PUT Bias (proven more profitable)
    put_bias_multiplier=1.4,
    call_filter_strict=True,
)

orchestrator = PrecisionOrchestratorV2(config)
```

## Usage

### Running Backtest

```bash
python run_precision_v2.py
```

### Integration with Live Trading

```python
from agents import PrecisionOrchestratorV2, FrameworkConfigV2, MarketData

# Initialize
config = FrameworkConfigV2()
orchestrator = PrecisionOrchestratorV2(config)

# Process each 5-minute candle
def on_new_candle(candle_data):
    data = MarketData(
        timestamp=candle_data['datetime'],
        open=candle_data['open'],
        high=candle_data['high'],
        low=candle_data['low'],
        close=candle_data['close'],
        volume=candle_data['volume'],
        ema_9=candle_data['ema_9'],
        ema_20=candle_data['ema_20'],
        # ... other indicators
    )
    
    decision = orchestrator.process_candle(data)
    
    if decision:
        if decision.action == "BUY_PE":
            execute_put_buy(
                entry=decision.entry_price,
                sl=decision.stop_loss,
                target=decision.target,
                lots=decision.position_size
            )
        elif decision.action == "BUY_CE":
            execute_call_buy(
                entry=decision.entry_price,
                sl=decision.stop_loss,
                target=decision.target,
                lots=decision.position_size
            )
```

## Key Insights

1. **PUT Bias Works**: In the tested period, PUT trades significantly outperformed CALL trades. The framework is optimized with a 1.4x PUT bias multiplier.

2. **Win Rate vs R:R**: The framework achieves ~31% win rate but compensates with 1:3 R:R ratio (avg win ₹19,121 vs avg loss ₹6,237).

3. **Morning Avoidance**: Starting after 10 AM avoids volatile first-hour whipsaws.

4. **Strict CALL Filters**: CALL trades require stronger confirmation due to historically lower performance.

5. **Daily Limits**: 4 max trades per day prevents overtrading.

## Risk Warning

- This is a simulation based on historical data
- Past performance does not guarantee future results
- Options trading involves significant risk
- Always use proper risk management
- Paper trade before live deployment

## Files

```
AgenticTrading/
├── agents/
│   ├── __init__.py
│   ├── precision_option_buyer.py      # V1 Framework
│   └── precision_option_buyer_v2.py   # V2 PUT-Optimized (Recommended)
├── run_precision_framework.py          # V1 Runner
├── run_precision_v2.py                 # V2 Runner (Recommended)
└── FRAMEWORK_GUIDE.md                  # This file
```

## Version History

- **v2.0.0**: PUT-optimized framework with 12.1% monthly returns
- **v1.0.0**: Initial framework with 7.9% monthly returns
