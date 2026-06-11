# AgenticTrading - Multi-Agent Algo Trading System

A production-grade multi-agent algorithmic trading platform for Indian F&O and Crypto markets. Features conversational AI agents, real-time signals, and web dashboard.

## Live Dashboard

**Deploy to Render.com** - Just connect this repo!

```bash
# Run locally
pip install -r requirements.txt
python app.py
# Open http://localhost:8080
```

## Crypto Trading (NEW!)

- **Live BTC/ETH Signals** - Real-time Binance data
- **5 EMA Reversal** (Subhashish Pani) - 88% confidence
- **9/20 EMA Crossover** (Stock Burner) - 80% confidence
- **Backtested Performance**: BTC +168.6% monthly, 63.6% win rate

---

## Indian F&O System

A production-grade multi-agent algorithmic trading platform for Indian equity derivatives (F&O) on NSE. Built with LangGraph, Python asyncio, and Redis Streams.

## System Overview

The system deploys multiple AI agents that debate strategy before any order is placed:

- **Market Analyst Agent**: Continuous market regime classification and technical indicator computation
- **Strategy Selector Agent**: Matches market regime to trading setups from the playbook
- **Greeks Engine Agent**: Real-time option Greeks computation (Delta, Theta, Vega, Gamma)
- **News & Events Agent**: Monitors economic calendar and live news for event-day detection
- **Risk Manager Agent**: Enforces hard risk rules with absolute veto power
- **Orchestrator Agent**: Runs multi-agent debate protocol and issues final go/no-go
- **Execution Agent**: Places and manages broker orders via Zerodha Kite API
- **Trade Journal Agent**: Records trades and computes performance metrics

## Trading Setups

1. **Daily Expiry Iron Fly** - Theta decay capture on expiry days
2. **3 PM Short-Covering Scalp** - Momentum capture in final hour
3. **CPR Pullback + VWAP Confluence** - Trending day directional trades
4. **Event-Day Vega Crush** - IV contraction post-event plays
5. **9/20 EMA Crossover (Stockburner)** - EMA crossover strategy for intraday momentum

### Stockburner 9/20 EMA Strategy

A popular intraday strategy based on EMA crossovers:

**Entry Rules:**
- **Long Entry**: 9 EMA crosses above 20 EMA with 2-candle confirmation
- **Short Entry**: 9 EMA crosses below 20 EMA with 2-candle confirmation
- **Timeframe**: 5-minute candles
- **Entry Window**: 9:30 AM - 2:30 PM
- **Instruments**: NIFTY, BANKNIFTY ATM options

**Exit Rules:**
- **Target**: 50% profit on premium
- **Stop Loss**: 25% of premium
- **Trail**: Follow 9 EMA after 30% profit
- **Time Exit**: 3:15 PM forced exit

**Position Sizing:**
- Buy ATM CE for bullish crossover
- Buy ATM PE for bearish crossover
- Standard lot sizing per risk rules

## Risk Rules (Non-Negotiable)

| Rule | Description | Value |
|------|-------------|-------|
| R-01 | Max risk per trade | 1-2% of capital |
| R-02 | Daily loss cap | 3% of capital |
| R-03 | No overnight FnO carry | Square off by 3:25 PM |
| R-04 | No naked option selling | Hedge required |
| R-05 | VIX guard | No entries if VIX > 20 |
| R-06 | Single leg SL | 20-30% of premium |
| R-07 | Max concurrent positions | 3 |
| R-08 | No revenge trading | Session lock after cap breach |

**The Risk Manager Agent has absolute veto power. No other agent can bypass it.**

## Quick Start

### Prerequisites

- Docker and Docker Compose
- Python 3.11+
- Zerodha Kite API access (for live trading)
- Anthropic API key (for Claude)

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd AgenticTrading

# Copy environment template
cp .env.example .env

# Edit .env with your credentials
vim .env

# Start the system
docker compose up -d

# Check health
./scripts/health_check.sh
```

### Configuration

Edit `.env` file with your settings:

```bash
# Broker
ZERODHA_API_KEY=your_api_key
ZERODHA_API_SECRET=your_api_secret

# LLM
ANTHROPIC_API_KEY=your_anthropic_key

# Risk (adjust as needed)
RISK_MAX_PER_TRADE_PCT=0.02
RISK_DAILY_LOSS_PCT=0.03

# Capital
ACTIVE_CAPITAL=200000

# Mode
PAPER_TRADE_MODE=true  # Set false for live trading
```

## Daily Operations

### Morning Startup (9:00 AM IST)

```bash
./scripts/startup.sh
```

1. Run health check
2. Verify broker login
3. Check pre-market indicators
4. Review event calendar
5. Confirm system ready

### Evening Shutdown (4:15 PM IST)

```bash
./scripts/shutdown.sh
```

1. Verify all positions closed
2. Generate session report
3. Archive logs
4. Backup database
5. Stop containers

### Admin Commands

```bash
# Trigger kill switch (emergency)
python scripts/admin.py kill --reason "Manual intervention required"

# View system status
python scripts/admin.py status

# List open positions
python scripts/admin.py positions

# Reset session lock (use with caution)
python scripts/admin.py reset
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Market Data Sources                       │
│   NSE Tick Feed │ India VIX │ OI Chain │ News API           │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                  Redis Streams Message Bus                   │
│   stream:ticks │ stream:regime │ stream:orders │ ...        │
└────────────────────────────┬────────────────────────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        ▼                    ▼                    ▼
┌───────────────┐   ┌───────────────┐   ┌───────────────┐
│Market Analyst │   │Strategy       │   │ Greeks        │
│   Agent       │   │Selector Agent │   │ Engine Agent  │
└───────┬───────┘   └───────┬───────┘   └───────┬───────┘
        │                   │                   │
        └───────────────────┼───────────────────┘
                            ▼
                ┌───────────────────────┐
                │   Orchestrator Agent  │
                │   (Debate Protocol)   │
                └───────────┬───────────┘
                            │
                            ▼
                ┌───────────────────────┐
                │   Risk Manager Agent  │  ← ABSOLUTE VETO
                │   (Kill Switch)       │
                └───────────┬───────────┘
                            │
                            ▼
                ┌───────────────────────┐
                │   Execution Agent     │
                │   (Zerodha API)       │
                └───────────────────────┘
```

## Monitoring

### Grafana Dashboard

Access at `http://localhost:3000` (default: admin/admin)

- Real-time P&L
- Trade history
- Win rate by setup
- Risk events
- Agent health

### Telegram Alerts

Configure in `.env`:

```bash
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
```

Alerts include:
- Kill switch activations
- Trade fills
- Risk violations
- Session summaries

## Project Structure

```
AgenticTrading/
├── src/
│   ├── agents/          # All trading agents
│   │   ├── market_analyst.py
│   │   ├── strategy_selector.py
│   │   ├── greeks_engine.py
│   │   ├── news_agent.py
│   │   ├── risk_manager.py
│   │   ├── orchestrator.py
│   │   ├── execution_agent.py
│   │   └── trade_journal.py
│   ├── broker/          # Broker adapters
│   ├── core/            # Config, schemas, message bus
│   └── utils/           # Telegram, logging utilities
├── docker/              # Docker configurations
├── scripts/             # Operational scripts
├── config/              # Configuration files
└── tests/               # Test suite
```

## SEBI Compliance

This system is designed to comply with SEBI algorithmic trading regulations:

- ✅ Kill switch with immediate execution
- ✅ Full audit trail of all decisions
- ✅ Unique order tagging
- ✅ Position limit compliance
- ✅ No prohibited trading behaviors

**Note:** Algo trading approval from your broker is required before live deployment.

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Local Development

```bash
# Start infrastructure only
docker compose up redis postgres -d

# Run agents locally
python -m src.agents.market_analyst
```

## Disclaimer

This software is for educational purposes. Trading in F&O involves substantial risk of loss. Past performance is not indicative of future results. Always paper trade first and never risk money you cannot afford to lose.

## License

Proprietary - Internal Use Only
