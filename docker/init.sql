-- FnO Multi-Agent Algo Trading System
-- PostgreSQL + TimescaleDB Initialization

-- Enable TimescaleDB extension
CREATE EXTENSION IF NOT EXISTS timescaledb;

-- Enable UUID extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ===================
-- CORE TABLES
-- ===================

-- Trade records
CREATE TABLE trades (
    trade_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_date DATE NOT NULL,
    setup_type VARCHAR(50) NOT NULL,
    instrument VARCHAR(20) NOT NULL,
    regime_at_entry VARCHAR(50),
    legs JSONB NOT NULL,
    entry_time TIMESTAMPTZ NOT NULL,
    exit_time TIMESTAMPTZ,
    entry_greeks JSONB,
    exit_greeks JSONB,
    entry_prices JSONB,
    exit_prices JSONB,
    gross_pnl NUMERIC(12,2),
    brokerage NUMERIC(12,2),
    net_pnl NUMERIC(12,2),
    slippage_pts NUMERIC(8,2),
    exit_reason VARCHAR(50),
    debate_log_id UUID,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Create index for faster queries
CREATE INDEX idx_trades_session_date ON trades(session_date);
CREATE INDEX idx_trades_setup_type ON trades(setup_type);
CREATE INDEX idx_trades_instrument ON trades(instrument);

-- Debate logs (multi-agent decision records)
CREATE TABLE debate_logs (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    trigger_type VARCHAR(50) NOT NULL,
    market_analyst_signal JSONB,
    strategy_selector_signal JSONB,
    greeks_engine_signal JSONB,
    news_agent_signal JSONB,
    risk_manager_decision JSONB,
    orchestrator_decision JSONB,
    final_outcome VARCHAR(20) NOT NULL, -- 'execute', 'no_trade', 'rejected'
    reasoning TEXT,
    execution_order_id UUID
);

CREATE INDEX idx_debate_logs_timestamp ON debate_logs(timestamp);

-- Risk decisions audit log (append-only)
CREATE TABLE risk_audit_log (
    id BIGSERIAL PRIMARY KEY,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    rule_id VARCHAR(10) NOT NULL,
    trade_id UUID,
    decision VARCHAR(20) NOT NULL, -- 'approved', 'rejected', 'kill_switch'
    reason TEXT NOT NULL,
    parameters JSONB,
    capital_at_risk NUMERIC(12,2),
    daily_pnl_at_decision NUMERIC(12,2)
);

-- Make risk audit log append-only (no updates/deletes)
CREATE RULE risk_audit_no_update AS ON UPDATE TO risk_audit_log DO INSTEAD NOTHING;
CREATE RULE risk_audit_no_delete AS ON DELETE TO risk_audit_log DO INSTEAD NOTHING;

CREATE INDEX idx_risk_audit_timestamp ON risk_audit_log(timestamp);
CREATE INDEX idx_risk_audit_rule_id ON risk_audit_log(rule_id);

-- Kill switch log
CREATE TABLE kill_switch_log (
    id BIGSERIAL PRIMARY KEY,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    reason TEXT NOT NULL,
    triggered_by VARCHAR(50) NOT NULL,
    positions_at_trigger JSONB,
    orders_cancelled INTEGER,
    positions_closed INTEGER,
    close_completion_time TIMESTAMPTZ,
    total_pnl_at_close NUMERIC(12,2),
    incident_resolved BOOLEAN DEFAULT FALSE,
    resolution_notes TEXT
);

-- Session reports
CREATE TABLE session_reports (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_date DATE UNIQUE NOT NULL,
    total_trades INTEGER NOT NULL DEFAULT 0,
    winning_trades INTEGER NOT NULL DEFAULT 0,
    losing_trades INTEGER NOT NULL DEFAULT 0,
    gross_pnl NUMERIC(12,2) NOT NULL DEFAULT 0,
    total_brokerage NUMERIC(12,2) NOT NULL DEFAULT 0,
    net_pnl NUMERIC(12,2) NOT NULL DEFAULT 0,
    max_drawdown NUMERIC(12,2),
    win_rate NUMERIC(5,2),
    avg_win NUMERIC(12,2),
    avg_loss NUMERIC(12,2),
    setups_summary JSONB,
    risk_events JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_session_reports_date ON session_reports(session_date);

-- ===================
-- TIME-SERIES TABLES (TimescaleDB)
-- ===================

-- Tick data (hypertable)
CREATE TABLE tick_data (
    timestamp TIMESTAMPTZ NOT NULL,
    symbol VARCHAR(30) NOT NULL,
    ltp NUMERIC(12,2) NOT NULL,
    volume BIGINT,
    oi BIGINT,
    bid NUMERIC(12,2),
    ask NUMERIC(12,2),
    bid_qty INTEGER,
    ask_qty INTEGER
);

SELECT create_hypertable('tick_data', 'timestamp', chunk_time_interval => INTERVAL '1 day');
CREATE INDEX idx_tick_data_symbol ON tick_data(symbol, timestamp DESC);

-- VIX history
CREATE TABLE vix_history (
    timestamp TIMESTAMPTZ NOT NULL,
    vix_value NUMERIC(8,4) NOT NULL,
    change_1hr NUMERIC(8,4),
    change_1day NUMERIC(8,4)
);

SELECT create_hypertable('vix_history', 'timestamp', chunk_time_interval => INTERVAL '1 day');

-- Indicator snapshots
CREATE TABLE indicator_snapshots (
    timestamp TIMESTAMPTZ NOT NULL,
    instrument VARCHAR(20) NOT NULL,
    cpr_pivot NUMERIC(12,2),
    cpr_bc NUMERIC(12,2),
    cpr_tc NUMERIC(12,2),
    cpr_width NUMERIC(8,2),
    vwap NUMERIC(12,2),
    ema_20 NUMERIC(12,2),
    oi_max_pain INTEGER,
    oi_pcr NUMERIC(6,4),
    regime VARCHAR(30),
    regime_confidence NUMERIC(4,3)
);

SELECT create_hypertable('indicator_snapshots', 'timestamp', chunk_time_interval => INTERVAL '1 day');
CREATE INDEX idx_indicator_instrument ON indicator_snapshots(instrument, timestamp DESC);

-- Position history
CREATE TABLE position_history (
    timestamp TIMESTAMPTZ NOT NULL,
    trade_id UUID NOT NULL,
    symbol VARCHAR(50) NOT NULL,
    quantity INTEGER NOT NULL,
    avg_price NUMERIC(12,2) NOT NULL,
    ltp NUMERIC(12,2),
    pnl NUMERIC(12,2),
    delta NUMERIC(8,4),
    theta NUMERIC(8,4),
    vega NUMERIC(8,4),
    gamma NUMERIC(8,4)
);

SELECT create_hypertable('position_history', 'timestamp', chunk_time_interval => INTERVAL '1 day');
CREATE INDEX idx_position_trade_id ON position_history(trade_id, timestamp DESC);

-- ===================
-- CONFIGURATION TABLES
-- ===================

-- System configuration
CREATE TABLE system_config (
    key VARCHAR(100) PRIMARY KEY,
    value JSONB NOT NULL,
    description TEXT,
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Insert default configuration
INSERT INTO system_config (key, value, description) VALUES
    ('risk_max_per_trade_pct', '0.02', 'Maximum risk per trade as fraction of capital'),
    ('risk_daily_loss_pct', '0.03', 'Daily loss cap as fraction of capital'),
    ('risk_max_positions', '3', 'Maximum concurrent open positions'),
    ('vix_entry_guard', '20.0', 'VIX level above which new entries blocked'),
    ('vix_resume_level', '18.0', 'VIX level to resume entries'),
    ('sl_per_leg_pct', '{"min": 0.20, "max": 0.30}', 'Stop-loss percentage range per leg'),
    ('target_profit_pct', '{"iron_fly": 0.55, "cpr_pullback": 0.80, "3pm_scalp": 0.45}', 'Target profit percentages by setup'),
    ('paper_trade_mode', 'true', 'Paper trading mode flag');

-- Event calendar
CREATE TABLE event_calendar (
    id SERIAL PRIMARY KEY,
    event_date DATE NOT NULL,
    event_type VARCHAR(50) NOT NULL,
    event_name VARCHAR(200) NOT NULL,
    severity VARCHAR(20) NOT NULL, -- 'high', 'medium', 'low'
    description TEXT,
    pre_event_action TEXT,
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_event_calendar_date ON event_calendar(event_date);

-- Insert known events for 2025-2026
INSERT INTO event_calendar (event_date, event_type, event_name, severity, description) VALUES
    ('2025-06-06', 'RBI_MPC', 'RBI MPC Policy Meeting', 'high', 'Bi-monthly monetary policy review'),
    ('2025-08-08', 'RBI_MPC', 'RBI MPC Policy Meeting', 'high', 'Bi-monthly monetary policy review'),
    ('2025-10-10', 'RBI_MPC', 'RBI MPC Policy Meeting', 'high', 'Bi-monthly monetary policy review'),
    ('2025-12-05', 'RBI_MPC', 'RBI MPC Policy Meeting', 'high', 'Bi-monthly monetary policy review'),
    ('2026-02-01', 'BUDGET', 'Union Budget 2026-27', 'high', 'Annual budget presentation');

-- ===================
-- VIEWS
-- ===================

-- Daily P&L summary view
CREATE VIEW daily_pnl_summary AS
SELECT 
    session_date,
    COUNT(*) as total_trades,
    SUM(CASE WHEN net_pnl > 0 THEN 1 ELSE 0 END) as winners,
    SUM(CASE WHEN net_pnl < 0 THEN 1 ELSE 0 END) as losers,
    SUM(gross_pnl) as gross_pnl,
    SUM(brokerage) as total_brokerage,
    SUM(net_pnl) as net_pnl,
    ROUND(AVG(CASE WHEN net_pnl > 0 THEN net_pnl END), 2) as avg_win,
    ROUND(AVG(CASE WHEN net_pnl < 0 THEN net_pnl END), 2) as avg_loss
FROM trades
GROUP BY session_date
ORDER BY session_date DESC;

-- Setup performance view
CREATE VIEW setup_performance AS
SELECT 
    setup_type,
    COUNT(*) as total_trades,
    SUM(CASE WHEN net_pnl > 0 THEN 1 ELSE 0 END) as winners,
    ROUND(100.0 * SUM(CASE WHEN net_pnl > 0 THEN 1 ELSE 0 END) / COUNT(*), 2) as win_rate,
    SUM(net_pnl) as total_pnl,
    ROUND(AVG(net_pnl), 2) as avg_pnl
FROM trades
GROUP BY setup_type
ORDER BY total_pnl DESC;

-- Grant permissions
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO fno_user;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO fno_user;
