#!/bin/bash
# FnO Multi-Agent Trading System - Daily Startup Script
# Run this at 9:00 AM IST before market opens

set -e

echo "=========================================="
echo "FnO Trading System - Daily Startup"
echo "Date: $(date '+%Y-%m-%d')"
echo "Time: $(date '+%H:%M:%S IST')"
echo "=========================================="

# Navigate to project directory
cd "$(dirname "$0")/.."

# Step 1: Run health check
echo -e "\n[Step 1] Running health check..."
if ./scripts/health_check.sh; then
    echo "Health check passed"
else
    echo "Health check failed - aborting startup"
    exit 1
fi

# Step 2: Verify broker login (manual step - just remind)
echo -e "\n[Step 2] Broker Login Verification"
echo "Please ensure Zerodha API token is valid:"
echo "1. Login to Zerodha Kite web"
echo "2. Generate access token"
echo "3. Update .env file if needed"
read -p "Press Enter when broker login is verified..."

# Step 3: Check market data feed
echo -e "\n[Step 3] Verifying market data feed..."
docker logs fno-tick-ingestor --tail 10 2>/dev/null || echo "Tick ingestor not running"

# Step 4: Verify pre-market indicators
echo -e "\n[Step 4] Checking pre-market CPR calculation..."
docker logs fno-market-analyst --tail 10 2>/dev/null || echo "Market analyst not running"

# Step 5: Check risk state
echo -e "\n[Step 5] Verifying risk manager state..."
# Query PostgreSQL for yesterday's P&L and any carry-over state
docker exec fno-postgres psql -U fno_user -d fno_trading -c "
SELECT 
    COALESCE(SUM(net_pnl), 0) as yesterday_pnl,
    COUNT(*) as yesterday_trades
FROM trades 
WHERE session_date = CURRENT_DATE - 1;
" 2>/dev/null || echo "Unable to query database"

# Step 6: Check event calendar
echo -e "\n[Step 6] Checking today's events..."
docker exec fno-postgres psql -U fno_user -d fno_trading -c "
SELECT event_type, event_name, severity 
FROM event_calendar 
WHERE event_date = CURRENT_DATE AND is_active = true;
" 2>/dev/null || echo "No events scheduled"

# Step 7: Final confirmation
echo -e "\n=========================================="
echo "Pre-market checks complete"
echo ""
echo "Trading Mode: ${PAPER_TRADE_MODE:-true}"
echo ""
echo "Ready to start trading at 9:15 AM IST"
echo "=========================================="

# Send Telegram alert
if [ -n "$TELEGRAM_BOT_TOKEN" ] && [ -n "$TELEGRAM_CHAT_ID" ]; then
    MESSAGE="🟢 FnO Trading System Started%0ADate: $(date '+%Y-%m-%d')%0AMode: ${PAPER_TRADE_MODE:-Paper}"
    curl -s "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/sendMessage?chat_id=${TELEGRAM_CHAT_ID}&text=${MESSAGE}" > /dev/null
    echo "Telegram notification sent"
fi

echo -e "\n✓ System startup complete"
