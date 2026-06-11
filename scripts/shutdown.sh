#!/bin/bash
# FnO Multi-Agent Trading System - Daily Shutdown Script
# Run this at 4:15 PM IST after market closes

set -e

echo "=========================================="
echo "FnO Trading System - Daily Shutdown"
echo "Date: $(date '+%Y-%m-%d')"
echo "Time: $(date '+%H:%M:%S IST')"
echo "=========================================="

# Navigate to project directory
cd "$(dirname "$0")/.."

# Load environment
source .env 2>/dev/null || true

# Step 1: Verify all positions are closed
echo -e "\n[Step 1] Verifying positions are closed..."
OPEN_POSITIONS=$(docker exec fno-postgres psql -U fno_user -d fno_trading -t -c "
SELECT COUNT(*) FROM trades 
WHERE session_date = CURRENT_DATE AND exit_time IS NULL;
" 2>/dev/null | tr -d ' ')

if [ "$OPEN_POSITIONS" != "0" ]; then
    echo "WARNING: $OPEN_POSITIONS open positions detected!"
    echo "Please verify all positions are closed before shutdown"
    read -p "Continue anyway? (y/n): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
else
    echo "✓ All positions are closed"
fi

# Step 2: Generate session report
echo -e "\n[Step 2] Generating session report..."
docker exec fno-postgres psql -U fno_user -d fno_trading -c "
SELECT 
    session_date,
    total_trades,
    winning_trades,
    losing_trades,
    ROUND(net_pnl::numeric, 2) as net_pnl,
    ROUND(win_rate::numeric, 1) as win_rate_pct
FROM session_reports 
WHERE session_date = CURRENT_DATE;
" 2>/dev/null || echo "Session report not available"

# Step 3: Archive logs
echo -e "\n[Step 3] Archiving logs..."
LOG_DIR="./logs/$(date '+%Y-%m-%d')"
mkdir -p "$LOG_DIR"

for container in fno-tick-ingestor fno-market-analyst fno-strategy-selector \
                 fno-greeks-engine fno-news-agent fno-risk-manager \
                 fno-orchestrator fno-execution-agent fno-trade-journal; do
    docker logs "$container" > "$LOG_DIR/${container}.log" 2>&1 || true
done

echo "✓ Logs archived to $LOG_DIR"

# Step 4: Backup database
echo -e "\n[Step 4] Backing up database..."
BACKUP_FILE="./backups/fno_trading_$(date '+%Y%m%d').sql"
mkdir -p ./backups
docker exec fno-postgres pg_dump -U fno_user fno_trading > "$BACKUP_FILE" 2>/dev/null || echo "Backup failed"

if [ -f "$BACKUP_FILE" ]; then
    gzip "$BACKUP_FILE" 2>/dev/null || true
    echo "✓ Database backed up to ${BACKUP_FILE}.gz"
fi

# Step 5: Stop containers (keep volumes)
echo -e "\n[Step 5] Stopping containers..."
docker compose stop

echo "✓ All containers stopped"

# Step 6: Send summary notification
if [ -n "$TELEGRAM_BOT_TOKEN" ] && [ -n "$TELEGRAM_CHAT_ID" ]; then
    SESSION_PNL=$(docker exec fno-postgres psql -U fno_user -d fno_trading -t -c "
    SELECT COALESCE(ROUND(net_pnl::numeric, 2), 0) FROM session_reports WHERE session_date = CURRENT_DATE;
    " 2>/dev/null | tr -d ' ' || echo "N/A")
    
    TRADES=$(docker exec fno-postgres psql -U fno_user -d fno_trading -t -c "
    SELECT COALESCE(total_trades, 0) FROM session_reports WHERE session_date = CURRENT_DATE;
    " 2>/dev/null | tr -d ' ' || echo "0")
    
    MESSAGE="📊 FnO Trading Session Complete%0ADate: $(date '+%Y-%m-%d')%0ANet P&L: ₹${SESSION_PNL}%0ATrades: ${TRADES}"
    curl -s "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/sendMessage?chat_id=${TELEGRAM_CHAT_ID}&text=${MESSAGE}" > /dev/null
    echo "Telegram summary sent"
fi

echo -e "\n=========================================="
echo "✓ Daily shutdown complete"
echo "=========================================="
