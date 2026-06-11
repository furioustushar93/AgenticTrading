#!/bin/bash
# FnO Multi-Agent Trading System - Health Check Script
# Run this before market open to verify all systems are operational

set -e

echo "=========================================="
echo "FnO Trading System Health Check"
echo "Time: $(date '+%Y-%m-%d %H:%M:%S IST')"
echo "=========================================="

# Color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check Docker daemon
echo -e "\n[1/6] Checking Docker daemon..."
if docker info > /dev/null 2>&1; then
    echo -e "${GREEN}✓ Docker daemon is running${NC}"
else
    echo -e "${RED}✗ Docker daemon is not running${NC}"
    exit 1
fi

# Check all containers are running
echo -e "\n[2/6] Checking container status..."
CONTAINERS=(
    "fno-redis"
    "fno-postgres"
    "fno-tick-ingestor"
    "fno-market-analyst"
    "fno-strategy-selector"
    "fno-greeks-engine"
    "fno-news-agent"
    "fno-risk-manager"
    "fno-orchestrator"
    "fno-execution-agent"
    "fno-trade-journal"
)

ALL_HEALTHY=true
for container in "${CONTAINERS[@]}"; do
    STATUS=$(docker inspect -f '{{.State.Status}}' "$container" 2>/dev/null || echo "not found")
    HEALTH=$(docker inspect -f '{{.State.Health.Status}}' "$container" 2>/dev/null || echo "no healthcheck")
    
    if [ "$STATUS" == "running" ]; then
        echo -e "${GREEN}✓ $container: running${NC}"
    else
        echo -e "${RED}✗ $container: $STATUS${NC}"
        ALL_HEALTHY=false
    fi
done

# Check Redis connectivity
echo -e "\n[3/6] Checking Redis connectivity..."
if docker exec fno-redis redis-cli ping > /dev/null 2>&1; then
    STREAM_COUNT=$(docker exec fno-redis redis-cli keys "stream:*" | wc -l)
    echo -e "${GREEN}✓ Redis is responding (${STREAM_COUNT} streams active)${NC}"
else
    echo -e "${RED}✗ Redis is not responding${NC}"
    ALL_HEALTHY=false
fi

# Check PostgreSQL connectivity
echo -e "\n[4/6] Checking PostgreSQL connectivity..."
if docker exec fno-postgres pg_isready -U fno_user -d fno_trading > /dev/null 2>&1; then
    TABLE_COUNT=$(docker exec fno-postgres psql -U fno_user -d fno_trading -t -c "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema = 'public'" 2>/dev/null | tr -d ' ')
    echo -e "${GREEN}✓ PostgreSQL is responding (${TABLE_COUNT} tables)${NC}"
else
    echo -e "${RED}✗ PostgreSQL is not responding${NC}"
    ALL_HEALTHY=false
fi

# Check environment variables
echo -e "\n[5/6] Checking environment configuration..."
if [ -f .env ]; then
    source .env
    
    if [ -z "$ZERODHA_API_KEY" ]; then
        echo -e "${YELLOW}⚠ ZERODHA_API_KEY is not set${NC}"
    else
        echo -e "${GREEN}✓ ZERODHA_API_KEY is configured${NC}"
    fi
    
    if [ -z "$ANTHROPIC_API_KEY" ]; then
        echo -e "${YELLOW}⚠ ANTHROPIC_API_KEY is not set${NC}"
    else
        echo -e "${GREEN}✓ ANTHROPIC_API_KEY is configured${NC}"
    fi
    
    if [ "$PAPER_TRADE_MODE" == "true" ]; then
        echo -e "${YELLOW}⚠ Running in PAPER TRADE mode${NC}"
    else
        echo -e "${RED}! Running in LIVE TRADE mode${NC}"
    fi
else
    echo -e "${RED}✗ .env file not found${NC}"
    ALL_HEALTHY=false
fi

# Check disk space
echo -e "\n[6/6] Checking system resources..."
DISK_USAGE=$(df -h . | awk 'NR==2 {print $5}' | tr -d '%')
if [ "$DISK_USAGE" -lt 80 ]; then
    echo -e "${GREEN}✓ Disk usage: ${DISK_USAGE}%${NC}"
else
    echo -e "${YELLOW}⚠ Disk usage high: ${DISK_USAGE}%${NC}"
fi

MEMORY_USAGE=$(free -m | awk 'NR==2 {printf "%.0f", $3*100/$2}')
if [ "$MEMORY_USAGE" -lt 80 ]; then
    echo -e "${GREEN}✓ Memory usage: ${MEMORY_USAGE}%${NC}"
else
    echo -e "${YELLOW}⚠ Memory usage high: ${MEMORY_USAGE}%${NC}"
fi

# Summary
echo -e "\n=========================================="
if [ "$ALL_HEALTHY" = true ]; then
    echo -e "${GREEN}All systems are operational${NC}"
    echo -e "System is ready for trading"
    exit 0
else
    echo -e "${RED}Some systems are not healthy${NC}"
    echo -e "Please resolve issues before trading"
    exit 1
fi
