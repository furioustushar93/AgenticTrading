#!/usr/bin/env python3
"""
FnO Multi-Agent Trading System - Admin CLI

Administrative commands for system management:
- kill: Trigger kill switch
- status: View system status
- positions: List open positions
- reset: Reset session lock
"""
import argparse
import asyncio
import json
import sys
from datetime import datetime
from uuid import uuid4

import redis.asyncio as redis


async def trigger_kill_switch(reason: str, redis_url: str = "redis://localhost:6379"):
    """Trigger the kill switch"""
    r = redis.from_url(redis_url, decode_responses=True)
    
    kill_message = {
        "data": json.dumps({
            "msg_id": str(uuid4()),
            "msg_type": "KILL_SWITCH",
            "from_agent": "admin_cli",
            "to": "broadcast",
            "timestamp": datetime.utcnow().isoformat(),
            "version": "1.0",
            "requires_ack": True,
            "payload": {
                "reason": reason,
                "triggered_by": "admin_cli",
                "timestamp": datetime.utcnow().isoformat(),
            }
        })
    }
    
    await r.xadd("stream:kill", kill_message)
    print(f"⚠️  KILL SWITCH TRIGGERED")
    print(f"Reason: {reason}")
    print(f"Time: {datetime.now().isoformat()}")
    
    await r.close()


async def get_status(redis_url: str = "redis://localhost:6379"):
    """Get system status"""
    r = redis.from_url(redis_url, decode_responses=True)
    
    print("=" * 50)
    print("FnO Trading System Status")
    print("=" * 50)
    
    # Check streams
    streams = await r.keys("stream:*")
    print(f"\nActive Streams: {len(streams)}")
    for stream in sorted(streams):
        length = await r.xlen(stream)
        print(f"  {stream}: {length} messages")
        
    # Get latest regime
    regime_msgs = await r.xrevrange("stream:regime", count=1)
    if regime_msgs:
        msg_id, data = regime_msgs[0]
        payload = json.loads(data.get("data", "{}"))
        regime_data = payload.get("payload", {})
        print(f"\nLatest Regime:")
        print(f"  Regime: {regime_data.get('regime', 'N/A')}")
        print(f"  Confidence: {regime_data.get('confidence', 'N/A')}")
        print(f"  VIX: {regime_data.get('vix', 'N/A')}")
        
    # Get latest VIX
    vix_msgs = await r.xrevrange("stream:vix", count=1)
    if vix_msgs:
        msg_id, data = vix_msgs[0]
        payload = json.loads(data.get("data", "{}"))
        vix_data = payload.get("payload", {})
        print(f"\nCurrent VIX: {vix_data.get('vix_value', 'N/A')}")
        
    # Check for kill switch
    kill_msgs = await r.xrevrange("stream:kill", count=1)
    if kill_msgs:
        msg_id, data = kill_msgs[0]
        payload = json.loads(data.get("data", "{}"))
        kill_data = payload.get("payload", {})
        print(f"\n⚠️  Last Kill Switch:")
        print(f"  Reason: {kill_data.get('reason', 'N/A')}")
        print(f"  Time: {kill_data.get('timestamp', 'N/A')}")
        
    await r.close()


async def list_positions(redis_url: str = "redis://localhost:6379"):
    """List open positions"""
    r = redis.from_url(redis_url, decode_responses=True)
    
    print("=" * 50)
    print("Open Positions")
    print("=" * 50)
    
    # Get latest position updates
    position_msgs = await r.xrevrange("stream:positions", count=10)
    
    seen_trades = set()
    for msg_id, data in position_msgs:
        payload = json.loads(data.get("data", "{}"))
        pos_data = payload.get("payload", {})
        trade_id = pos_data.get("trade_id")
        
        if trade_id and trade_id not in seen_trades:
            seen_trades.add(trade_id)
            positions = pos_data.get("positions", [])
            
            if positions:
                print(f"\nTrade: {trade_id[:8]}...")
                print(f"  P&L: ₹{pos_data.get('total_pnl', 0):.2f}")
                for leg in positions:
                    print(f"  - {leg}")
                    
    if not seen_trades:
        print("\nNo open positions")
        
    await r.close()


async def reset_session(redis_url: str = "redis://localhost:6379"):
    """Reset session lock (use with caution)"""
    r = redis.from_url(redis_url, decode_responses=True)
    
    print("⚠️  WARNING: This will reset the session lock")
    confirm = input("Type 'RESET' to confirm: ")
    
    if confirm != "RESET":
        print("Aborted")
        return
        
    # Publish reset message
    reset_message = {
        "data": json.dumps({
            "msg_id": str(uuid4()),
            "msg_type": "SESSION_RESET",
            "from_agent": "admin_cli",
            "timestamp": datetime.utcnow().isoformat(),
            "payload": {
                "reset_by": "admin_cli",
                "timestamp": datetime.utcnow().isoformat(),
            }
        })
    }
    
    await r.xadd("stream:admin", reset_message)
    print("✓ Session reset command sent")
    
    await r.close()


def main():
    parser = argparse.ArgumentParser(
        description="FnO Trading System Admin CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Kill command
    kill_parser = subparsers.add_parser("kill", help="Trigger kill switch")
    kill_parser.add_argument(
        "--reason",
        required=True,
        help="Reason for triggering kill switch",
    )
    
    # Status command
    subparsers.add_parser("status", help="View system status")
    
    # Positions command
    subparsers.add_parser("positions", help="List open positions")
    
    # Reset command
    subparsers.add_parser("reset", help="Reset session lock")
    
    args = parser.parse_args()
    
    if args.command == "kill":
        asyncio.run(trigger_kill_switch(args.reason))
    elif args.command == "status":
        asyncio.run(get_status())
    elif args.command == "positions":
        asyncio.run(list_positions())
    elif args.command == "reset":
        asyncio.run(reset_session())
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
