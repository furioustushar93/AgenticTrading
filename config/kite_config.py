"""
Zerodha Kite Connect Configuration

Setup Instructions:
1. Subscribe to Kite Connect API at https://developers.kite.trade/
2. Create an app to get API Key and API Secret
3. Fill in credentials below
4. Run kite_auth.py daily to generate access token
"""

import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class KiteConfig:
    """Kite Connect API Configuration"""
    
    # Get these from https://developers.kite.trade/
    api_key: str = os.getenv("KITE_API_KEY", "5ez5dl2gxcbuskpm")
    api_secret: str = os.getenv("KITE_API_SECRET", "q5x31vfahmdbombl7fuc293uxlnrpyba")
    
    # Generated daily via login flow
    access_token: Optional[str] = os.getenv("KITE_ACCESS_TOKEN", None)
    
    # Redirect URL for OAuth (must match app settings)
    redirect_url: str = "http://127.0.0.1:5000/callback"
    
    # Instrument tokens for common indices
    INSTRUMENT_TOKENS = {
        "NIFTY": 256265,
        "BANKNIFTY": 260105,
        "NIFTY_FUT": 0,  # Updated dynamically
        "BANKNIFTY_FUT": 0,  # Updated dynamically
        "INDIA_VIX": 264969,
    }
    
    # Lot sizes
    LOT_SIZES = {
        "NIFTY": 50,  # Changed from 75 to 50 as of April 2024
        "BANKNIFTY": 15,  # Changed from 25 to 15
        "FINNIFTY": 25,
    }


# Create default config instance
kite_config = KiteConfig()
