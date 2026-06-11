"""Configuration management for the FnO trading system"""
from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # Broker credentials
    zerodha_api_key: str = Field(..., description="Kite Connect API key")
    zerodha_api_secret: str = Field(..., description="Kite Connect API secret")
    zerodha_user_id: str = Field(..., description="Zerodha user ID")
    
    # LLM API
    anthropic_api_key: str = Field(..., description="Anthropic API key for Claude")
    
    # Database
    database_url: str = Field(
        default="postgresql://fno_user:fno_password@localhost:5432/fno_trading"
    )
    redis_url: str = Field(default="redis://localhost:6379")
    
    # Risk parameters
    risk_max_per_trade_pct: float = Field(
        default=0.02, 
        ge=0.01, 
        le=0.05,
        description="Maximum risk per trade (1-5%)"
    )
    risk_daily_loss_pct: float = Field(
        default=0.03,
        ge=0.01,
        le=0.10,
        description="Daily loss cap (1-10%)"
    )
    risk_max_positions: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Maximum concurrent positions"
    )
    vix_entry_guard: float = Field(
        default=20.0,
        description="VIX level above which new entries blocked"
    )
    vix_resume_level: float = Field(
        default=18.0,
        description="VIX level to resume entries"
    )
    
    # Capital allocation
    total_capital: float = Field(
        default=500000,
        description="Total capital in INR"
    )
    active_capital: float = Field(
        default=200000,
        description="Active trading capital (40% of total)"
    )
    
    # Telegram alerts
    telegram_bot_token: Optional[str] = Field(default=None)
    telegram_chat_id: Optional[str] = Field(default=None)
    
    # Trading mode
    paper_trade_mode: bool = Field(
        default=True,
        description="Paper trading mode (set False for live)"
    )
    
    # Market hours (IST)
    market_open_time: str = Field(default="09:15")
    market_close_time: str = Field(default="15:30")
    system_start_time: str = Field(default="09:00")
    system_shutdown_time: str = Field(default="16:15")
    square_off_time: str = Field(default="15:25")
    
    # Logging
    log_level: str = Field(default="INFO")
    log_format: str = Field(default="json")
    
    # News API
    news_api_key: Optional[str] = Field(default=None)
    
    # LLM settings
    llm_model: str = Field(default="claude-sonnet-4-20250514")
    llm_temperature: float = Field(default=0.0)
    llm_max_tokens: int = Field(default=2048)
    
    # Debate protocol settings
    debate_collection_window_ms: int = Field(
        default=3000,
        description="Time to wait for agent signals in ms"
    )
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()


settings = get_settings()


# Trading setup configurations
SETUP_CONFIG = {
    # ========== THETA DECAY STRATEGIES ==========
    "iron_fly": {
        "name": "Daily Expiry Iron Fly",
        "entry_window": ("09:45", "10:15"),
        "exit_time": "15:20",
        "target_profit_pct": 0.30,  # 1:1 RR with 30% SL
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": "range_bound_expiry",
        "min_confidence": 0.70,
        "instruments": ["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"],
        "hedge_width": 100,
    },
    "iron_condor": {
        "name": "Iron Condor",
        "entry_window": ("09:45", "10:30"),
        "exit_time": "15:20",
        "target_profit_pct": 0.30,  # 1:1 RR
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": "range_bound_expiry",
        "min_confidence": 0.65,
        "instruments": ["NIFTY", "BANKNIFTY"],
        "hedge_width": 150,
    },
    
    # ========== TREND FOLLOWING STRATEGIES ==========
    "cpr_pullback_long": {
        "name": "CPR Pullback Long",
        "entry_window": ("09:30", "13:00"),
        "exit_time": "14:30",
        "target_profit_pct": 0.30,  # 1:1 RR
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": "trending_up",
        "min_confidence": 0.72,
        "instruments": ["NIFTY", "BANKNIFTY", "FINNIFTY"],
    },
    "cpr_pullback_short": {
        "name": "CPR Pullback Short",
        "entry_window": ("09:30", "13:00"),
        "exit_time": "14:30",
        "target_profit_pct": 0.30,  # 1:1 RR
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": "trending_down",
        "min_confidence": 0.72,
        "instruments": ["NIFTY", "BANKNIFTY", "FINNIFTY"],
    },
    
    # ========== SCALPING STRATEGIES ==========
    "3pm_scalp": {
        "name": "3 PM Short-Covering Scalp",
        "entry_window": ("14:45", "15:05"),
        "exit_time": "15:25",
        "target_profit_pct": 0.30,  # 1:1 RR
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": None,
        "min_confidence": 0.60,
        "instruments": ["NIFTY", "BANKNIFTY"],
        "max_candles": 4,
    },
    
    # ========== EVENT STRATEGIES ==========
    "vega_crush_strangle": {
        "name": "Event-Day Vega Crush Strangle",
        "entry_window": ("event_settle", "15:00"),
        "exit_time": "15:20",
        "target_profit_pct": 0.25,  # 1:1 RR
        "sl_per_leg_pct": (0.25, 0.25),
        "regime_required": "event_day",
        "min_confidence": 0.80,
        "instruments": ["NIFTY", "BANKNIFTY"],
        "min_iv_rank": 70,
        "max_delta": 0.20,
    },
    "calendar_spread": {
        "name": "Calendar Spread",
        "entry_window": ("event_settle", "15:00"),
        "exit_time": "15:20",
        "target_profit_pct": 0.25,  # 1:1 RR
        "sl_per_leg_pct": (0.25, 0.25),
        "regime_required": "event_day",
        "min_confidence": 0.75,
        "instruments": ["NIFTY"],
    },
    
    # ========== EMA CROSSOVER STRATEGIES (Stockburner) ==========
    "ema_9_20_long": {
        "name": "9/20 EMA Crossover Long (Stockburner)",
        "entry_window": ("09:30", "14:30"),
        "exit_time": "15:15",
        "target_profit_pct": 0.30,  # 1:1 RR
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": "ema_bullish",
        "min_confidence": 0.70,
        "instruments": ["NIFTY", "BANKNIFTY"],
        "ema_fast": 9,
        "ema_slow": 20,
        "timeframe": "5min",
        "confirmation_candles": 2,
    },
    "ema_9_20_short": {
        "name": "9/20 EMA Crossover Short (Stockburner)",
        "entry_window": ("09:30", "14:30"),
        "exit_time": "15:15",
        "target_profit_pct": 0.30,  # 1:1 RR
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": "ema_bearish",
        "min_confidence": 0.70,
        "instruments": ["NIFTY", "BANKNIFTY"],
        "ema_fast": 9,
        "ema_slow": 20,
        "timeframe": "5min",
        "confirmation_candles": 2,
    },
    
    # ========== CHART PATTERN STRATEGIES ==========
    "double_bottom_long": {
        "name": "Double Bottom Breakout Long",
        "entry_window": ("09:30", "14:00"),
        "exit_time": "15:15",
        "target_profit_pct": 0.30,  # 1:1 RR
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": "pattern_double_bottom",
        "min_confidence": 0.70,
        "instruments": ["NIFTY", "BANKNIFTY"],
        "pattern_type": "double_bottom",
    },
    "double_top_short": {
        "name": "Double Top Breakdown Short",
        "entry_window": ("09:30", "14:00"),
        "exit_time": "15:15",
        "target_profit_pct": 0.30,  # 1:1 RR
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": "pattern_double_top",
        "min_confidence": 0.70,
        "instruments": ["NIFTY", "BANKNIFTY"],
        "pattern_type": "double_top",
    },
    "head_shoulders_short": {
        "name": "Head & Shoulders Breakdown",
        "entry_window": ("09:30", "14:00"),
        "exit_time": "15:15",
        "target_profit_pct": 0.30,  # 1:1 RR
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": "pattern_head_shoulders",
        "min_confidence": 0.75,
        "instruments": ["NIFTY", "BANKNIFTY"],
        "pattern_type": "head_shoulders",
    },
    "inv_head_shoulders_long": {
        "name": "Inverse Head & Shoulders Breakout",
        "entry_window": ("09:30", "14:00"),
        "exit_time": "15:15",
        "target_profit_pct": 0.30,  # 1:1 RR
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": "pattern_inv_head_shoulders",
        "min_confidence": 0.75,
        "instruments": ["NIFTY", "BANKNIFTY"],
        "pattern_type": "inverse_head_shoulders",
    },
    "triangle_breakout": {
        "name": "Triangle Breakout",
        "entry_window": ("09:30", "14:00"),
        "exit_time": "15:15",
        "target_profit_pct": 0.30,  # 1:1 RR
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": "pattern_triangle",
        "min_confidence": 0.70,
        "instruments": ["NIFTY", "BANKNIFTY"],
        "pattern_type": "triangle",
    },
    "flag_continuation": {
        "name": "Bull/Bear Flag Continuation",
        "entry_window": ("09:30", "14:00"),
        "exit_time": "15:15",
        "target_profit_pct": 0.30,  # 1:1 RR
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": "pattern_flag",
        "min_confidence": 0.70,
        "instruments": ["NIFTY", "BANKNIFTY"],
        "pattern_type": "flag",
    },
    
    # ========== MARKET STRUCTURE STRATEGIES ==========
    "break_of_structure_long": {
        "name": "Break of Structure Long (BOS)",
        "entry_window": ("09:30", "14:00"),
        "exit_time": "15:15",
        "target_profit_pct": 0.30,  # 1:1 RR
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": "structure_bullish_bos",
        "min_confidence": 0.72,
        "instruments": ["NIFTY", "BANKNIFTY"],
        "structure_type": "bullish_bos",
    },
    "break_of_structure_short": {
        "name": "Break of Structure Short (BOS)",
        "entry_window": ("09:30", "14:00"),
        "exit_time": "15:15",
        "target_profit_pct": 0.30,  # 1:1 RR
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": "structure_bearish_bos",
        "min_confidence": 0.72,
        "instruments": ["NIFTY", "BANKNIFTY"],
        "structure_type": "bearish_bos",
    },
    "order_block_long": {
        "name": "Bullish Order Block Entry",
        "entry_window": ("09:30", "14:00"),
        "exit_time": "15:15",
        "target_profit_pct": 0.30,  # 1:1 RR
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": "structure_bullish_ob",
        "min_confidence": 0.70,
        "instruments": ["NIFTY", "BANKNIFTY"],
        "structure_type": "bullish_order_block",
    },
    "order_block_short": {
        "name": "Bearish Order Block Entry",
        "entry_window": ("09:30", "14:00"),
        "exit_time": "15:15",
        "target_profit_pct": 0.30,  # 1:1 RR
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": "structure_bearish_ob",
        "min_confidence": 0.70,
        "instruments": ["NIFTY", "BANKNIFTY"],
        "structure_type": "bearish_order_block",
    },
    "fvg_long": {
        "name": "Fair Value Gap Long (FVG)",
        "entry_window": ("09:30", "14:00"),
        "exit_time": "15:15",
        "target_profit_pct": 0.30,  # 1:1 RR
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": "structure_bullish_fvg",
        "min_confidence": 0.68,
        "instruments": ["NIFTY", "BANKNIFTY"],
        "structure_type": "bullish_fvg",
    },
    "fvg_short": {
        "name": "Fair Value Gap Short (FVG)",
        "entry_window": ("09:30", "14:00"),
        "exit_time": "15:15",
        "target_profit_pct": 0.30,  # 1:1 RR
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": "structure_bearish_fvg",
        "min_confidence": 0.68,
        "instruments": ["NIFTY", "BANKNIFTY"],
        "structure_type": "bearish_fvg",
    },
    "support_bounce": {
        "name": "Support Level Bounce",
        "entry_window": ("09:30", "14:30"),
        "exit_time": "15:15",
        "target_profit_pct": 0.30,  # 1:1 RR
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": "structure_support",
        "min_confidence": 0.70,
        "instruments": ["NIFTY", "BANKNIFTY"],
        "structure_type": "support_bounce",
    },
    "resistance_rejection": {
        "name": "Resistance Level Rejection",
        "entry_window": ("09:30", "14:30"),
        "exit_time": "15:15",
        "target_profit_pct": 0.30,  # 1:1 RR
        "sl_per_leg_pct": (0.30, 0.30),
        "regime_required": "structure_resistance",
        "min_confidence": 0.70,
        "instruments": ["NIFTY", "BANKNIFTY"],
        "structure_type": "resistance_rejection",
    },
}

# Instrument lot sizes (dynamic - should be fetched from broker)
INSTRUMENT_LOT_SIZES = {
    "NIFTY": 50,
    "BANKNIFTY": 15,
    "FINNIFTY": 40,
    "MIDCPNIFTY": 75,
}

# Expiry schedule
EXPIRY_SCHEDULE = {
    "NIFTY": "monday",  # Weekly + Monthly last Thursday
    "FINNIFTY": "tuesday",
    "BANKNIFTY": "wednesday",  # Weekly Wed + Monthly Thu
    "MIDCPNIFTY": "monday",  # Monthly
}
