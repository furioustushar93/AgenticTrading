"""Pydantic schemas for all message types and data models"""
from pydantic import BaseModel, Field, field_validator
from datetime import datetime
from typing import Literal, Optional, List
from uuid import UUID, uuid4
from enum import Enum


# ===================
# ENUMS
# ===================

class MarketRegime(str, Enum):
    RANGE_BOUND_EXPIRY = "range_bound_expiry"
    TRENDING_UP = "trending_up"
    TRENDING_DOWN = "trending_down"
    EVENT_DAY = "event_day"
    CHOPPY = "choppy"
    # Stockburner's 9/20 EMA regimes
    EMA_BULLISH = "ema_bullish"
    EMA_BEARISH = "ema_bearish"
    # Chart Pattern regimes
    PATTERN_DOUBLE_BOTTOM = "pattern_double_bottom"
    PATTERN_DOUBLE_TOP = "pattern_double_top"
    PATTERN_HEAD_SHOULDERS = "pattern_head_shoulders"
    PATTERN_INV_HEAD_SHOULDERS = "pattern_inv_head_shoulders"
    PATTERN_TRIANGLE = "pattern_triangle"
    PATTERN_FLAG = "pattern_flag"
    # Market Structure regimes
    STRUCTURE_BULLISH_BOS = "structure_bullish_bos"
    STRUCTURE_BEARISH_BOS = "structure_bearish_bos"
    STRUCTURE_BULLISH_OB = "structure_bullish_ob"
    STRUCTURE_BEARISH_OB = "structure_bearish_ob"
    STRUCTURE_BULLISH_FVG = "structure_bullish_fvg"
    STRUCTURE_BEARISH_FVG = "structure_bearish_fvg"
    STRUCTURE_SUPPORT = "structure_support"
    STRUCTURE_RESISTANCE = "structure_resistance"


class SetupType(str, Enum):
    # Theta Decay
    IRON_FLY = "iron_fly"
    IRON_CONDOR = "iron_condor"
    # Trend Following
    CPR_PULLBACK_LONG = "cpr_pullback_long"
    CPR_PULLBACK_SHORT = "cpr_pullback_short"
    # Scalping
    THREE_PM_SCALP = "3pm_scalp"
    # Event
    VEGA_CRUSH_STRANGLE = "vega_crush_strangle"
    CALENDAR_SPREAD = "calendar_spread"
    # EMA Crossover (Stockburner)
    EMA_9_20_LONG = "ema_9_20_long"
    EMA_9_20_SHORT = "ema_9_20_short"
    # Chart Patterns
    DOUBLE_BOTTOM_LONG = "double_bottom_long"
    DOUBLE_TOP_SHORT = "double_top_short"
    HEAD_SHOULDERS_SHORT = "head_shoulders_short"
    INV_HEAD_SHOULDERS_LONG = "inv_head_shoulders_long"
    TRIANGLE_BREAKOUT = "triangle_breakout"
    FLAG_CONTINUATION = "flag_continuation"
    # Market Structure
    BREAK_OF_STRUCTURE_LONG = "break_of_structure_long"
    BREAK_OF_STRUCTURE_SHORT = "break_of_structure_short"
    ORDER_BLOCK_LONG = "order_block_long"
    ORDER_BLOCK_SHORT = "order_block_short"
    FVG_LONG = "fvg_long"
    FVG_SHORT = "fvg_short"
    SUPPORT_BOUNCE = "support_bounce"
    RESISTANCE_REJECTION = "resistance_rejection"
    # No trade
    NO_TRADE = "no_trade"


class Instrument(str, Enum):
    NIFTY = "NIFTY"
    BANKNIFTY = "BANKNIFTY"
    FINNIFTY = "FINNIFTY"
    MIDCPNIFTY = "MIDCPNIFTY"


class ExpiryType(str, Enum):
    CURRENT_WEEK = "current_week"
    NEXT_WEEK = "next_week"


class OptionType(str, Enum):
    CE = "CE"
    PE = "PE"


class OrderAction(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class RiskRuleId(str, Enum):
    R01_MAX_RISK_PER_TRADE = "R-01"
    R02_DAILY_LOSS_CAP = "R-02"
    R03_NO_OVERNIGHT_CARRY = "R-03"
    R04_NO_NAKED_SHORTS = "R-04"
    R05_VIX_GUARD = "R-05"
    R06_SINGLE_LEG_SL = "R-06"
    R07_MAX_POSITIONS = "R-07"
    R08_NO_REVENGE_TRADING = "R-08"
    R09_POSITION_SIZE = "R-09"
    R10_AUDIT_LOG = "R-10"


class MessageType(str, Enum):
    TICK_UPDATE = "TICK_UPDATE"
    OI_SNAPSHOT = "OI_SNAPSHOT"
    VIX_UPDATE = "VIX_UPDATE"
    REGIME_SIGNAL = "REGIME_SIGNAL"
    INDICATOR_UPDATE = "INDICATOR_UPDATE"
    SETUP_RECOMMENDATION = "SETUP_RECOMMENDATION"
    GREEKS_UPDATE = "GREEKS_UPDATE"
    RISK_APPROVED = "RISK_APPROVED"
    RISK_REJECTED = "RISK_REJECTED"
    EVENT_FLAG = "EVENT_FLAG"
    NEWS_SIGNAL = "NEWS_SIGNAL"
    EXECUTION_ORDER = "EXECUTION_ORDER"
    KILL_SWITCH = "KILL_SWITCH"
    ORDER_PLACED = "ORDER_PLACED"
    ORDER_FILLED = "ORDER_FILLED"
    ORDER_REJECTED = "ORDER_REJECTED"
    POSITION_UPDATE = "POSITION_UPDATE"
    JOURNAL_ENTRY = "JOURNAL_ENTRY"
    SESSION_REPORT = "SESSION_REPORT"
    DEBATE_LOG = "DEBATE_LOG"
    ROLL_SIGNAL = "ROLL_SIGNAL"
    ADJUST_SIGNAL = "ADJUST_SIGNAL"
    # Pattern & Structure Analysis
    PATTERN_SIGNAL = "PATTERN_SIGNAL"
    STRUCTURE_SIGNAL = "STRUCTURE_SIGNAL"


# ===================
# BASE MESSAGE
# ===================

class AgentMessage(BaseModel):
    """Base message envelope for all inter-agent communication"""
    msg_id: UUID = Field(default_factory=uuid4)
    msg_type: MessageType
    from_agent: str
    to: str = "broadcast"
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    version: str = "1.0"
    requires_ack: bool = False
    correlation_id: Optional[UUID] = None
    payload: dict = Field(default_factory=dict)


# ===================
# MARKET DATA MESSAGES
# ===================

class TickUpdate(BaseModel):
    """Real-time tick data"""
    symbol: str
    ltp: float = Field(description="Last traded price")
    volume: Optional[int] = None
    oi: Optional[int] = Field(default=None, description="Open interest")
    bid: Optional[float] = None
    ask: Optional[float] = None
    bid_qty: Optional[int] = None
    ask_qty: Optional[int] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class OISnapshot(BaseModel):
    """Option chain OI data"""
    symbol: str
    expiry: str
    strike: int
    ce_oi: int
    pe_oi: int
    ce_ltp: float
    pe_ltp: float
    ce_iv: Optional[float] = None
    pe_iv: Optional[float] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class VIXUpdate(BaseModel):
    """India VIX update"""
    vix_value: float
    change_1hr: Optional[float] = None
    change_1day: Optional[float] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ===================
# INDICATOR MESSAGES
# ===================

class CPRIndicator(BaseModel):
    """Central Pivot Range indicator"""
    pivot: float
    bc: float = Field(description="Bottom Central")
    tc: float = Field(description="Top Central")
    width_pts: float
    prev_high: float
    prev_low: float
    prev_close: float


class IndicatorUpdate(BaseModel):
    """Technical indicators snapshot"""
    instrument: Instrument
    cpr: CPRIndicator
    vwap: float
    ema_20: float
    oi_max_pain: int
    oi_pcr: float = Field(description="Put-Call Ratio")
    price_vs_vwap: Literal["above", "below", "at"]
    vwap_slope: float = Field(description="VWAP slope direction")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    # Stockburner 9/20 EMA Strategy fields
    ema_9: Optional[float] = Field(default=None, description="9 EMA for Stockburner strategy")
    ema_20_stockburner: Optional[float] = Field(default=None, description="20 EMA for Stockburner strategy")
    ema_crossover_signal: Optional[str] = Field(
        default=None, 
        description="EMA crossover signal: bullish, bearish, bullish_confirmed, bearish_confirmed"
    )


# ===================
# REGIME SIGNAL
# ===================

class RegimeSignal(BaseModel):
    """Market regime classification from Market Analyst Agent"""
    regime: MarketRegime
    confidence: float = Field(ge=0.0, le=1.0)
    cpr_width_pts: float
    vix: float
    oi_max_pain: int
    price_vs_vwap: Literal["above", "below", "at"]
    reasoning: str = Field(max_length=500)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    @field_validator('confidence')
    @classmethod
    def validate_confidence(cls, v):
        return round(v, 3)


# ===================
# CHART PATTERN SIGNALS
# ===================

class ChartPatternType(str, Enum):
    """Types of chart patterns detected"""
    DOUBLE_BOTTOM = "double_bottom"
    DOUBLE_TOP = "double_top"
    HEAD_SHOULDERS = "head_shoulders"
    INVERSE_HEAD_SHOULDERS = "inverse_head_shoulders"
    ASCENDING_TRIANGLE = "ascending_triangle"
    DESCENDING_TRIANGLE = "descending_triangle"
    SYMMETRICAL_TRIANGLE = "symmetrical_triangle"
    BULL_FLAG = "bull_flag"
    BEAR_FLAG = "bear_flag"
    BULL_PENNANT = "bull_pennant"
    BEAR_PENNANT = "bear_pennant"
    WEDGE_UP = "wedge_up"
    WEDGE_DOWN = "wedge_down"
    CUP_AND_HANDLE = "cup_and_handle"
    ROUNDING_BOTTOM = "rounding_bottom"


class PatternSignal(BaseModel):
    """Chart pattern detection signal from Pattern Recognition Agent"""
    pattern_type: ChartPatternType
    instrument: Instrument
    confidence: float = Field(ge=0.0, le=1.0)
    direction: Literal["bullish", "bearish"]
    entry_price: float
    target_price: float
    stop_loss: float
    neckline: Optional[float] = Field(default=None, description="Neckline for H&S patterns")
    pattern_height: float = Field(description="Height of pattern in points")
    breakout_confirmed: bool = Field(default=False)
    formation_start: datetime
    formation_end: datetime
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    reasoning: str = Field(max_length=500)


# ===================
# MARKET STRUCTURE SIGNALS
# ===================

class StructureType(str, Enum):
    """Types of market structure"""
    HIGHER_HIGH = "higher_high"
    HIGHER_LOW = "higher_low"
    LOWER_HIGH = "lower_high"
    LOWER_LOW = "lower_low"
    BREAK_OF_STRUCTURE = "break_of_structure"
    CHANGE_OF_CHARACTER = "change_of_character"
    ORDER_BLOCK = "order_block"
    FAIR_VALUE_GAP = "fair_value_gap"
    LIQUIDITY_SWEEP = "liquidity_sweep"
    SUPPORT_LEVEL = "support_level"
    RESISTANCE_LEVEL = "resistance_level"
    SUPPLY_ZONE = "supply_zone"
    DEMAND_ZONE = "demand_zone"


class SwingPoint(BaseModel):
    """Swing high/low point"""
    price: float
    timestamp: datetime
    is_high: bool
    strength: int = Field(ge=1, le=5, description="Strength of swing point 1-5")


class OrderBlock(BaseModel):
    """Order block zone"""
    top: float
    bottom: float
    is_bullish: bool
    formation_time: datetime
    mitigated: bool = False
    strength: float = Field(ge=0.0, le=1.0)


class FairValueGap(BaseModel):
    """Fair value gap (imbalance)"""
    top: float
    bottom: float
    is_bullish: bool
    formation_time: datetime
    filled_pct: float = Field(ge=0.0, le=100.0, default=0.0)


class StructureSignal(BaseModel):
    """Market structure signal from Market Structure Agent"""
    structure_type: StructureType
    instrument: Instrument
    direction: Literal["bullish", "bearish", "neutral"]
    confidence: float = Field(ge=0.0, le=1.0)
    current_price: float
    
    # Structure levels
    swing_highs: List[SwingPoint] = Field(default_factory=list)
    swing_lows: List[SwingPoint] = Field(default_factory=list)
    
    # Key levels
    nearest_support: Optional[float] = None
    nearest_resistance: Optional[float] = None
    
    # Order flow concepts
    order_blocks: List[OrderBlock] = Field(default_factory=list)
    fair_value_gaps: List[FairValueGap] = Field(default_factory=list)
    
    # Trade setup
    entry_zone: Optional[tuple] = Field(default=None, description="(lower, upper) entry zone")
    stop_loss: Optional[float] = None
    target: Optional[float] = None
    
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    reasoning: str = Field(max_length=500)


# ===================
# STRATEGY RECOMMENDATION
# ===================

class SuggestedStrikes(BaseModel):
    """Strike prices for option legs"""
    sell_call: Optional[int] = None
    sell_put: Optional[int] = None
    buy_call: Optional[int] = None
    buy_put: Optional[int] = None


class SetupRecommendation(BaseModel):
    """Trading setup recommendation from Strategy Selector Agent"""
    setup: SetupType
    confidence: float = Field(ge=0.0, le=1.0)
    instrument: Instrument
    expiry: ExpiryType
    suggested_strikes: SuggestedStrikes
    reasoning: str = Field(max_length=500)
    entry_time_window: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ===================
# GREEKS
# ===================

class GreeksUpdate(BaseModel):
    """Option Greeks from Greeks Engine Agent"""
    trade_id: Optional[UUID] = None
    instrument: Instrument
    delta: float = Field(description="Net position delta")
    theta: float = Field(description="Daily time decay in INR")
    vega: float = Field(description="Sensitivity to 1% IV change")
    gamma: float = Field(description="Rate of delta change")
    iv_rank: float = Field(ge=0, le=100, description="IV percentile")
    net_pnl: float = Field(default=0.0)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    # Thresholds for alerts
    delta_warning: bool = Field(default=False)
    theta_warning: bool = Field(default=False)
    vega_warning: bool = Field(default=False)
    gamma_warning: bool = Field(default=False)


class AdjustSignal(BaseModel):
    """Signal to adjust position"""
    trade_id: UUID
    reason: str
    current_delta: float
    target_delta: float
    suggested_action: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ===================
# NEWS & EVENTS
# ===================

class EventFlag(BaseModel):
    """Event day flag from News Agent"""
    event_type: str  # RBI_MPC, BUDGET, ELECTION, EXPIRY
    event_name: str
    severity: Literal["high", "medium", "low"]
    event_date: str
    description: Optional[str] = None
    pre_event_action: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class NewsSignal(BaseModel):
    """Breaking news signal"""
    headline: str
    source: str
    sentiment: Literal["positive", "negative", "neutral"]
    relevance_score: float = Field(ge=0.0, le=1.0)
    keywords: List[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ===================
# RISK DECISIONS
# ===================

class RiskApproved(BaseModel):
    """Risk approval from Risk Manager Agent"""
    trade_id: UUID
    approved: bool = True
    lots: int
    max_loss: float
    capital_at_risk_pct: float
    reasoning: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class RiskRejected(BaseModel):
    """Risk rejection from Risk Manager Agent"""
    trade_id: UUID
    rejected: bool = True
    rule_violated: RiskRuleId
    reason: str
    current_value: Optional[float] = None
    threshold: Optional[float] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class KillSwitch(BaseModel):
    """Kill switch activation"""
    reason: str
    triggered_by: str
    rule_violated: Optional[RiskRuleId] = None
    daily_pnl: Optional[float] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ===================
# EXECUTION
# ===================

class OrderLeg(BaseModel):
    """Single leg of a multi-leg order"""
    leg_id: int
    action: OrderAction
    symbol: str
    strike: int
    option_type: OptionType
    expiry: str
    lots: int
    order_type: Literal["MARKET", "LIMIT", "SL-M"] = "LIMIT"
    limit_price: Optional[float] = None
    trigger_price: Optional[float] = None


class ExecutionOrder(BaseModel):
    """Execution order from Orchestrator to Execution Agent"""
    trade_id: UUID = Field(default_factory=uuid4)
    setup: SetupType
    instrument: Instrument
    legs: List[OrderLeg]
    entry_time_window: str
    sl_per_leg_pct: float
    target_profit_pct: float
    debate_summary: str
    risk_approval_id: UUID
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class OrderPlaced(BaseModel):
    """Order placement confirmation"""
    trade_id: UUID
    leg_id: int
    broker_order_id: str
    status: Literal["pending", "open", "complete", "cancelled", "rejected"]
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class OrderFilled(BaseModel):
    """Order fill confirmation"""
    trade_id: UUID
    leg_id: int
    broker_order_id: str
    fill_price: float
    fill_quantity: int
    fill_timestamp: datetime
    slippage_pts: float = 0.0


class PositionUpdate(BaseModel):
    """Current position state"""
    trade_id: Optional[UUID] = None
    positions: List[dict] = Field(default_factory=list)
    total_pnl: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ===================
# JOURNAL & REPORTS
# ===================

class JournalEntry(BaseModel):
    """Trade journal entry"""
    trade_id: UUID
    session_date: str
    setup_type: SetupType
    instrument: Instrument
    regime_at_entry: MarketRegime
    legs: List[dict]
    entry_time: datetime
    exit_time: Optional[datetime] = None
    entry_greeks: Optional[dict] = None
    exit_greeks: Optional[dict] = None
    gross_pnl: float = 0.0
    brokerage: float = 0.0
    net_pnl: float = 0.0
    slippage_pts: float = 0.0
    exit_reason: Optional[str] = None


class SessionReport(BaseModel):
    """End of day session report"""
    session_date: str
    total_trades: int
    winning_trades: int
    losing_trades: int
    gross_pnl: float
    total_brokerage: float
    net_pnl: float
    max_drawdown: float
    win_rate: float
    avg_win: Optional[float] = None
    avg_loss: Optional[float] = None
    setups_summary: dict = Field(default_factory=dict)
    risk_events: List[dict] = Field(default_factory=list)


class DebateLog(BaseModel):
    """Multi-agent debate record"""
    debate_id: UUID = Field(default_factory=uuid4)
    trigger_type: str
    market_analyst_signal: Optional[dict] = None
    strategy_selector_signal: Optional[dict] = None
    greeks_engine_signal: Optional[dict] = None
    news_agent_signal: Optional[dict] = None
    risk_manager_decision: Optional[dict] = None
    orchestrator_decision: dict
    final_outcome: Literal["execute", "no_trade", "rejected"]
    reasoning: str
    execution_order_id: Optional[UUID] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ===================
# STREAM KEYS MAPPING
# ===================

STREAM_KEYS = {
    MessageType.TICK_UPDATE: "stream:ticks",
    MessageType.OI_SNAPSHOT: "stream:oi",
    MessageType.VIX_UPDATE: "stream:vix",
    MessageType.REGIME_SIGNAL: "stream:regime",
    MessageType.INDICATOR_UPDATE: "stream:indicators",
    MessageType.SETUP_RECOMMENDATION: "stream:setup",
    MessageType.GREEKS_UPDATE: "stream:greeks",
    MessageType.RISK_APPROVED: "stream:risk",
    MessageType.RISK_REJECTED: "stream:risk",
    MessageType.EVENT_FLAG: "stream:events",
    MessageType.NEWS_SIGNAL: "stream:news",
    MessageType.EXECUTION_ORDER: "stream:orders",
    MessageType.KILL_SWITCH: "stream:kill",
    MessageType.ORDER_PLACED: "stream:order_status",
    MessageType.ORDER_FILLED: "stream:fills",
    MessageType.ORDER_REJECTED: "stream:order_status",
    MessageType.POSITION_UPDATE: "stream:positions",
    MessageType.JOURNAL_ENTRY: "stream:journal",
    MessageType.SESSION_REPORT: "stream:reports",
    MessageType.DEBATE_LOG: "stream:debate",
    MessageType.ROLL_SIGNAL: "stream:adjustments",
    MessageType.ADJUST_SIGNAL: "stream:adjustments",
}
