"""
Agent Orchestrator for Multi-Agent Trading System

Coordinates communication between all specialist agents:
- Market Analyst (Regime Classification)
- Pattern Recognition (Chart Patterns)
- Market Structure (SMC Concepts)
- Strategy Selector (Setup Recommendation)
- Risk Manager (Approval/Rejection)

Implements a debate protocol where agents share signals and 
reach consensus on trading decisions.
"""
from dataclasses import dataclass, field
from datetime import datetime, time
from typing import Dict, List, Optional, Tuple
from enum import Enum
import random


@dataclass
class TrailingStopConfig:
    """Configuration for trailing stop loss"""
    enabled: bool = True
    activation_profit_pct: float = 0.15  # Activate trailing after 15% profit
    trail_distance_pct: float = 0.10     # Trail 10% behind peak
    min_lock_profit_pct: float = 0.05    # Lock in at least 5% profit when activated
    use_ema_trail: bool = True           # Use EMA as trailing reference
    ema_period: int = 9                  # 9 EMA for trailing


class SignalStrength(Enum):
    """Signal strength levels"""
    STRONG = "strong"
    MODERATE = "moderate"
    WEAK = "weak"
    CONFLICTING = "conflicting"
    NO_SIGNAL = "no_signal"


@dataclass
class AgentVote:
    """Individual agent's vote/signal"""
    agent_name: str
    direction: Optional[str]  # "bullish", "bearish", None
    confidence: float
    signal_type: str
    reasoning: str
    weight: float = 1.0  # Agent's weight in consensus


@dataclass
class ConfluenceFactors:
    """Confluence factors from pattern and structure analysis"""
    has_pattern_support: bool = False
    has_structure_support: bool = False
    pattern_type: Optional[str] = None
    structure_type: Optional[str] = None
    confluence_score: float = 0.0  # 0-1 score for confluence strength
    
    @property
    def has_confluence(self) -> bool:
        return self.has_pattern_support or self.has_structure_support
        
    @property
    def confluence_count(self) -> int:
        count = 0
        if self.has_pattern_support:
            count += 1
        if self.has_structure_support:
            count += 1
        return count


@dataclass
class ConsensusResult:
    """Result of multi-agent consensus"""
    direction: Optional[str]
    overall_confidence: float
    signal_strength: SignalStrength
    setup_type: str
    votes: List[AgentVote]
    conflicting_signals: bool
    reasoning: str
    confluence: ConfluenceFactors = field(default_factory=ConfluenceFactors)
    
    @property
    def should_trade(self) -> bool:
        return (
            self.direction is not None and
            self.overall_confidence >= 0.65 and
            self.signal_strength in [SignalStrength.STRONG, SignalStrength.MODERATE] and
            not self.conflicting_signals
        )


@dataclass 
class HybridSignal:
    """Combined signal from all strategies working together"""
    direction: str  # "bullish", "bearish", "neutral"
    combined_confidence: float
    active_strategies: List[str]  # Which strategies agree
    primary_setup: str  # Best setup to execute
    confluence_factors: List[str]  # Supporting factors
    entry_score: float  # 0-100 score for entry quality
    

@dataclass
class OrchestratorConfig:
    """Configuration for orchestrator - AGGRESSIVE MODE"""
    min_consensus_confidence: float = 0.60  # Lower threshold (was 0.65)
    min_agents_agree: int = 1               # Single strong signal OK (was 2)
    require_pattern_or_structure: bool = False
    weight_market_analyst: float = 1.0
    weight_pattern_recognition: float = 1.4  # Boost patterns (was 1.2)
    weight_market_structure: float = 1.3     # Boost structure (was 1.2)
    weight_ema_signal: float = 1.2           # Boost EMA (was 1.0)
    conflict_penalty: float = 0.20           # Less penalty (was 0.3)
    
    # Hybrid mode settings - AGGRESSIVE
    hybrid_mode: bool = True
    min_hybrid_score: float = 50.0  # Lower bar to trade (was 60)
    strategy_weights: Dict = field(default_factory=lambda: {
        "ema_crossover": 30,      # Boost EMA (was 25)
        "pattern": 25,            # Boost patterns (was 20)
        "structure": 25,          # Boost structure (was 20)
        "regime": 10,             # Lower regime weight (was 15)
        "theta_decay": 5,         # Lower theta (was 10)
        "momentum": 15,           # Add momentum bonus
    })


class AgentOrchestrator:
    """
    Orchestrates multi-agent collaboration for trading decisions.
    
    Flow:
    1. Collect signals from all specialist agents
    2. Run debate protocol to resolve conflicts
    3. Build consensus based on weighted votes
    4. Generate final setup recommendation
    5. Pass to Risk Manager for approval
    """
    
    def __init__(self, config: OrchestratorConfig = None):
        self.config = config or OrchestratorConfig()
        
        # Track agent signals
        self.current_votes: List[AgentVote] = []
        
        # Historical consensus for analysis
        self.consensus_history: List[ConsensusResult] = []
        
    def collect_signals(
        self,
        market_analyst_signal: Dict,
        pattern_signal: Optional[str],
        structure_signal: Optional[str],
        snapshot: any,
    ) -> List[AgentVote]:
        """Collect and normalize signals from all agents"""
        votes = []
        
        # Market Analyst Signal
        regime = market_analyst_signal.get("regime", "choppy")
        ma_confidence = market_analyst_signal.get("confidence", 0.5)
        ema_crossover = market_analyst_signal.get("ema_crossover_signal")
        
        # Determine MA direction
        ma_direction = None
        ma_signal_type = regime
        
        if regime in ["trending_up", "ema_bullish"]:
            ma_direction = "bullish"
        elif regime in ["trending_down", "ema_bearish"]:
            ma_direction = "bearish"
        elif regime == "range_bound_expiry":
            ma_direction = "neutral"  # Special case for theta strategies
            
        votes.append(AgentVote(
            agent_name="market_analyst",
            direction=ma_direction,
            confidence=ma_confidence,
            signal_type=ma_signal_type,
            reasoning=f"Regime: {regime}, VIX: {market_analyst_signal.get('vix', 0):.1f}",
            weight=self.config.weight_market_analyst,
        ))
        
        # EMA Crossover Signal (if present)
        if ema_crossover:
            ema_direction = None
            ema_conf = 0.6
            
            if ema_crossover in ["bullish", "bullish_confirmed"]:
                ema_direction = "bullish"
                ema_conf = 0.78 if "confirmed" in ema_crossover else 0.68
            elif ema_crossover in ["bearish", "bearish_confirmed"]:
                ema_direction = "bearish"
                ema_conf = 0.78 if "confirmed" in ema_crossover else 0.68
                
            if ema_direction:
                setup_name = "ema_9_20_long" if ema_direction == "bullish" else "ema_9_20_short"
                votes.append(AgentVote(
                    agent_name="ema_crossover",
                    direction=ema_direction,
                    confidence=ema_conf,
                    signal_type=setup_name,
                    reasoning=f"9/20 EMA {ema_crossover}",
                    weight=self.config.weight_ema_signal,
                ))
        
        # Pattern Recognition Signal
        if pattern_signal:
            pattern_direction = self._get_pattern_direction(pattern_signal)
            pattern_conf = 0.75  # Patterns have high confidence when detected
            
            votes.append(AgentVote(
                agent_name="pattern_recognition",
                direction=pattern_direction,
                confidence=pattern_conf,
                signal_type=pattern_signal,
                reasoning=f"Pattern detected: {pattern_signal}",
                weight=self.config.weight_pattern_recognition,
            ))
            
        # Market Structure Signal
        if structure_signal:
            structure_direction = self._get_structure_direction(structure_signal)
            structure_conf = 0.72
            
            votes.append(AgentVote(
                agent_name="market_structure",
                direction=structure_direction,
                confidence=structure_conf,
                signal_type=structure_signal,
                reasoning=f"Structure: {structure_signal}",
                weight=self.config.weight_market_structure,
            ))
            
        self.current_votes = votes
        return votes
        
    def _get_pattern_direction(self, pattern: str) -> Optional[str]:
        """Determine direction from pattern signal"""
        bullish_patterns = [
            "pattern_double_bottom", "pattern_inv_head_shoulders",
            "pattern_triangle", "pattern_flag"
        ]
        bearish_patterns = [
            "pattern_double_top", "pattern_head_shoulders"
        ]
        
        if pattern in bullish_patterns:
            return "bullish"
        elif pattern in bearish_patterns:
            return "bearish"
        return None
        
    def _get_structure_direction(self, structure: str) -> Optional[str]:
        """Determine direction from structure signal"""
        bullish_structures = [
            "structure_bullish_bos", "structure_bullish_ob",
            "structure_bullish_fvg", "structure_support"
        ]
        bearish_structures = [
            "structure_bearish_bos", "structure_bearish_ob",
            "structure_bearish_fvg", "structure_resistance"
        ]
        
        if structure in bullish_structures:
            return "bullish"
        elif structure in bearish_structures:
            return "bearish"
        return None
        
    def _map_to_setup_type(self, signal_type: str, direction: str) -> str:
        """Map signal type to valid setup type"""
        # Pattern mappings
        pattern_map = {
            "pattern_double_bottom": "double_bottom_long",
            "pattern_double_top": "double_top_short",
            "pattern_head_shoulders": "head_shoulders_short",
            "pattern_inv_head_shoulders": "inv_head_shoulders_long",
            "pattern_triangle": "triangle_breakout",
            "pattern_flag": "flag_continuation",
        }
        
        # Structure mappings
        structure_map = {
            "structure_bullish_bos": "break_of_structure_long",
            "structure_bearish_bos": "break_of_structure_short",
            "structure_bullish_ob": "order_block_long",
            "structure_bearish_ob": "order_block_short",
            "structure_bullish_fvg": "fvg_long",
            "structure_bearish_fvg": "fvg_short",
            "structure_support": "support_bounce",
            "structure_resistance": "resistance_rejection",
        }
        
        if signal_type in pattern_map:
            return pattern_map[signal_type]
        if signal_type in structure_map:
            return structure_map[signal_type]
            
        return signal_type
        
    def run_debate_protocol(self, votes: List[AgentVote]) -> ConsensusResult:
        """
        Run debate protocol among agents to reach consensus.
        
        Steps:
        1. Count directional votes
        2. Check for conflicts
        3. Apply confidence weighting
        4. Calculate confluence from pattern/structure
        5. Determine final direction and setup
        """
        if not votes:
            return ConsensusResult(
                direction=None,
                overall_confidence=0.0,
                signal_strength=SignalStrength.NO_SIGNAL,
                setup_type="no_trade",
                votes=[],
                conflicting_signals=False,
                reasoning="No agent signals received",
            )
            
        # Count weighted votes by direction
        bullish_score = 0.0
        bearish_score = 0.0
        neutral_score = 0.0
        
        bullish_votes = []
        bearish_votes = []
        neutral_votes = []
        
        for vote in votes:
            weighted_conf = vote.confidence * vote.weight
            
            if vote.direction == "bullish":
                bullish_score += weighted_conf
                bullish_votes.append(vote)
            elif vote.direction == "bearish":
                bearish_score += weighted_conf
                bearish_votes.append(vote)
            elif vote.direction == "neutral":
                neutral_score += weighted_conf
                neutral_votes.append(vote)
                
        # Check for conflicts
        has_bullish = len(bullish_votes) > 0
        has_bearish = len(bearish_votes) > 0
        conflicting = has_bullish and has_bearish
        
        # Determine winning direction
        max_score = max(bullish_score, bearish_score, neutral_score)
        
        if max_score == 0:
            direction = None
            winning_votes = []
        elif bullish_score == max_score:
            direction = "bullish"
            winning_votes = bullish_votes
        elif bearish_score == max_score:
            direction = "bearish"
            winning_votes = bearish_votes
        else:
            direction = "neutral"
            winning_votes = neutral_votes
            
        # Calculate confluence factors (pattern/structure support for ANY strategy)
        confluence = self._calculate_confluence(votes, direction)
        
        # Calculate overall confidence
        if winning_votes:
            total_weight = sum(v.weight for v in winning_votes)
            overall_confidence = sum(v.confidence * v.weight for v in winning_votes) / total_weight
        else:
            overall_confidence = 0.0
            
        # Apply confluence bonus (pattern/structure supporting any strategy)
        if confluence.has_confluence:
            confluence_bonus = confluence.confluence_score * 0.15  # Up to 15% boost
            overall_confidence = min(1.0, overall_confidence + confluence_bonus)
            
        # Apply conflict penalty
        if conflicting:
            overall_confidence *= (1 - self.config.conflict_penalty)
            
        # Determine signal strength (considering confluence)
        signal_strength = self._determine_signal_strength(
            winning_votes, overall_confidence, conflicting, confluence
        )
        
        # Select setup type
        setup_type = self._select_setup_type(direction, votes, winning_votes)
        
        # Generate reasoning
        reasoning = self._generate_reasoning(
            direction, winning_votes, conflicting, overall_confidence, confluence
        )
        
        result = ConsensusResult(
            direction=direction,
            overall_confidence=round(overall_confidence, 3),
            signal_strength=signal_strength,
            setup_type=setup_type,
            votes=votes,
            conflicting_signals=conflicting,
            reasoning=reasoning,
            confluence=confluence,
        )
        
        self.consensus_history.append(result)
        return result
        
    def _calculate_confluence(
        self, 
        votes: List[AgentVote], 
        direction: Optional[str]
    ) -> ConfluenceFactors:
        """
        Calculate confluence factors - pattern/structure support for the trade direction.
        This applies to ALL strategies, not just pattern-specific ones.
        """
        confluence = ConfluenceFactors()
        
        if not direction:
            return confluence
            
        for vote in votes:
            # Check if pattern supports the direction
            if vote.agent_name == "pattern_recognition":
                if vote.direction == direction:
                    confluence.has_pattern_support = True
                    confluence.pattern_type = vote.signal_type
                    confluence.confluence_score += 0.4
                    
            # Check if structure supports the direction
            if vote.agent_name == "market_structure":
                if vote.direction == direction:
                    confluence.has_structure_support = True
                    confluence.structure_type = vote.signal_type
                    confluence.confluence_score += 0.4
                    
            # EMA crossover adds to confluence
            if vote.agent_name == "ema_crossover":
                if vote.direction == direction:
                    confluence.confluence_score += 0.2
                    
        # Cap confluence score at 1.0
        confluence.confluence_score = min(1.0, confluence.confluence_score)
        
        return confluence
        
    def _determine_signal_strength(
        self,
        winning_votes: List[AgentVote],
        confidence: float,
        conflicting: bool,
        confluence: ConfluenceFactors = None,
    ) -> SignalStrength:
        """Determine overall signal strength with confluence consideration"""
        if conflicting:
            return SignalStrength.CONFLICTING
            
        if not winning_votes:
            return SignalStrength.NO_SIGNAL
            
        agent_count = len(winning_votes)
        
        # Check for pattern or structure confirmation (in any vote, not just winning)
        has_pattern = confluence and confluence.has_pattern_support
        has_structure = confluence and confluence.has_structure_support
        has_confluence = has_pattern or has_structure
        
        # Strong: high confidence + multiple agents + confluence
        if confidence >= 0.72 and agent_count >= 2 and has_confluence:
            return SignalStrength.STRONG
        # Strong: very high confidence with confluence
        elif confidence >= 0.78 and has_confluence:
            return SignalStrength.STRONG
        # Moderate: good confidence + agents OR confluence
        elif confidence >= 0.65 and (agent_count >= 2 or has_confluence):
            return SignalStrength.MODERATE
        elif confidence >= 0.60:
            return SignalStrength.WEAK
        else:
            return SignalStrength.NO_SIGNAL
            
    def _calculate_hybrid_score(
        self,
        direction: str,
        votes: List[AgentVote],
        confluence: ConfluenceFactors,
    ) -> Tuple[float, List[str], str]:
        """
        Calculate hybrid entry score combining ALL strategies.
        
        Returns: (score 0-100, active_strategies, best_setup)
        
        Scoring:
        - EMA crossover aligned: +25 points
        - Pattern confirmation: +20 points  
        - Structure confirmation: +20 points
        - Market regime aligned: +15 points
        - Multiple strategies agree: +10 bonus per extra strategy
        - High confidence votes: +5 bonus
        """
        score = 0.0
        active_strategies = []
        best_setup = "no_trade"
        
        weights = self.config.strategy_weights
        
        # Score each strategy component
        ema_aligned = False
        pattern_aligned = False
        structure_aligned = False
        regime_aligned = False
        
        for vote in votes:
            if vote.direction != direction:
                continue
                
            if vote.agent_name == "ema_crossover":
                ema_aligned = True
                score += weights.get("ema_crossover", 25) * vote.confidence
                active_strategies.append(f"EMA:{vote.signal_type}")
                if best_setup == "no_trade":
                    best_setup = vote.signal_type
                    
            elif vote.agent_name == "pattern_recognition":
                pattern_aligned = True
                score += weights.get("pattern", 20) * vote.confidence
                active_strategies.append(f"Pattern:{vote.signal_type}")
                best_setup = self._map_to_setup_type(vote.signal_type, direction)
                
            elif vote.agent_name == "market_structure":
                structure_aligned = True
                score += weights.get("structure", 20) * vote.confidence
                active_strategies.append(f"Structure:{vote.signal_type}")
                if best_setup == "no_trade" or "pattern" not in best_setup.lower():
                    best_setup = self._map_to_setup_type(vote.signal_type, direction)
                    
            elif vote.agent_name == "market_analyst":
                regime_aligned = True
                score += weights.get("regime", 15) * vote.confidence
                active_strategies.append(f"Regime:{vote.signal_type}")
                
        # Bonus for multiple strategies aligning (synergy)
        aligned_count = sum([ema_aligned, pattern_aligned, structure_aligned, regime_aligned])
        if aligned_count >= 2:
            synergy_bonus = (aligned_count - 1) * 10
            score += synergy_bonus
            active_strategies.append(f"Synergy:+{synergy_bonus}")
            
        # Confluence bonus
        if confluence.has_confluence:
            conf_bonus = confluence.confluence_count * 5
            score += conf_bonus
            
        # Cap at 100
        score = min(100, score)
        
        return score, active_strategies, best_setup
        
    def _select_setup_type(
        self,
        direction: Optional[str],
        all_votes: List[AgentVote],
        winning_votes: List[AgentVote],
    ) -> str:
        """Select setup - FOCUS ON WINNING SETUPS + EMA ONLY"""
        if not direction:
            return "no_trade"
            
        # ONLY these setups are allowed
        winning_setups = [
            "order_block_short", "resistance_rejection", "fvg_short",
            "ema_9_20_long", "ema_9_20_short"
        ]
            
        setup_scores = {}
        
        # Check ALL votes (not just winning) for EMA signals
        for vote in all_votes:
            # EMA setups - HIGHEST priority
            if vote.agent_name == "ema_crossover" and vote.direction == direction:
                setup = vote.signal_type
                if setup in winning_setups:
                    setup_scores[setup] = setup_scores.get(setup, 0) + vote.confidence * 2.0  # Highest weight
                
        for vote in winning_votes:
            # Structure setups - only winning ones
            if vote.agent_name == "market_structure":
                setup = self._map_to_setup_type(vote.signal_type, direction)
                if setup in winning_setups:
                    setup_scores[setup] = setup_scores.get(setup, 0) + vote.confidence * 1.4
                
        # Add EMA based on trending regimes (even without crossover signal)
        for vote in all_votes:
            if vote.agent_name == "market_analyst" and vote.direction == direction:
                regime = vote.signal_type
                
                # Trending regimes can use EMA
                if regime == "trending_up" and direction == "bullish":
                    setup_scores["ema_9_20_long"] = setup_scores.get("ema_9_20_long", 0) + vote.confidence * 1.0
                elif regime == "trending_down" and direction == "bearish":
                    setup_scores["ema_9_20_short"] = setup_scores.get("ema_9_20_short", 0) + vote.confidence * 1.0
                elif regime == "ema_bullish" and direction == "bullish":
                    setup_scores["ema_9_20_long"] = setup_scores.get("ema_9_20_long", 0) + vote.confidence * 1.5
                elif regime == "ema_bearish" and direction == "bearish":
                    setup_scores["ema_9_20_short"] = setup_scores.get("ema_9_20_short", 0) + vote.confidence * 1.5
                    
        # Filter to only winning setups
        filtered_scores = {k: v for k, v in setup_scores.items() if k in winning_setups}
        
        # Select highest scoring winning setup
        if filtered_scores:
            best_setup = max(filtered_scores.items(), key=lambda x: x[1])
            return best_setup[0]
                    
        return "no_trade"
        
    def _generate_reasoning(
        self,
        direction: Optional[str],
        winning_votes: List[AgentVote],
        conflicting: bool,
        confidence: float,
        confluence: ConfluenceFactors = None,
    ) -> str:
        """Generate human-readable reasoning with confluence info"""
        if not direction:
            return "No clear directional signal from agents"
            
        if conflicting:
            return f"Conflicting signals detected. {direction.title()} has slight edge with {confidence:.0%} confidence"
            
        agent_names = [v.agent_name for v in winning_votes]
        signals = [v.signal_type for v in winning_votes]
        
        reasoning = (
            f"{direction.title()} consensus from {', '.join(agent_names)}. "
            f"Signals: {', '.join(signals)}. Confidence: {confidence:.0%}"
        )
        
        # Add confluence information
        if confluence and confluence.has_confluence:
            confluence_parts = []
            if confluence.has_pattern_support:
                confluence_parts.append(f"Pattern: {confluence.pattern_type}")
            if confluence.has_structure_support:
                confluence_parts.append(f"Structure: {confluence.structure_type}")
            reasoning += f". Confluence: {', '.join(confluence_parts)}"
            
        return reasoning
        
    def get_final_recommendation(
        self,
        market_analyst_signal: Dict,
        pattern_signal: Optional[str],
        structure_signal: Optional[str],
        snapshot: any,
    ) -> Tuple[str, float, str, Dict]:
        """
        Main entry point: Get final trading recommendation using HYBRID MODE.
        
        All strategies work TOGETHER to generate a combined signal.
        
        Returns:
        - setup_type: The recommended setup
        - confidence: Overall confidence
        - direction: Trade direction
        - metadata: Additional info for execution
        """
        # Collect all agent signals
        votes = self.collect_signals(
            market_analyst_signal,
            pattern_signal,
            structure_signal,
            snapshot,
        )
        
        # Run debate protocol
        consensus = self.run_debate_protocol(votes)
        
        # Calculate hybrid score if we have a direction
        hybrid_score = 0.0
        active_strategies = []
        
        if consensus.direction:
            hybrid_score, active_strategies, hybrid_setup = self._calculate_hybrid_score(
                consensus.direction, votes, consensus.confluence
            )
            
            # In hybrid mode, use hybrid scoring to decide if we should trade
            if self.config.hybrid_mode:
                # Override setup with hybrid-selected setup if score is high
                if hybrid_score >= self.config.min_hybrid_score:
                    consensus = ConsensusResult(
                        direction=consensus.direction,
                        overall_confidence=consensus.overall_confidence,
                        signal_strength=consensus.signal_strength,
                        setup_type=hybrid_setup,
                        votes=consensus.votes,
                        conflicting_signals=consensus.conflicting_signals,
                        reasoning=consensus.reasoning,
                        confluence=consensus.confluence,
                    )
        
        # Build metadata with hybrid info
        metadata = {
            "direction": consensus.direction,
            "signal_strength": consensus.signal_strength.value,
            "conflicting": consensus.conflicting_signals,
            "reasoning": consensus.reasoning,
            "hybrid_score": round(hybrid_score, 1),
            "active_strategies": active_strategies,
            "agent_votes": [
                {
                    "agent": v.agent_name,
                    "direction": v.direction,
                    "confidence": v.confidence,
                    "signal": v.signal_type,
                }
                for v in votes
            ],
            "confluence": {
                "has_pattern_support": consensus.confluence.has_pattern_support,
                "has_structure_support": consensus.confluence.has_structure_support,
                "pattern_type": consensus.confluence.pattern_type,
                "structure_type": consensus.confluence.structure_type,
                "confluence_score": consensus.confluence.confluence_score,
                "confluence_count": consensus.confluence.confluence_count,
            },
        }
        
        # In hybrid mode, require minimum score
        if self.config.hybrid_mode:
            # EMA strategies need reasonable score
            min_score = self.config.min_hybrid_score
            if consensus.setup_type in ["ema_9_20_long", "ema_9_20_short"]:
                min_score = 38  # Balance between too many and too few trades
            if hybrid_score < min_score:
                return "no_trade", 0.0, None, metadata
        elif not consensus.should_trade:
            return "no_trade", 0.0, None, metadata
            
        return (
            consensus.setup_type,
            consensus.overall_confidence,
            consensus.direction,
            metadata,
        )


class SimulatedOrchestrator(AgentOrchestrator):
    """
    Simulated orchestrator for backtesting.
    Adds some randomness to simulate real-world agent behavior.
    """
    
    def __init__(self, config: OrchestratorConfig = None):
        super().__init__(config)
        
    def _add_noise(self, confidence: float, noise_level: float = 0.05) -> float:
        """Add small noise to confidence"""
        noise = random.uniform(-noise_level, noise_level)
        return max(0.0, min(1.0, confidence + noise))
        
    def collect_signals(
        self,
        market_analyst_signal: Dict,
        pattern_signal: Optional[str],
        structure_signal: Optional[str],
        snapshot: any,
    ) -> List[AgentVote]:
        """Collect signals with slight noise for realism"""
        votes = super().collect_signals(
            market_analyst_signal,
            pattern_signal,
            structure_signal,
            snapshot,
        )
        
        # Add noise to confidence values
        for vote in votes:
            vote.confidence = self._add_noise(vote.confidence)
            
        return votes
