"""Base agent class with common functionality"""
import asyncio
import signal
from abc import ABC, abstractmethod
from datetime import datetime
from typing import List, Optional
from uuid import UUID

import structlog
from langchain_anthropic import ChatAnthropic

from src.core.config import settings
from src.core.message_bus import MessageBus
from src.core.schemas import AgentMessage, MessageType

logger = structlog.get_logger()


class BaseAgent(ABC):
    """
    Abstract base class for all trading system agents.
    
    Provides:
    - Message bus connectivity
    - LLM client initialization
    - Graceful shutdown handling
    - Common logging patterns
    """
    
    def __init__(self, agent_name: str):
        self.agent_name = agent_name
        self.message_bus: Optional[MessageBus] = None
        self._running = False
        self._shutdown_event = asyncio.Event()
        
        # Initialize LLM client
        self.llm = ChatAnthropic(
            model=settings.llm_model,
            api_key=settings.anthropic_api_key,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
        
        self.logger = structlog.get_logger().bind(agent=agent_name)
        
    @property
    @abstractmethod
    def subscribed_message_types(self) -> List[MessageType]:
        """Message types this agent subscribes to"""
        pass
        
    @abstractmethod
    async def handle_message(self, message: AgentMessage) -> None:
        """Process an incoming message"""
        pass
        
    async def startup(self) -> None:
        """Initialize agent resources. Override for custom startup logic."""
        pass
        
    async def shutdown(self) -> None:
        """Cleanup agent resources. Override for custom shutdown logic."""
        pass
        
    async def run(self) -> None:
        """Main entry point for running the agent"""
        self.logger.info("agent.starting")
        
        # Setup signal handlers
        loop = asyncio.get_event_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(
                sig,
                lambda: asyncio.create_task(self._signal_handler())
            )
            
        try:
            # Connect to message bus
            self.message_bus = MessageBus(self.agent_name)
            await self.message_bus.connect()
            
            # Subscribe to message types
            if self.subscribed_message_types:
                await self.message_bus.subscribe(
                    self.subscribed_message_types,
                    self.handle_message,
                )
                
            # Run custom startup
            await self.startup()
            
            self._running = True
            self.logger.info("agent.started")
            
            # Start consuming messages
            await self.message_bus.start_consuming()
            
            # Wait for shutdown signal
            await self._shutdown_event.wait()
            
        except Exception as e:
            self.logger.error("agent.error", error=str(e))
            raise
        finally:
            await self._cleanup()
            
    async def _signal_handler(self) -> None:
        """Handle shutdown signals"""
        self.logger.info("agent.shutdown_signal_received")
        self._running = False
        self._shutdown_event.set()
        
    async def _cleanup(self) -> None:
        """Clean up resources"""
        self.logger.info("agent.cleaning_up")
        
        try:
            await self.shutdown()
        except Exception as e:
            self.logger.error("agent.shutdown_error", error=str(e))
            
        if self.message_bus:
            await self.message_bus.disconnect()
            
        self.logger.info("agent.stopped")
        
    async def publish(
        self,
        msg_type: MessageType,
        payload: dict,
        correlation_id: Optional[UUID] = None,
        requires_ack: bool = False,
    ) -> str:
        """Publish a message to the bus"""
        message = AgentMessage(
            msg_type=msg_type,
            from_agent=self.agent_name,
            payload=payload,
            correlation_id=correlation_id,
            requires_ack=requires_ack,
        )
        
        return await self.message_bus.publish(message)
        
    def is_market_hours(self) -> bool:
        """Check if current time is within market hours (IST)"""
        now = datetime.now()
        market_open = datetime.strptime(settings.market_open_time, "%H:%M").time()
        market_close = datetime.strptime(settings.market_close_time, "%H:%M").time()
        
        return market_open <= now.time() <= market_close
        
    def is_trading_window(self, start: str, end: str) -> bool:
        """Check if current time is within a specific trading window"""
        now = datetime.now().time()
        start_time = datetime.strptime(start, "%H:%M").time()
        end_time = datetime.strptime(end, "%H:%M").time()
        
        return start_time <= now <= end_time
