"""Redis Streams message bus for inter-agent communication"""
import asyncio
import json
from datetime import datetime
from typing import AsyncGenerator, Callable, Dict, List, Optional, Any
from uuid import UUID

import redis.asyncio as redis
import structlog

from .config import settings
from .schemas import AgentMessage, MessageType, STREAM_KEYS

logger = structlog.get_logger()


class UUIDEncoder(json.JSONEncoder):
    """JSON encoder that handles UUID and datetime objects"""
    def default(self, obj):
        if isinstance(obj, UUID):
            return str(obj)
        if isinstance(obj, datetime):
            return obj.isoformat()
        return super().default(obj)


class MessageBus:
    """
    Redis Streams-based message bus for agent communication.
    
    Features:
    - Asynchronous message publishing and consuming
    - Consumer groups for reliable delivery
    - At-least-once delivery guarantee
    - Auto-claim of stale messages
    """
    
    def __init__(
        self,
        agent_name: str,
        redis_url: str = None,
    ):
        self.agent_name = agent_name
        self.redis_url = redis_url or settings.redis_url
        self._redis: Optional[redis.Redis] = None
        self._subscriptions: Dict[str, List[Callable]] = {}
        self._running = False
        self._consumer_tasks: List[asyncio.Task] = []
        
    async def connect(self) -> None:
        """Establish Redis connection"""
        self._redis = redis.from_url(
            self.redis_url,
            encoding="utf-8",
            decode_responses=True,
        )
        await self._redis.ping()
        logger.info("message_bus.connected", agent=self.agent_name, url=self.redis_url)
        
    async def disconnect(self) -> None:
        """Close Redis connection"""
        self._running = False
        for task in self._consumer_tasks:
            task.cancel()
        if self._redis:
            await self._redis.close()
        logger.info("message_bus.disconnected", agent=self.agent_name)
        
    async def publish(
        self,
        message: AgentMessage,
        stream_key: Optional[str] = None,
    ) -> str:
        """
        Publish a message to a Redis stream.
        
        Args:
            message: The AgentMessage to publish
            stream_key: Override stream key (uses default mapping if not provided)
            
        Returns:
            The Redis message ID
        """
        if not self._redis:
            raise RuntimeError("Message bus not connected")
            
        key = stream_key or STREAM_KEYS.get(message.msg_type, f"stream:{message.msg_type.value.lower()}")
        
        # Serialize message
        data = {
            "data": json.dumps(message.model_dump(), cls=UUIDEncoder)
        }
        
        msg_id = await self._redis.xadd(key, data, maxlen=10000)
        
        logger.debug(
            "message_bus.published",
            agent=self.agent_name,
            msg_type=message.msg_type.value,
            msg_id=str(message.msg_id),
            stream_key=key,
            redis_id=msg_id,
        )
        
        return msg_id
        
    async def subscribe(
        self,
        msg_types: List[MessageType],
        callback: Callable[[AgentMessage], Any],
        consumer_group: Optional[str] = None,
    ) -> None:
        """
        Subscribe to message types with a callback.
        
        Args:
            msg_types: List of message types to subscribe to
            callback: Async function to call for each message
            consumer_group: Consumer group name (defaults to agent name)
        """
        group = consumer_group or f"cg-{self.agent_name}"
        
        for msg_type in msg_types:
            stream_key = STREAM_KEYS.get(msg_type, f"stream:{msg_type.value.lower()}")
            
            # Create consumer group if not exists
            try:
                await self._redis.xgroup_create(
                    stream_key,
                    group,
                    id="0",
                    mkstream=True,
                )
                logger.info(
                    "message_bus.consumer_group_created",
                    stream=stream_key,
                    group=group,
                )
            except redis.ResponseError as e:
                if "BUSYGROUP" not in str(e):
                    raise
                    
            # Track subscription
            if stream_key not in self._subscriptions:
                self._subscriptions[stream_key] = []
            self._subscriptions[stream_key].append(callback)
            
        logger.info(
            "message_bus.subscribed",
            agent=self.agent_name,
            msg_types=[m.value for m in msg_types],
            group=group,
        )
        
    async def start_consuming(self) -> None:
        """Start consuming messages from subscribed streams"""
        if not self._subscriptions:
            logger.warning("message_bus.no_subscriptions", agent=self.agent_name)
            return
            
        self._running = True
        
        for stream_key, callbacks in self._subscriptions.items():
            task = asyncio.create_task(
                self._consume_stream(stream_key, callbacks)
            )
            self._consumer_tasks.append(task)
            
        logger.info(
            "message_bus.consuming_started",
            agent=self.agent_name,
            streams=list(self._subscriptions.keys()),
        )
        
    async def _consume_stream(
        self,
        stream_key: str,
        callbacks: List[Callable],
    ) -> None:
        """Consume messages from a single stream"""
        group = f"cg-{self.agent_name}"
        consumer = self.agent_name
        
        while self._running:
            try:
                # Read new messages
                messages = await self._redis.xreadgroup(
                    group,
                    consumer,
                    {stream_key: ">"},
                    count=10,
                    block=1000,
                )
                
                for stream, msg_list in messages:
                    for msg_id, msg_data in msg_list:
                        try:
                            # Parse message
                            raw_data = json.loads(msg_data.get("data", "{}"))
                            message = AgentMessage(**raw_data)
                            
                            # Call all callbacks
                            for callback in callbacks:
                                await callback(message)
                                
                            # Acknowledge message
                            await self._redis.xack(stream_key, group, msg_id)
                            
                        except Exception as e:
                            logger.error(
                                "message_bus.callback_error",
                                stream=stream_key,
                                msg_id=msg_id,
                                error=str(e),
                            )
                            
                # Auto-claim stale messages (older than 60s)
                await self._autoclaim_stale(stream_key, group, consumer)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(
                    "message_bus.consume_error",
                    stream=stream_key,
                    error=str(e),
                )
                await asyncio.sleep(1)
                
    async def _autoclaim_stale(
        self,
        stream_key: str,
        group: str,
        consumer: str,
        min_idle_ms: int = 60000,
    ) -> None:
        """Auto-claim messages that have been pending too long"""
        try:
            result = await self._redis.xautoclaim(
                stream_key,
                group,
                consumer,
                min_idle_ms,
                start_id="0-0",
                count=10,
            )
            if result and len(result) > 1 and result[1]:
                logger.info(
                    "message_bus.autoclaimed",
                    stream=stream_key,
                    count=len(result[1]),
                )
        except Exception:
            pass  # Silently ignore autoclaim errors
            
    async def read_latest(
        self,
        msg_type: MessageType,
        count: int = 1,
    ) -> List[AgentMessage]:
        """
        Read the latest messages from a stream without consuming.
        
        Args:
            msg_type: Message type to read
            count: Number of messages to read
            
        Returns:
            List of AgentMessage objects
        """
        stream_key = STREAM_KEYS.get(msg_type)
        if not stream_key:
            return []
            
        messages = await self._redis.xrevrange(stream_key, count=count)
        
        result = []
        for msg_id, msg_data in messages:
            try:
                raw_data = json.loads(msg_data.get("data", "{}"))
                result.append(AgentMessage(**raw_data))
            except Exception:
                continue
                
        return result
        
    async def wait_for_message(
        self,
        msg_types: List[MessageType],
        timeout_ms: int = 3000,
        correlation_id: Optional[UUID] = None,
    ) -> Optional[AgentMessage]:
        """
        Wait for a specific message type with optional correlation ID.
        
        Args:
            msg_types: Message types to wait for
            timeout_ms: Timeout in milliseconds
            correlation_id: Optional correlation ID to filter
            
        Returns:
            The first matching message or None if timeout
        """
        streams = {
            STREAM_KEYS[mt]: "$"
            for mt in msg_types
            if mt in STREAM_KEYS
        }
        
        if not streams:
            return None
            
        start_time = asyncio.get_event_loop().time()
        remaining_ms = timeout_ms
        
        while remaining_ms > 0:
            messages = await self._redis.xread(
                streams,
                count=10,
                block=min(remaining_ms, 500),
            )
            
            for stream, msg_list in messages:
                for msg_id, msg_data in msg_list:
                    try:
                        raw_data = json.loads(msg_data.get("data", "{}"))
                        message = AgentMessage(**raw_data)
                        
                        if correlation_id is None or message.correlation_id == correlation_id:
                            return message
                    except Exception:
                        continue
                        
            elapsed = (asyncio.get_event_loop().time() - start_time) * 1000
            remaining_ms = timeout_ms - int(elapsed)
            
        return None
        
    async def stream_messages(
        self,
        msg_types: List[MessageType],
    ) -> AsyncGenerator[AgentMessage, None]:
        """
        Async generator that yields messages as they arrive.
        
        Args:
            msg_types: Message types to stream
            
        Yields:
            AgentMessage objects
        """
        streams = {
            STREAM_KEYS[mt]: "$"
            for mt in msg_types
            if mt in STREAM_KEYS
        }
        
        while self._running:
            try:
                messages = await self._redis.xread(
                    streams,
                    count=10,
                    block=1000,
                )
                
                for stream, msg_list in messages:
                    for msg_id, msg_data in msg_list:
                        try:
                            raw_data = json.loads(msg_data.get("data", "{}"))
                            message = AgentMessage(**raw_data)
                            
                            # Update stream position
                            for mt in msg_types:
                                if STREAM_KEYS.get(mt) == stream:
                                    streams[stream] = msg_id
                                    break
                                    
                            yield message
                        except Exception:
                            continue
                            
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("message_bus.stream_error", error=str(e))
                await asyncio.sleep(1)


class MessageBusManager:
    """Singleton manager for message bus instances"""
    _instances: Dict[str, MessageBus] = {}
    
    @classmethod
    async def get_bus(cls, agent_name: str) -> MessageBus:
        """Get or create a message bus instance for an agent"""
        if agent_name not in cls._instances:
            bus = MessageBus(agent_name)
            await bus.connect()
            cls._instances[agent_name] = bus
        return cls._instances[agent_name]
        
    @classmethod
    async def shutdown_all(cls) -> None:
        """Disconnect all message bus instances"""
        for bus in cls._instances.values():
            await bus.disconnect()
        cls._instances.clear()
