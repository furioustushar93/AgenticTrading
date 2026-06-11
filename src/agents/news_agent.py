"""
News & Events Agent

Purpose: Monitor economic calendar and live news for event-day detection
Subscribes to: None (external sources only)
Publishes: EVENT_FLAG, NEWS_SIGNAL
"""
import asyncio
import re
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional, Set

import httpx
import structlog

from src.core.config import settings
from src.core.schemas import (
    AgentMessage,
    MessageType,
    EventFlag,
    NewsSignal,
)
from .base_agent import BaseAgent

logger = structlog.get_logger()


# Keywords for market-moving news
MARKET_KEYWORDS = [
    "rbi", "reserve bank", "monetary policy", "interest rate", "repo rate",
    "budget", "union budget", "fiscal deficit", "tax",
    "election", "exit poll", "election result",
    "nifty", "sensex", "stock market", "fii", "dii",
    "inflation", "cpi", "wpi", "gdp",
    "crude oil", "rupee", "dollar",
    "fed", "federal reserve", "us fed",
    "sebi", "circuit breaker",
]

# Event types and their severity
EVENT_TYPES = {
    "RBI_MPC": {
        "keywords": ["rbi", "monetary policy", "mpc", "repo rate", "interest rate"],
        "severity": "high",
        "description": "RBI Monetary Policy Committee meeting",
    },
    "BUDGET": {
        "keywords": ["union budget", "budget 2025", "budget 2026", "fiscal policy"],
        "severity": "high",
        "description": "Union Budget announcement",
    },
    "ELECTION": {
        "keywords": ["election result", "exit poll", "lok sabha", "state election"],
        "severity": "high",
        "description": "Election results or exit polls",
    },
    "FED": {
        "keywords": ["federal reserve", "fomc", "us fed", "fed rate"],
        "severity": "medium",
        "description": "US Federal Reserve announcement",
    },
    "INFLATION": {
        "keywords": ["cpi data", "inflation data", "wpi data"],
        "severity": "medium",
        "description": "Inflation data release",
    },
    "GDP": {
        "keywords": ["gdp data", "gdp growth", "economic growth"],
        "severity": "medium",
        "description": "GDP data release",
    },
}


class NewsAgent(BaseAgent):
    """
    News & Events Agent for monitoring economic calendar and live news.
    
    Monitors:
    - Pre-loaded economic calendar (RBI, Budget, Elections)
    - NSE expiry calendar
    - FII/DII activity
    - Breaking news via NewsAPI
    """
    
    def __init__(self):
        super().__init__("news_agent")
        
        # Event calendar (date -> events)
        self._event_calendar: Dict[date, List[dict]] = {}
        
        # Active event flags
        self._active_events: Set[str] = set()
        
        # Last news check time
        self._last_news_check: Optional[datetime] = None
        self._news_check_interval = 300  # 5 minutes
        
        # NewsAPI client
        self._http_client: Optional[httpx.AsyncClient] = None
        
        # Known expiry dates
        self._expiry_dates: Dict[str, List[date]] = {}
        
    @property
    def subscribed_message_types(self) -> List[MessageType]:
        return []  # News agent doesn't subscribe to internal messages
        
    async def startup(self) -> None:
        """Initialize calendar and start monitoring"""
        self._http_client = httpx.AsyncClient(timeout=30.0)
        
        # Load economic calendar from database
        await self._load_event_calendar()
        
        # Load expiry dates
        self._load_expiry_dates()
        
        # Start monitoring tasks
        asyncio.create_task(self._calendar_monitor())
        asyncio.create_task(self._news_monitor())
        asyncio.create_task(self._fii_dii_monitor())
        
    async def shutdown(self) -> None:
        """Cleanup HTTP client"""
        if self._http_client:
            await self._http_client.aclose()
            
    async def handle_message(self, message: AgentMessage) -> None:
        """News agent doesn't handle internal messages"""
        pass
        
    async def _load_event_calendar(self) -> None:
        """Load economic calendar from database"""
        # In production, load from PostgreSQL event_calendar table
        # For now, use hardcoded major events
        
        events = [
            {"date": date(2025, 6, 6), "type": "RBI_MPC", "name": "RBI MPC June 2025"},
            {"date": date(2025, 8, 8), "type": "RBI_MPC", "name": "RBI MPC August 2025"},
            {"date": date(2025, 10, 10), "type": "RBI_MPC", "name": "RBI MPC October 2025"},
            {"date": date(2025, 12, 5), "type": "RBI_MPC", "name": "RBI MPC December 2025"},
            {"date": date(2026, 2, 1), "type": "BUDGET", "name": "Union Budget 2026-27"},
            {"date": date(2026, 6, 6), "type": "RBI_MPC", "name": "RBI MPC June 2026"},
        ]
        
        for event in events:
            event_date = event["date"]
            if event_date not in self._event_calendar:
                self._event_calendar[event_date] = []
            self._event_calendar[event_date].append(event)
            
        self.logger.info(
            "news_agent.calendar_loaded",
            event_count=len(events),
        )
        
    def _load_expiry_dates(self) -> None:
        """Load expiry dates for current month"""
        today = date.today()
        
        # Generate expiry dates based on schedule
        # NIFTY: Monday, FINNIFTY: Tuesday, BANKNIFTY: Wednesday
        
        for i in range(60):  # Next 60 days
            check_date = today + timedelta(days=i)
            weekday = check_date.weekday()
            
            # Monday = NIFTY
            if weekday == 0:
                if "NIFTY" not in self._expiry_dates:
                    self._expiry_dates["NIFTY"] = []
                self._expiry_dates["NIFTY"].append(check_date)
                
            # Tuesday = FINNIFTY
            elif weekday == 1:
                if "FINNIFTY" not in self._expiry_dates:
                    self._expiry_dates["FINNIFTY"] = []
                self._expiry_dates["FINNIFTY"].append(check_date)
                
            # Wednesday = BANKNIFTY
            elif weekday == 2:
                if "BANKNIFTY" not in self._expiry_dates:
                    self._expiry_dates["BANKNIFTY"] = []
                self._expiry_dates["BANKNIFTY"].append(check_date)
                
    async def _calendar_monitor(self) -> None:
        """Monitor calendar for event days"""
        while True:
            try:
                today = date.today()
                
                # Check if today is an event day
                if today in self._event_calendar:
                    for event in self._event_calendar[today]:
                        event_type = event["type"]
                        
                        if event_type not in self._active_events:
                            self._active_events.add(event_type)
                            
                            event_config = EVENT_TYPES.get(event_type, {})
                            
                            flag = EventFlag(
                                event_type=event_type,
                                event_name=event["name"],
                                severity=event_config.get("severity", "high"),
                                event_date=str(today),
                                description=event_config.get("description"),
                                pre_event_action="Restrict new entries before event",
                            )
                            
                            await self.publish(
                                MessageType.EVENT_FLAG,
                                flag.model_dump(),
                            )
                            
                            self.logger.warning(
                                "news_agent.EVENT_FLAG_RAISED",
                                event_type=event_type,
                                event_name=event["name"],
                            )
                            
                # Check for day-before events (1-day lead time)
                tomorrow = today + timedelta(days=1)
                if tomorrow in self._event_calendar:
                    for event in self._event_calendar[tomorrow]:
                        self.logger.info(
                            "news_agent.event_tomorrow",
                            event_type=event["type"],
                            event_name=event["name"],
                        )
                        
                # Check for expiry day
                for instrument, expiry_dates in self._expiry_dates.items():
                    if today in expiry_dates:
                        flag = EventFlag(
                            event_type="EXPIRY",
                            event_name=f"{instrument} Weekly Expiry",
                            severity="low",
                            event_date=str(today),
                            description=f"{instrument} weekly options expiry",
                        )
                        
                        await self.publish(
                            MessageType.EVENT_FLAG,
                            flag.model_dump(),
                        )
                        
                await asyncio.sleep(60)  # Check every minute
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error("news_agent.calendar_error", error=str(e))
                await asyncio.sleep(30)
                
    async def _news_monitor(self) -> None:
        """Monitor live news via NewsAPI"""
        if not settings.news_api_key:
            self.logger.warning("news_agent.no_api_key", msg="NewsAPI key not configured")
            return
            
        while True:
            try:
                await asyncio.sleep(self._news_check_interval)
                
                # Fetch news from NewsAPI
                news_items = await self._fetch_news()
                
                for item in news_items:
                    # Analyze relevance
                    signal = self._analyze_news(item)
                    
                    if signal and signal.relevance_score > 0.7:
                        await self.publish(
                            MessageType.NEWS_SIGNAL,
                            signal.model_dump(),
                        )
                        
                        # Check if this triggers an event flag
                        event_type = self._detect_event_from_news(signal)
                        if event_type:
                            flag = EventFlag(
                                event_type=event_type,
                                event_name=signal.headline[:100],
                                severity="high",
                                event_date=str(date.today()),
                                description=f"Breaking news detected: {signal.headline[:200]}",
                            )
                            
                            await self.publish(
                                MessageType.EVENT_FLAG,
                                flag.model_dump(),
                            )
                            
                            self.logger.warning(
                                "news_agent.BREAKING_NEWS_EVENT",
                                event_type=event_type,
                                headline=signal.headline[:100],
                            )
                            
                self._last_news_check = datetime.utcnow()
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error("news_agent.news_error", error=str(e))
                await asyncio.sleep(60)
                
    async def _fetch_news(self) -> List[dict]:
        """Fetch news from NewsAPI"""
        if not self._http_client or not settings.news_api_key:
            return []
            
        try:
            response = await self._http_client.get(
                "https://newsapi.org/v2/top-headlines",
                params={
                    "apiKey": settings.news_api_key,
                    "country": "in",
                    "category": "business",
                    "pageSize": 20,
                },
            )
            
            if response.status_code == 200:
                data = response.json()
                return data.get("articles", [])
                
        except Exception as e:
            self.logger.error("news_agent.fetch_error", error=str(e))
            
        return []
        
    def _analyze_news(self, article: dict) -> Optional[NewsSignal]:
        """Analyze news article for market relevance"""
        title = article.get("title", "").lower()
        description = article.get("description", "").lower()
        content = f"{title} {description}"
        
        # Check for market keywords
        matching_keywords = []
        for keyword in MARKET_KEYWORDS:
            if keyword in content:
                matching_keywords.append(keyword)
                
        if not matching_keywords:
            return None
            
        # Calculate relevance score
        relevance = min(1.0, len(matching_keywords) / 3)
        
        # Determine sentiment (basic)
        positive_words = ["surge", "rally", "gain", "rise", "up", "growth", "positive"]
        negative_words = ["fall", "crash", "drop", "decline", "down", "negative", "loss"]
        
        pos_count = sum(1 for w in positive_words if w in content)
        neg_count = sum(1 for w in negative_words if w in content)
        
        if pos_count > neg_count:
            sentiment = "positive"
        elif neg_count > pos_count:
            sentiment = "negative"
        else:
            sentiment = "neutral"
            
        return NewsSignal(
            headline=article.get("title", "")[:300],
            source=article.get("source", {}).get("name", "Unknown"),
            sentiment=sentiment,
            relevance_score=relevance,
            keywords=matching_keywords,
        )
        
    def _detect_event_from_news(self, signal: NewsSignal) -> Optional[str]:
        """Detect if news triggers an event flag"""
        content = signal.headline.lower()
        
        for event_type, config in EVENT_TYPES.items():
            keywords = config.get("keywords", [])
            matches = sum(1 for kw in keywords if kw in content)
            
            if matches >= 2:  # At least 2 keyword matches
                return event_type
                
        return None
        
    async def _fii_dii_monitor(self) -> None:
        """Monitor FII/DII activity (post-market)"""
        while True:
            try:
                now = datetime.now()
                
                # Only check after market close (3:30 PM to 5:00 PM)
                if 15 <= now.hour < 17 and now.minute >= 30:
                    fii_data = await self._fetch_fii_dii_data()
                    
                    if fii_data:
                        # Publish as news signal for bias
                        net_value = fii_data.get("fii_net", 0) + fii_data.get("dii_net", 0)
                        
                        if abs(net_value) > 5000:  # 5000 crore threshold
                            sentiment = "positive" if net_value > 0 else "negative"
                            
                            signal = NewsSignal(
                                headline=f"FII/DII Net: ₹{net_value/100:.0f} crore ({sentiment})",
                                source="NSE/SEBI Provisional Data",
                                sentiment=sentiment,
                                relevance_score=0.8,
                                keywords=["fii", "dii", "institutional"],
                            )
                            
                            await self.publish(
                                MessageType.NEWS_SIGNAL,
                                signal.model_dump(),
                            )
                            
                await asyncio.sleep(1800)  # Check every 30 minutes
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error("news_agent.fii_dii_error", error=str(e))
                await asyncio.sleep(300)
                
    async def _fetch_fii_dii_data(self) -> Optional[dict]:
        """Fetch FII/DII provisional data"""
        # In production, scrape from NSE or use a data provider
        # Placeholder implementation
        return None


# Entry point
async def main():
    agent = NewsAgent()
    await agent.run()


if __name__ == "__main__":
    asyncio.run(main())
