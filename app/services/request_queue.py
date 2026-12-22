import asyncio
import logging
import os
from datetime import datetime
from typing import Any, Callable


def _parse_max_concurrent() -> int:
    try:
        return max(1, int(os.getenv("MAX_CONCURRENT_REQUESTS", "50")))
    except ValueError:
        return 50


class SimpleStatsTracker:
    """
    Lightweight concurrency limiter and request statistics tracker for Groq API calls.
    """

    def __init__(self, max_concurrent: int | None = None):
        self.max_concurrent = max_concurrent or _parse_max_concurrent()
        self.total_requests = 0
        self.failed_requests = 0
        self._lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(self.max_concurrent)

        logging.info(
            f"SimpleStatsTracker initialized (max {self.max_concurrent} concurrent Groq requests)"
        )

    async def add_request(self, request_func: Callable, *args, **kwargs) -> Any:
        """Execute an async request under the concurrency semaphore and track outcomes."""
        async with self._semaphore:
            async with self._lock:
                self.total_requests += 1

            try:
                return await request_func(*args, **kwargs)
            except Exception as e:
                async with self._lock:
                    self.failed_requests += 1
                logging.error(f"Request failed: {e}")
                raise

    def get_stats(self) -> dict:
        """Return request throughput and success metrics."""
        return {
            "mode": "concurrency_limited",
            "max_concurrent": self.max_concurrent,
            "total_requests": self.total_requests,
            "failed_requests": self.failed_requests,
            "success_rate": (self.total_requests - self.failed_requests)
            / max(self.total_requests, 1)
            * 100,
            "timestamp": datetime.now().isoformat(),
        }


# Global instance
request_queue = SimpleStatsTracker()
