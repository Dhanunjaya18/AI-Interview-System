"""
Lightweight in-memory metrics collector.
Tracks request counts, latency percentiles, and token usage.
In production, swap the backend with Prometheus/StatsD.
"""

import logging
import statistics
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List

logger = logging.getLogger(__name__)


@dataclass
class EndpointStats:
    """Per-endpoint rolling stats (last 1000 requests)."""
    request_count: int = 0
    error_count: int = 0
    latencies_ms: deque = field(default_factory=lambda: deque(maxlen=1000))

    @property
    def p50_ms(self) -> float:
        return statistics.median(self.latencies_ms) if self.latencies_ms else 0.0

    @property
    def p95_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        sorted_l = sorted(self.latencies_ms)
        idx = int(len(sorted_l) * 0.95)
        return sorted_l[min(idx, len(sorted_l) - 1)]

    @property
    def error_rate(self) -> float:
        return (self.error_count / self.request_count) if self.request_count else 0.0


class MetricsCollector:
    """
    Thread-safe metrics store.
    Collects HTTP request metrics and LLM token usage.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._endpoint_stats: Dict[str, EndpointStats] = defaultdict(EndpointStats)
        self._token_usage: Dict[str, int] = defaultdict(int)
        self._start_time = time.time()

    def record_request(
        self,
        path: str,
        method: str,
        status_code: int,
        latency_ms: float,
    ) -> None:
        key = f"{method}:{path}"
        with self._lock:
            stats = self._endpoint_stats[key]
            stats.request_count += 1
            stats.latencies_ms.append(latency_ms)
            if status_code >= 400:
                stats.error_count += 1

    def record_token_usage(self, model: str, prompt_tokens: int, completion_tokens: int) -> None:
        with self._lock:
            self._token_usage[f"{model}:prompt"] += prompt_tokens
            self._token_usage[f"{model}:completion"] += completion_tokens

        total = prompt_tokens + completion_tokens
        logger.debug(f"Token usage — model={model} prompt={prompt_tokens} completion={completion_tokens} total={total}")

    def get_summary(self) -> dict:
        with self._lock:
            uptime_s = time.time() - self._start_time
            endpoints = {
                key: {
                    "request_count": s.request_count,
                    "error_count": s.error_count,
                    "error_rate_pct": round(s.error_rate * 100, 2),
                    "p50_latency_ms": round(s.p50_ms, 2),
                    "p95_latency_ms": round(s.p95_ms, 2),
                }
                for key, s in self._endpoint_stats.items()
            }
            return {
                "uptime_seconds": round(uptime_s, 1),
                "token_usage": dict(self._token_usage),
                "endpoints": endpoints,
            }


# Module-level singleton
metrics_collector = MetricsCollector()
