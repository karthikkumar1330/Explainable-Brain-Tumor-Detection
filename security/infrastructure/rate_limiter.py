import threading
import time
from collections import defaultdict
from typing import Dict, List, Tuple


class RateLimiter:
    """Thread-safe, bounded sliding window rate limiter for brute-force protection (OWASP compliant)."""

    def __init__(self, max_keys: int = 10000):
        self._requests: Dict[str, List[float]] = defaultdict(list)
        self._lock = threading.Lock()
        self._max_keys = max_keys

    def is_rate_limited(self, key: str, max_requests: int = 5, window_seconds: int = 300) -> Tuple[bool, int]:
        """Checks if key (e.g. "login:ip" or "otp:user_id") exceeded rate limit.

        Returns:
            Tuple[is_limited: bool, remaining_seconds_to_wait: int]
        """
        now = time.time()
        window_start = now - window_seconds

        with self._lock:
            timestamps = [t for t in self._requests[key] if t > window_start]
            if not timestamps:
                self._requests.pop(key, None)
            else:
                self._requests[key] = timestamps

            if len(timestamps) >= max_requests:
                oldest_in_window = timestamps[0]
                remaining = int((oldest_in_window + window_seconds) - now) + 1
                return True, max(remaining, 1)

            if len(self._requests) >= self._max_keys and key not in self._requests:
                # Evict stale keys that have no recent timestamps within the current window
                stale = [k for k, ts in self._requests.items() if not ts or ts[-1] <= window_start]
                for k in stale:
                    del self._requests[k]
                if len(self._requests) >= self._max_keys:
                    oldest_key = next(iter(self._requests))
                    del self._requests[oldest_key]

            self._requests[key].append(now)
            return False, 0

    def reset_key(self, key: str) -> None:
        """Resets rate limit counter for a specific key (e.g., after successful login)."""
        with self._lock:
            self._requests.pop(key, None)


# Global rate limiter instance
global_rate_limiter = RateLimiter()
