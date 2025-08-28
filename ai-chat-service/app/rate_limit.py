# Import the time module for tracking elapsed time (used to refill tokens later)
# Import typing helpers:
# - Dict: to type dictionaries (e.g., mapping string -> object)
# - Tuple: to indicate a function might return multiple values
import time
from typing import Dict, Tuple

class TokenBucket:
      # Constructor: initialize a token bucket
    def __init__(self, rate_per_min: int, burst: int | None = None):
        self.rate_per_min = rate_per_min
        self.tokens = rate_per_min
        self.last = time.time()
        self.capacity = burst or rate_per_min

    def allow(self, tokens: int = 1) -> bool:
        now = time.time()
        # refill
        elapsed = now - self.last
        refill = (self.rate_per_min / 60.0) * elapsed
        self.tokens = min(self.capacity, self.tokens + refill)
        self.last = now
        if self.tokens >= tokens:
            self.tokens -= tokens
            return True
        return False

class RateLimiter:
    def __init__(self, rate_per_min: int):
        self.rate_per_min = rate_per_min
        self.buckets: Dict[str, TokenBucket] = {}

    def check(self, key: str) -> bool:
        bucket = self.buckets.get(key)
        if not bucket:
            bucket = self.buckets[key] = TokenBucket(self.rate_per_min)
        return bucket.allow(1)
