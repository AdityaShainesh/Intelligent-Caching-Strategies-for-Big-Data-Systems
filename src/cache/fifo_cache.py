"""
fifo_cache.py

FIFO (First-In-First-Out) cache implementation.
Evicts the oldest inserted query when cache is full.
"""

from collections import OrderedDict

from .base_cache import BaseCache


class FIFOCache(BaseCache):

    def __init__(self, capacity=100):
        super().__init__(capacity)

        self.cache = OrderedDict()

        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, query):

        if query in self.cache:
            self.hits += 1
            return self.cache[query]

        self.misses += 1
        return None

    def put(self, query, result):

        # If already exists, overwrite value only
        if query in self.cache:
            self.cache[query] = result
            return

        # Evict oldest query if full
        if len(self.cache) >= self.capacity:
            self.cache.popitem(last=False)
            self.evictions += 1

        self.cache[query] = result

    def contains(self, query):
        return query in self.cache

    def stats(self):

        total_requests = self.hits + self.misses

        hit_rate = (
            self.hits / total_requests
            if total_requests > 0 else 0
        )

        return {
            "cache_type": "FIFO",
            "capacity": self.capacity,
            "current_size": len(self.cache),
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": round(hit_rate, 4)
        }

    def clear(self):

        self.cache.clear()

        self.hits = 0
        self.misses = 0
        self.evictions = 0