"""
lru_cache.py

LRU (Least Recently Used) cache implementation.

Evicts the least recently accessed query
when cache reaches maximum capacity.
"""

from collections import OrderedDict

from .base_cache import BaseCache


class LRUCache(BaseCache):

    def __init__(self, capacity=100):

        super().__init__(capacity)

        self.cache = OrderedDict()

        self.hits = 0
        self.misses = 0
        self.evictions = 0

    # --------------------------------------------------
    # GET ITEM
    # --------------------------------------------------

    def get(self, query):

        if query not in self.cache:

            self.misses += 1
            return None

        # Move recently used item to end
        self.cache.move_to_end(query)

        self.hits += 1

        return self.cache[query]

    # --------------------------------------------------
    # PUT ITEM
    # --------------------------------------------------

    def put(self, query, result):

        # Update existing query
        if query in self.cache:

            self.cache[query] = result

            # Mark as recently used
            self.cache.move_to_end(query)

            return

        # Evict least recently used item
        if len(self.cache) >= self.capacity:

            self.cache.popitem(last=False)

            self.evictions += 1

        self.cache[query] = result

    # --------------------------------------------------
    # CHECK EXISTENCE
    # --------------------------------------------------

    def contains(self, query):

        return query in self.cache

    # --------------------------------------------------
    # CACHE STATISTICS
    # --------------------------------------------------

    def stats(self):

        total_requests = self.hits + self.misses

        hit_rate = (
            self.hits / total_requests
            if total_requests > 0 else 0
        )

        return {
            "cache_type": "LRU",
            "capacity": self.capacity,
            "current_size": len(self.cache),
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": round(hit_rate, 4)
        }

    # --------------------------------------------------
    # CLEAR CACHE
    # --------------------------------------------------

    def clear(self):

        self.cache.clear()

        self.hits = 0
        self.misses = 0
        self.evictions = 0