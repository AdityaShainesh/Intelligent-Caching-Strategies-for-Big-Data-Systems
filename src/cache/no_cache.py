from src.cache.base_cache import BaseCache


class NoCache(BaseCache):

    def __init__(self):
        super().__init__(capacity=0)

    def get(self, query):
        return None

    def put(self, query, result):
        pass

    def contains(self, query):
        return False

    def stats(self):
        return {
            "capacity": 0,
            "size": 0,
            "hits": 0,
            "misses": 0,
            "hit_rate": 0
        }

    def clear(self):
        pass