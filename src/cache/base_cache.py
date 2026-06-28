"""
base_cache.py

Abstract cache interface for all cache implementations.
Every cache strategy should inherit from BaseCache.
"""

from abc import ABC, abstractmethod


class BaseCache(ABC):

    def __init__(self, capacity=100):
        """
        Args:
            capacity (int): Maximum number of queries the cache can store
        """
        self.capacity = capacity

    @abstractmethod
    def get(self, query):
        """
        Retrieve cached result.

        Args:
            query (str): SQL query string

        Returns:
            Cached result if found, else None
        """
        pass

    @abstractmethod
    def put(self, query, result):
        """
        Store query result in cache.

        Args:
            query (str): SQL query string
            result: Query execution result
        """
        pass

    @abstractmethod
    def contains(self, query):
        """
        Check whether query exists in cache.

        Args:
            query (str): SQL query string

        Returns:
            bool
        """
        pass

    @abstractmethod
    def stats(self):
        """
        Return cache statistics.

        Returns:
            dict
        """
        pass

    @abstractmethod
    def clear(self):
        """
        Clear cache contents.
        """
        pass