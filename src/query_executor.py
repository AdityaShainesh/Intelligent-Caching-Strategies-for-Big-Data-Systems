import os
import re
import time

import psutil


class QueryExecutor:
    """
    Executes a workload of SQL queries against Spark while logging a rich set
    of features for ML-based predictive caching.

    The executor keeps lightweight state across the workload so it can compute
    temporal features (query frequency, time since last use) that are only
    knowable at the moment a query arrives -- i.e. without leaking the future.
    """

    def __init__(self, spark, cache=None):

        self.spark = spark
        self.cache = cache

        # --------------------------------------------------
        # CROSS-QUERY STATE (for temporal features)
        # --------------------------------------------------

        # How many times each distinct query string has been seen so far.
        self._query_counts = {}

        # Wall-clock time the query string was last executed.
        self._last_seen = {}

        # Cache a handle to this process for memory sampling.
        self._proc = psutil.Process(os.getpid())

        # Prime cpu_percent so the first real sample is meaningful.
        psutil.cpu_percent(interval=None)

    # --------------------------------------------------
    # STATIC QUERY-COMPLEXITY FEATURES
    # --------------------------------------------------

    @staticmethod
    def _complexity_features(query):

        q = query.lower()

        join_count = len(re.findall(r"\bjoin\b", q))

        aggregation_count = (
            len(re.findall(r"\bsum\b", q))
            + len(re.findall(r"\bavg\b", q))
            + len(re.findall(r"\bcount\b", q))
            + len(re.findall(r"\bgroup\s+by\b", q))
        )

        filter_count = (
            len(re.findall(r"\bwhere\b", q))
            + len(re.findall(r"\band\b", q))
            + len(re.findall(r"\bor\b", q))
        )

        return {
            "query_length": len(query),
            "join_count": join_count,
            "aggregation_count": aggregation_count,
            "filter_count": filter_count,
        }

    # --------------------------------------------------
    # CACHE-STATE FEATURES
    # --------------------------------------------------

    def _cache_features(self):

        capacity = getattr(self.cache, "capacity", 0) if self.cache else 0

        # NoCache has no backing dict; treat as empty.
        backing = getattr(self.cache, "cache", {}) if self.cache else {}
        size = len(backing)

        fill_ratio = (size / capacity) if capacity else 0.0

        return {
            "cache_size": size,
            "cache_capacity": capacity,
            "cache_fill_ratio": fill_ratio,
        }

    # --------------------------------------------------
    # RESOURCE FEATURES
    # --------------------------------------------------

    def _resource_features(self):

        mem_mb = self._proc.memory_info().rss / (1024 * 1024)
        cpu = psutil.cpu_percent(interval=None)

        return {
            "memory_usage_mb": mem_mb,
            "cpu_usage_percent": cpu,
        }

    # --------------------------------------------------
    # EXECUTE SINGLE QUERY
    # --------------------------------------------------

    def execute_query(self, query_info):

        query = query_info["query"]

        now = time.time()

        # ------------------------------------------
        # TEMPORAL FEATURES (computed BEFORE updating state)
        # ------------------------------------------

        frequency = self._query_counts.get(query, 0) + 1

        if query in self._last_seen:
            time_since_last_use = now - self._last_seen[query]
        else:
            time_since_last_use = -1.0  # sentinel: never seen before

        # Update state for the next occurrence.
        self._query_counts[query] = frequency
        self._last_seen[query] = now

        # ------------------------------------------
        # CHECK CACHE
        # ------------------------------------------

        start_time = time.time()
        cache_hit = False

        if self.cache is not None:

            cached_result = self.cache.get(query)

            if cached_result is not None:

                cache_hit = True
                latency = time.time() - start_time
                rows_returned = len(cached_result)

                return self._build_record(
                    query_info, query, now, frequency, time_since_last_use,
                    latency, cache_hit, rows_returned
                )

        # ------------------------------------------
        # EXECUTE QUERY IN SPARK
        # ------------------------------------------

        result_df = self.spark.sql(query)
        result = result_df.collect()

        # ------------------------------------------
        # STORE IN CACHE
        # ------------------------------------------

        if self.cache is not None:
            self.cache.put(query, result)

        latency = time.time() - start_time
        rows_returned = len(result)

        return self._build_record(
            query_info, query, now, frequency, time_since_last_use,
            latency, cache_hit, rows_returned
        )

    # --------------------------------------------------
    # BUILD A SINGLE LOG RECORD
    # --------------------------------------------------

    def _build_record(
        self, query_info, query, execution_time, frequency,
        time_since_last_use, latency, cache_hit, rows_returned
    ):

        record = {
            "query_id": query_info["query_id"],
            "template_name": query_info["template_name"],
            "query": query,

            # Outcome metrics
            "latency": latency,
            "cache_hit": cache_hit,
            "rows_returned": rows_returned,

            # Temporal features
            "execution_time": execution_time,
            "query_frequency": frequency,
            "time_since_last_use": time_since_last_use,
        }

        record.update(self._complexity_features(query))
        record.update(self._cache_features())
        record.update(self._resource_features())

        return record

    # --------------------------------------------------
    # EXECUTE WORKLOAD
    # --------------------------------------------------

    def execute_workload(self, workload):

        results = []

        total = len(workload)

        for i, query_info in enumerate(workload):

            if (i + 1) % 100 == 0 or i == 0:
                print(f"[INFO] Executing Query {i+1}/{total}")

            result = self.execute_query(query_info)

            results.append(result)

        return results
