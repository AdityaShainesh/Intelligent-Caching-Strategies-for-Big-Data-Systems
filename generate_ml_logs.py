"""
generate_ml_logs.py

Medium-scale workload runner that produces the ML-ready feature logs.

Unlike gen_logs2.py this:
  - writes a single combined CSV (logs/ml_dataset.csv) plus per-strategy CSVs
  - OVERWRITES old logs (never appends a stale schema onto fresh rows)
  - tags every row with cache_type so strategies can be compared
"""

import os
import time
import random

import pandas as pd

from src.data_loader import create_spark_session, load_tpch_table, register_views
from src.workload_generator import generate_locality_workload

from src.cache.no_cache import NoCache
from src.cache.fifo_cache import FIFOCache
from src.cache.lru_cache import LRUCache

from src.query_executor import QueryExecutor


# --------------------------------------------------
# CONFIGURATION (medium scale)
# --------------------------------------------------

NUM_QUERIES = 400        # total requests in the stream
P_REPEAT = 0.55          # temporal-locality strength
RECENCY = 12             # recently-used window repeats are drawn from
CACHE_SIZE = 10          # SMALL vs ~43 distinct queries -> real eviction pressure

OUTPUT_DIR = "logs"
RANDOM_SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)
random.seed(RANDOM_SEED)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("[STEP 1] Starting Spark session...")
spark = create_spark_session()
spark.sparkContext.setLogLevel("ERROR")

print("[STEP 2] Loading TPC-H tables...")
customer_df = load_tpch_table(spark, "customer")
orders_df = load_tpch_table(spark, "orders")
lineitem_df = load_tpch_table(spark, "lineitem")

register_views({
    "customer": customer_df,
    "orders": orders_df,
    "lineitem": lineitem_df,
})


# --------------------------------------------------
# GENERATE WORKLOAD
# --------------------------------------------------

print("[STEP 3] Generating locality-aware workload...")

# NOTE: do NOT shuffle -- the generator already encodes temporal locality and
# shuffling would destroy it. The same fixed stream is replayed for every
# strategy (fair comparison).
workload = generate_locality_workload(
    num_queries=NUM_QUERIES,
    p_repeat=P_REPEAT,
    recency=RECENCY,
    seed=RANDOM_SEED,
)

distinct = len({q["query"] for q in workload})
print(f"[INFO] Workload size: {len(workload)}, distinct queries: {distinct}")


# --------------------------------------------------
# EXECUTION FUNCTION (OVERWRITE MODE)
# --------------------------------------------------

def run_experiment(cache_name, cache_obj):

    print(f"\n[RUNNING] {cache_name}")

    executor = QueryExecutor(spark, cache_obj)

    start = time.time()
    raw_results = executor.execute_workload(workload)
    end = time.time()

    results_df = pd.DataFrame(raw_results)

    # Preserve the original execution order as an explicit feature.
    results_df.insert(0, "request_order", range(len(results_df)))
    results_df["cache_type"] = cache_name
    results_df["total_runtime_sec"] = end - start

    output_path = os.path.join(OUTPUT_DIR, f"{cache_name}_logs.csv")
    results_df.to_csv(output_path, index=False)  # overwrite, clean schema

    print(f"[DONE] {cache_name} saved to {output_path}")
    print(f"[TIME] Total runtime: {end - start:.2f} sec")

    return results_df


# --------------------------------------------------
# RUN ALL STRATEGIES
# --------------------------------------------------

nocache_results = run_experiment("nocache", NoCache())
fifo_results = run_experiment("fifo", FIFOCache(capacity=CACHE_SIZE))
lru_results = run_experiment("lru", LRUCache(capacity=CACHE_SIZE))


# --------------------------------------------------
# COMBINED DATASET
# --------------------------------------------------

combined = pd.concat(
    [nocache_results, fifo_results, lru_results],
    ignore_index=True,
)

combined_path = os.path.join(OUTPUT_DIR, "ml_dataset.csv")
combined.to_csv(combined_path, index=False)
print(f"\n[INFO] Combined dataset saved to {combined_path} ({len(combined)} rows)")


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n========== SUMMARY ==========")

for name, df in [
    ("NoCache", nocache_results),
    ("FIFO", fifo_results),
    ("LRU", lru_results),
]:
    avg_latency = df["latency"].mean()
    hit_rate = df["cache_hit"].mean()

    print(f"{name}:")
    print(f"  Avg Latency: {avg_latency:.4f}")
    print(f"  Cache Hit Rate: {hit_rate:.4f}")

print("\nAll ML logs generated successfully.")

spark.stop()
