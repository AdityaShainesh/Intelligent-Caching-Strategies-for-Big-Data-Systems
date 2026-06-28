import os
import time
import pandas as pd
import random

from src.data_loader import create_spark_session, load_tpch_table, register_views
from src.workload_generator import generate_workload

from src.cache.no_cache import NoCache
from src.cache.fifo_cache import FIFOCache
from src.cache.lru_cache import LRUCache

from src.query_executor import QueryExecutor


# --------------------------------------------------
# CONFIGURATION (IMPORTANT FOR ML QUALITY )
# --------------------------------------------------

# NUM_QUERIES = 10          # base workload size
# REPEAT_FACTOR = 2           # repetition for cache learning
# CACHE_SIZE = 2             # realistic cache size


NUM_QUERIES = 2000          # base workload size
REPEAT_FACTOR = 5           # repetition for cache learning
CACHE_SIZE = 50             # realistic cache size

OUTPUT_DIR = "logs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_SEED = 42
random.seed(RANDOM_SEED)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("[STEP 1] Starting Spark session...")
spark = create_spark_session()

print("[STEP 2] Loading TPC-H tables...")
customer_df = load_tpch_table(spark, "customer")
orders_df = load_tpch_table(spark, "orders")
lineitem_df = load_tpch_table(spark, "lineitem")

register_views({
    "customer": customer_df,
    "orders": orders_df,
    "lineitem": lineitem_df
})


# --------------------------------------------------
# GENERATE WORKLOAD (IMPORTANT FIX)
# --------------------------------------------------

print("[STEP 3] Generating workload...")

base_workload = generate_workload(NUM_QUERIES)

# REPEAT workload to create cache-access patterns
workload = base_workload * REPEAT_FACTOR

# shuffle to avoid strict ordering bias
random.shuffle(workload)

workload_df = pd.DataFrame(workload)

print(f"[INFO] Final workload size: {len(workload_df)}")


# --------------------------------------------------
# EXECUTION FUNCTION (APPEND MODE FIXED)
# --------------------------------------------------

def run_experiment(cache_name, cache_obj):

    print(f"\n[RUNNING] {cache_name}")

    executor = QueryExecutor(spark, cache_obj)

    start = time.time()

    raw_results = executor.execute_workload(workload_df.to_dict("records"))

    end = time.time()

    results_df = pd.DataFrame(raw_results)

    results_df["total_runtime_sec"] = end - start
    results_df["cache_type"] = cache_name

    # --------------------------------------------------
    # APPEND MODE (IMPORTANT FIX)
    # --------------------------------------------------

    output_path = os.path.join(OUTPUT_DIR, f"{cache_name}_logs.csv")

    if os.path.exists(output_path):
        existing = pd.read_csv(output_path)
        results_df = pd.concat([existing, results_df], ignore_index=True)

    results_df.to_csv(output_path, index=False)

    print(f"[DONE] {cache_name} saved to {output_path}")
    print(f"[TIME] Total runtime: {end - start:.2f} sec")

    return results_df


# --------------------------------------------------
# RUN ALL STRATEGIES
# --------------------------------------------------

nocache_results = run_experiment("nocache", NoCache())
fifo_results = run_experiment("fifo", FIFOCache(capacity=CACHE_SIZE))
lru_results  = run_experiment("lru", LRUCache(capacity=CACHE_SIZE))


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n========== SUMMARY ==========")

for name, df in [
    ("NoCache", nocache_results),
    ("FIFO", fifo_results),
    ("LRU", lru_results)
]:
    avg_latency = df["latency"].mean()
    hit_rate = df["cache_hit"].mean()

    print(f"{name}:")
    print(f"  Avg Latency: {avg_latency:.4f}")
    print(f"  Cache Hit Rate: {hit_rate:.4f}")

print("\nAll logs generated successfully.")