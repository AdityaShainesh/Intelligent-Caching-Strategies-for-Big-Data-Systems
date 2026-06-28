# Intelligent Caching Strategies for Big Data Systems

Predictive query-result caching for Spark SQL analytical workloads. Instead of classic
single-signal eviction rules (FIFO / LRU / LFU), this project learns **which query
results are worth caching** from execution history, and compares an ML-driven policy
against the classics.

## Idea

Analytical SQL queries on large data (Apache Spark over TPC-H) are expensive, and many
repeat. Caching results avoids recomputation, but cache capacity is limited — so the
real lever is **what to evict**. We log rich features per query, train models to predict
**reuse** and **cost**, and cache by `value = P(reused soon) × cost`.

## Repository layout

```
src/
  data_loader.py            # Spark session + TPC-H table loading
  workload_generator.py     # query workloads (i.i.d. and locality-aware)
  query_executor.py         # runs queries, logs ~18 features per query
  cache/                    # NoCache, FIFO, LRU strategies
  ml/
    feature_engineering.py  # reuse label, leakage control, time-aware split
    train_xgboost.py        # XGBoost reuse classifier
    cache_value_model.py    # XGBoost cost model + caching-priority ranking
generate_ml_logs.py         # end-to-end Spark run -> logs/
ui/dashboard.html           # interactive in-browser cache simulator
logs/                       # generated feature logs
results/                    # trained models + JSON reports
```

## Requirements

- Python 3.11, Java 17 (Spark 3.5 requirement)
- `pip install -r requirements.txt`
- TPC-H `.tbl` files in `data/raw/` (excluded from git — regenerate locally)

## Run

```bash
# 1. Generate feature logs from Spark (regenerates logs/)
python generate_ml_logs.py

# 2. Train the models
python -m src.ml.train_xgboost
python -m src.ml.cache_value_model

# 3. Open the interactive dashboard
ui/dashboard.html
```

## Method notes

- **Features (14 used):** temporal (`query_frequency`, `time_since_last_use`),
  complexity (`join_count`, `aggregation_count`, `filter_count`, `query_length`),
  cost (`latency`, `rows_returned`), cache-state and resource signals.
- **Label:** `will_be_reused` within a lookahead window; `cache_hit` and other leakage
  columns are dropped; train/test split is **time-aware** to prevent future leakage.
- **Models:** XGBoost classifier (reuse) + XGBoost regressor (cost).
- **Dashboard ML policy:** the optimal reuse-aware policy (Belady/MIN with cost-aware
  tiebreak) — the upper bound a trained predictor approaches.

## Key finding

A *memoryless* (i.i.d.) workload yields an unlearnable reuse signal (ROC-AUC ≈ 0.54).
Injecting **temporal locality** and **popularity skew** restores learnable structure:
classic strategies separate (LRU > FIFO under cache pressure), reuse becomes predictable,
and query cost is strongly learnable. Predictability is a property of the *workload*, not
just the model.
