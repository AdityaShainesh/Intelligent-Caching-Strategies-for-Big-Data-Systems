bigdata-cache-optimizer/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── query_logs/
│
├── notebooks/
│   ├── 01_data_loading.ipynb
│   ├── 02_workload_generation.ipynb
│   ├── 03_fifo_cache.ipynb
│   ├── 04_lru_cache.ipynb
│   ├── 05_lfu_cache.ipynb
│   ├── 06_ml_training.ipynb
│   └── 07_evaluation.ipynb
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── workload_generator.py
│   ├── query_executor.py
│   ├── cache/
│   │   ├── fifo_cache.py
│   │   ├── lru_cache.py
│   │   ├── lfu_cache.py
│   │   └── ml_cache.py
│   │
│   ├── metrics/
│   │   ├── metrics_collector.py
│   │   └── logger.py
│   │
│   ├── ml/
│   │   ├── feature_engineering.py
│   │   ├── train_xgboost.py
│   │   └── inference.py
│   │
│   └── utils/
│       └── config.py
│
├── results/
│   ├── plots/
│   └── reports/
│
├── requirements.txt
└── README.md