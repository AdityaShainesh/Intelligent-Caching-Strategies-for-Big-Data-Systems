"""
feature_engineering.py

Turns the raw execution logs into a supervised ML dataset for predictive
caching.

Design notes
------------
The decision a predictive cache must make is: "given a query that just
arrived, is it worth caching?" The honest label for that is whether the SAME
query is requested again soon -- i.e. *future reuse*. We therefore build a
`will_be_reused` label by looking ahead in the request sequence.

To avoid label leakage we deliberately EXCLUDE outcome columns that are only
known after the fact or that trivially encode the label:
  - cache_hit  (a hit literally means it was reused & still resident)
  - cache_type / request_order / execution_time (bookkeeping, not predictors)
  - query / template_name text (query_id already identifies the template)

`latency` is kept: it represents the query's execution COST, which is exactly
what makes a query worth caching, and at caching time you know it from the
first execution.
"""

import pandas as pd


# Columns that must never be fed to the model as features.
LEAKAGE_OR_ID_COLUMNS = [
    "query",
    "template_name",
    "cache_type",
    "request_order",
    "execution_time",
    "cache_hit",          # encodes the label
    "total_runtime_sec",  # per-run constant
    "will_be_reused",     # the label itself
]


def load_logs(path):
    """Load a combined or per-strategy log CSV."""
    return pd.read_csv(path)


def add_reuse_label(df, window=50, order_col="request_order"):
    """
    Add a binary `will_be_reused` column.

    For each request, label = 1 if the identical query string reappears within
    the next `window` requests of the SAME strategy's sequence.

    The lookahead is done per cache_type because each strategy replays the
    workload as its own ordered sequence.
    """

    df = df.copy()
    df["will_be_reused"] = 0

    group_keys = ["cache_type"] if "cache_type" in df.columns else [
        lambda _: 0
    ]

    for _, group in df.groupby("cache_type") if "cache_type" in df.columns \
            else [("all", df)]:

        group = group.sort_values(order_col) if order_col in group.columns \
            else group
        queries = group["query"].tolist()
        idx = group.index.tolist()

        n = len(queries)
        for i in range(n):
            future = queries[i + 1: i + 1 + window]
            if queries[i] in future:
                df.at[idx[i], "will_be_reused"] = 1

    return df


def build_feature_matrix(df):
    """
    Return (X, y, feature_names) ready for training.

    Only numeric predictive columns are kept; identifiers and leakage columns
    are dropped.
    """

    if "will_be_reused" not in df.columns:
        raise ValueError("Call add_reuse_label() before build_feature_matrix().")

    y = df["will_be_reused"].astype(int)

    feature_cols = [
        c for c in df.columns
        if c not in LEAKAGE_OR_ID_COLUMNS
    ]

    X = df[feature_cols].copy()

    # Coerce booleans / objects to numeric where possible; drop the rest.
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.dropna(axis=1, how="all").fillna(-1.0)

    return X, y, list(X.columns)


def time_aware_split(df, order_col="request_order", train_frac=0.8):
    """
    Split by request order so the test set is strictly "in the future"
    relative to training -- prevents temporal leakage that a random split
    would introduce.
    """

    if order_col not in df.columns:
        # Fall back to positional split.
        cutoff = int(len(df) * train_frac)
        return df.iloc[:cutoff].copy(), df.iloc[cutoff:].copy()

    threshold = df[order_col].quantile(train_frac)
    train = df[df[order_col] <= threshold].copy()
    test = df[df[order_col] > threshold].copy()
    return train, test
