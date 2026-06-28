QUERY_TEMPLATES = [

    {
        "id": 1,
        "name": "high_value_orders",
        "weight": 40,
        "sql": """
            SELECT COUNT(*)
            FROM orders
            WHERE o_totalprice > {}
        """,
        "params": [100000, 200000, 300000]
    },

    {
        "id": 2,
        "name": "customer_spending",
        "weight": 30,
        "sql": """
            SELECT
                o_custkey,
                SUM(o_totalprice) as spending
            FROM orders
            GROUP BY o_custkey
            ORDER BY spending DESC
            LIMIT {}
        """,
        "params": [10, 20, 50]
    },

    {
        "id": 3,
        "name": "customer_order_join",
        "weight": 20,
        "sql": """
            SELECT
                c.c_name,
                SUM(o.o_totalprice)
            FROM customer c
            JOIN orders o
            ON c.c_custkey = o.o_custkey
            GROUP BY c.c_name
            LIMIT {}
        """,
        "params": [10, 20]
    },

    {
        "id": 4,
        "name": "lineitem_analysis",
        "weight": 10,
        "sql": """
            SELECT
                l_returnflag,
                AVG(l_quantity)
            FROM lineitem
            GROUP BY l_returnflag
        """,
        "params": [1]
    }
]


import random
from collections import deque


def generate_workload(num_queries=1000):

    workload = []

    weights = [q["weight"] for q in QUERY_TEMPLATES]

    for _ in range(num_queries):

        template = random.choices(
            QUERY_TEMPLATES,
            weights=weights
        )[0]

        param = random.choice(template["params"])

        query = template["sql"].format(param)

        workload.append({
            "query_id": template["id"],
            "template_name": template["name"],
            "query": query
        })

    return workload


# ==================================================================
# LOCALITY-AWARE WORKLOAD
# ==================================================================
#
# The plain generate_workload() above samples queries i.i.d. and is meant to
# be shuffled, which produces a MEMORYLESS stream -- reuse is then unpredictable
# and an ML cache model cannot beat the base rate.
#
# generate_locality_workload() instead produces a stream with realistic
# structure that an ML model CAN learn:
#
#   * Temporal locality -- with probability p_repeat the next query is drawn
#     from a small "recently used" window, so recently seen queries are likely
#     to recur soon (gives `time_since_last_use` real predictive power).
#   * Popularity skew (Zipf) -- within each template some parameter values are
#     far more common than others (gives `query_frequency` predictive power).
#   * Many distinct queries -- ~43 variants, so a small cache cannot hold them
#     all and the "what to keep / evict" decision becomes non-trivial.
#
# IMPORTANT: do NOT shuffle the result -- shuffling destroys the locality.

# Expanded catalog: each template gets many parameter values. Note template 4
# now has a WHERE filter so it yields several distinct queries instead of one.
_LOCALITY_TEMPLATES = [
    (
        1, "high_value_orders", 40,
        "SELECT COUNT(*) FROM orders WHERE o_totalprice > {}",
        list(range(50000, 500000, 30000)),          # 15 variants
    ),
    (
        2, "customer_spending", 30,
        "SELECT o_custkey, SUM(o_totalprice) AS spending "
        "FROM orders GROUP BY o_custkey ORDER BY spending DESC LIMIT {}",
        [5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200],   # 12 variants
    ),
    (
        3, "customer_order_join", 20,
        "SELECT c.c_name, SUM(o.o_totalprice) FROM customer c "
        "JOIN orders o ON c.c_custkey = o.o_custkey "
        "GROUP BY c.c_name LIMIT {}",
        [5, 10, 15, 20, 25, 50, 75, 100],            # 8 variants
    ),
    (
        4, "lineitem_analysis", 10,
        "SELECT l_returnflag, AVG(l_quantity) FROM lineitem "
        "WHERE l_quantity > {} GROUP BY l_returnflag",
        [1, 5, 10, 15, 20, 25, 30, 40],              # 8 variants
    ),
]


def _build_catalog():
    """Return (entries, weights) with a Zipf popularity skew within templates."""
    entries, weights = [], []
    for qid, name, tweight, sql, params in _LOCALITY_TEMPLATES:
        for rank, p in enumerate(params):
            zipf = 1.0 / (rank + 1)          # first params far more popular
            entries.append({
                "query_id": qid,
                "template_name": name,
                "query": sql.format(p),
            })
            weights.append(tweight * zipf)
    return entries, weights


def generate_locality_workload(
    num_queries=400, p_repeat=0.55, recency=12, seed=None
):
    """
    Generate a request stream with temporal locality + popularity skew.

    Args:
        num_queries: total number of requests to emit (the stream length).
        p_repeat:    probability the next request reuses a recent query.
        recency:     size of the "recently used" window repeats are drawn from.
        seed:        optional RNG seed for reproducibility.

    Returns the workload as a list of dicts (DO NOT shuffle).
    """
    if seed is not None:
        random.seed(seed)

    catalog, weights = _build_catalog()

    recent = deque(maxlen=recency)
    workload = []

    for _ in range(num_queries):
        if recent and random.random() < p_repeat:
            item = random.choice(list(recent))      # temporal locality
        else:
            item = random.choices(catalog, weights=weights)[0]   # popularity
        workload.append(item)
        recent.append(item)

    return workload