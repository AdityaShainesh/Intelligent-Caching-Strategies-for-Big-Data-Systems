from pathlib import Path
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.types import *


# --------------------------------------------------
# PROJECT ROOT
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------
# CREATE SPARK SESSION
# --------------------------------------------------

def create_spark_session() -> SparkSession:

    spark = (
        SparkSession.builder
        .appName("BigDataCacheOptimizer")
        .master("local[*]")
        .config("spark.driver.memory", "8g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

    return spark


# --------------------------------------------------
# TPC-H TABLE SCHEMAS
# --------------------------------------------------

TPC_H_SCHEMAS = {

    "customer": StructType([
        StructField("c_custkey", IntegerType(), True),
        StructField("c_name", StringType(), True),
        StructField("c_address", StringType(), True),
        StructField("c_nationkey", IntegerType(), True),
        StructField("c_phone", StringType(), True),
        StructField("c_acctbal", DoubleType(), True),
        StructField("c_mktsegment", StringType(), True),
        StructField("c_comment", StringType(), True)
    ]),

    "orders": StructType([
        StructField("o_orderkey", IntegerType(), True),
        StructField("o_custkey", IntegerType(), True),
        StructField("o_orderstatus", StringType(), True),
        StructField("o_totalprice", DoubleType(), True),
        StructField("o_orderdate", StringType(), True),
        StructField("o_orderpriority", StringType(), True),
        StructField("o_clerk", StringType(), True),
        StructField("o_shippriority", IntegerType(), True),
        StructField("o_comment", StringType(), True)
    ]),

    "lineitem": StructType([
        StructField("l_orderkey", IntegerType(), True),
        StructField("l_partkey", IntegerType(), True),
        StructField("l_suppkey", IntegerType(), True),
        StructField("l_linenumber", IntegerType(), True),
        StructField("l_quantity", DoubleType(), True),
        StructField("l_extendedprice", DoubleType(), True),
        StructField("l_discount", DoubleType(), True),
        StructField("l_tax", DoubleType(), True),
        StructField("l_returnflag", StringType(), True),
        StructField("l_linestatus", StringType(), True),
        StructField("l_shipdate", StringType(), True),
        StructField("l_commitdate", StringType(), True),
        StructField("l_receiptdate", StringType(), True),
        StructField("l_shipinstruct", StringType(), True),
        StructField("l_shipmode", StringType(), True),
        StructField("l_comment", StringType(), True)
    ])
}


# --------------------------------------------------
# LOAD TPC-H TABLE
# --------------------------------------------------

def load_tpch_table(
    spark: SparkSession,
    table_name: str,
    base_path: str = "data/raw"
) -> DataFrame:

    if table_name not in TPC_H_SCHEMAS:
        raise ValueError(f"Schema for table '{table_name}' not found.")

    print(f"[INFO] Loading table: {table_name}")

    schema = TPC_H_SCHEMAS[table_name]

    full_path = PROJECT_ROOT / base_path / f"{table_name}.tbl"

    print(f"[INFO] Reading from: {full_path}")

    df = (
        spark.read
        .option("delimiter", "|")
        .option("header", "false")
        .option("ignoreTrailingWhiteSpace", "true")
        .schema(schema)
        .csv(str(full_path))
    )

    if len(df.columns) > len(schema.fields):
        df = df.select(df.columns[:len(schema.fields)])

    print(f"[INFO] Successfully loaded: {table_name}")

    return df


# --------------------------------------------------
# REGISTER SQL VIEWS
# --------------------------------------------------

def register_views(tables: dict):

    for name, df in tables.items():
        df.createOrReplaceTempView(name)

    print("[INFO] All SQL temp views registered.")