#!/usr/bin/env python3
"""
Spark job: Iceberg -> ClickHouse sync

Source (Iceberg/MinIO):
- iceberg.nyc_taxi.trips_v2

Target (ClickHouse):
- taxi_db.trips

Usage:
- iceberg_to_clickhouse.py [last_sync_timestamp]
  - if last_sync_timestamp is provided: sync only pickup_datetime > timestamp
  - else: full sync (append)
"""

import sys
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, isnan, lit, to_timestamp


def create_spark_session():
    """Create Spark session (catalog + jars are ideally provided via spark-submit)."""
    spark = SparkSession.builder \
        .appName("IcebergToClickHouse") \
        .config("spark.sql.catalog.spark_catalog", "org.apache.iceberg.spark.SparkSessionCatalog") \
        .config("spark.sql.catalog.spark_catalog.type", "hive") \
        .config("spark.sql.catalog.iceberg", "org.apache.iceberg.spark.SparkCatalog") \
        .config("spark.sql.catalog.iceberg.type", "hadoop") \
        .config("spark.sql.catalog.iceberg.warehouse", "s3a://lakehouse/warehouse") \
        .config("spark.sql.extensions", "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions") \
        .config("spark.hadoop.fs.s3a.endpoint", "http://minio:9000") \
        .config("spark.hadoop.fs.s3a.access.key", "admin") \
        .config("spark.hadoop.fs.s3a.secret.key", "password") \
        .config("spark.hadoop.fs.s3a.path.style.access", "true") \
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem") \
        .getOrCreate()
    
    return spark


def sync_trips_to_clickhouse(spark, last_sync_timestamp=None):
    """
    Sync trips data from Iceberg to ClickHouse.
    
    Args:
        spark: SparkSession
        last_sync_timestamp: Optional datetime string to sync only newer data
    """
    print("Reading trips data from Iceberg...")
    
    # Read from Iceberg
    if last_sync_timestamp:
        last_sync_ts = to_timestamp(lit(str(last_sync_timestamp)))
        trips_df = spark.read \
            .format("iceberg") \
            .load("iceberg.nyc_taxi.trips_v2") \
            .filter(col("pickup_datetime") > last_sync_ts)
    else:
        # Full sync: no cutoff filter here; incremental mode should pass last_sync_timestamp.
        trips_df = spark.read \
            .format("iceberg") \
            .load("iceberg.nyc_taxi.trips_v2")
    
    if trips_df.count() == 0:
        print("No new trips to sync")
        return
    
    print(f"Found {trips_df.count():,} trips to sync")
    
    # Transform data to match ClickHouse schema
    cols = set(trips_df.columns)
    def _c(name: str, default):
        return col(name) if name in cols else lit(default)

    trips_ch = trips_df.select(
        _c("vendor_id", 0).cast("int").alias("vendor_id"),
        col("pickup_datetime").cast("timestamp").alias("pickup_datetime"),
        col("dropoff_datetime").cast("timestamp").alias("dropoff_datetime"),
        when(_c("passenger_count", 0).isNull() | isnan(_c("passenger_count", 0)), 0)
            .otherwise(_c("passenger_count", 0).cast("int")).alias("passenger_count"),
        when(_c("trip_distance", 0.0).isNull() | isnan(_c("trip_distance", 0.0)), 0.0)
            .otherwise(_c("trip_distance", 0.0).cast("float")).alias("trip_distance"),
        when(_c("rate_code_id", 0).isNull() | isnan(_c("rate_code_id", 0)), 0)
            .otherwise(_c("rate_code_id", 0).cast("int")).alias("rate_code_id"),
        when(_c("store_and_fwd_flag", "").isNull(), "")
            .otherwise(_c("store_and_fwd_flag", "").cast("string")).alias("store_and_fwd_flag"),
        when(_c("pu_location_id", 0).isNull() | isnan(_c("pu_location_id", 0)), 0)
            .otherwise(_c("pu_location_id", 0).cast("int")).alias("pu_location_id"),
        when(_c("do_location_id", 0).isNull() | isnan(_c("do_location_id", 0)), 0)
            .otherwise(_c("do_location_id", 0).cast("int")).alias("do_location_id"),
        when(_c("payment_type", 0).isNull() | isnan(_c("payment_type", 0)), 0)
            .otherwise(_c("payment_type", 0).cast("int")).alias("payment_type"),
        when(_c("fare_amount", 0.0).isNull() | isnan(_c("fare_amount", 0.0)), 0.0)
            .otherwise(_c("fare_amount", 0.0).cast("float")).alias("fare_amount"),
        when(_c("extra", 0.0).isNull() | isnan(_c("extra", 0.0)), 0.0)
            .otherwise(_c("extra", 0.0).cast("float")).alias("extra"),
        when(_c("mta_tax", 0.0).isNull() | isnan(_c("mta_tax", 0.0)), 0.0)
            .otherwise(_c("mta_tax", 0.0).cast("float")).alias("mta_tax"),
        when(_c("tip_amount", 0.0).isNull() | isnan(_c("tip_amount", 0.0)), 0.0)
            .otherwise(_c("tip_amount", 0.0).cast("float")).alias("tip_amount"),
        when(_c("tolls_amount", 0.0).isNull() | isnan(_c("tolls_amount", 0.0)), 0.0)
            .otherwise(_c("tolls_amount", 0.0).cast("float")).alias("tolls_amount"),
        when(_c("improvement_surcharge", 0.0).isNull() | isnan(_c("improvement_surcharge", 0.0)), 0.0)
            .otherwise(_c("improvement_surcharge", 0.0).cast("float")).alias("improvement_surcharge"),
        when(_c("total_amount", 0.0).isNull() | isnan(_c("total_amount", 0.0)), 0.0)
            .otherwise(_c("total_amount", 0.0).cast("float")).alias("total_amount"),
        when(_c("congestion_surcharge", 0.0).isNull() | isnan(_c("congestion_surcharge", 0.0)), 0.0)
            .otherwise(_c("congestion_surcharge", 0.0).cast("float")).alias("congestion_surcharge"),
        when(_c("airport_fee", 0.0).isNull() | isnan(_c("airport_fee", 0.0)), 0.0)
            .otherwise(_c("airport_fee", 0.0).cast("float")).alias("airport_fee"),
        when(_c("cbd_congestion_fee", 0.0).isNull() | isnan(_c("cbd_congestion_fee", 0.0)), 0.0)
            .otherwise(_c("cbd_congestion_fee", 0.0).cast("float")).alias("cbd_congestion_fee"),
    )
    
    # Write to ClickHouse
    print("Writing to ClickHouse...")
    trips_ch.write \
        .format("jdbc") \
        .option("url", "jdbc:clickhouse://clickhouse:8123/taxi_db") \
        .option("driver", "com.clickhouse.jdbc.ClickHouseDriver") \
        .option("dbtable", "trips") \
        .option("user", "default") \
        .option("password", "clickhouse") \
        .option("batchsize", "50000") \
        .mode("append") \
        .save()
    
    print("✓ Successfully synced trips to ClickHouse")


def main():
    """Main entry point"""
    spark = create_spark_session()
    
    # Get last sync timestamp from command line args if provided
    last_sync = sys.argv[1] if len(sys.argv) > 1 else None
    
    try:
        sync_trips_to_clickhouse(spark, last_sync)
    except Exception as e:
        print(f"Error syncing to ClickHouse: {e}")
        raise
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
