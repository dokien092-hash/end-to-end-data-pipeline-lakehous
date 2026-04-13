"""
Spark job: Raw NYC taxi trips -> Iceberg (MinIO warehouse)

Target table (aligned with project schema):
- iceberg.nyc_taxi.trips_v2

Input:
- TLC parquet (yellow_tripdata_*.parquet) OR project JSON export (array JSON)
"""

import os
import sys

try:
    from pyspark.sql import SparkSession
    from pyspark.sql.functions import col, current_timestamp, year, month, dayofmonth, lit, to_timestamp
    from pyspark.sql.types import *  # noqa: F403
except ImportError:
    print("PySpark not available in this environment")
    # For linting purposes when PySpark is not installed

def create_spark_session():
    """Create Spark session (Iceberg configs are passed via spark-submit in Airflow)."""
    return SparkSession.builder \
        .appName("NYC Taxi to Iceberg ETL") \
        .getOrCreate()

def create_iceberg_tables(spark):
    """Create Iceberg tables if they don't exist"""
    
    # Create database if not exists
    spark.sql("CREATE DATABASE IF NOT EXISTS iceberg.nyc_taxi")
    
    # trips_v2 schema aligned with Postgres taxi.trips_v2 + ClickHouse taxi_db.trips
    trips_table_sql = """
    CREATE TABLE IF NOT EXISTS iceberg.nyc_taxi.trips_v2 (
        vendor_id int,
        pickup_datetime timestamp,
        dropoff_datetime timestamp,
        passenger_count int,
        trip_distance double,
        rate_code_id int,
        store_and_fwd_flag string,
        pu_location_id int,
        do_location_id int,
        payment_type int,
        fare_amount double,
        extra double,
        mta_tax double,
        tip_amount double,
        tolls_amount double,
        improvement_surcharge double,
        total_amount double,
        congestion_surcharge double,
        airport_fee double,
        cbd_congestion_fee double,
        load_date timestamp,
        year int,
        month int,
        day int
    ) USING iceberg
    PARTITIONED BY (year, month)
    TBLPROPERTIES (
        'write.format.default'='parquet',
        'write.parquet.compression-codec'='zstd'
    )
    """
    
    try:
        spark.sql(trips_table_sql)
        print("Created/verified trips_v2 table")
    except Exception as e:
        print(f"Error creating trips_v2 table: {e}")
        raise


def _read_raw(spark, input_path: str):
    if input_path.endswith(".parquet"):
        return spark.read.parquet(input_path), "parquet"
    if input_path.endswith(".json"):
        return spark.read.option("multiline", "true").json(input_path), "json"
    raise ValueError(f"Unsupported input format: {input_path}")


def _normalize_to_trips_v2(df, source_format: str):
    # Basic filters
    if source_format == "parquet":
        # TLC columns
        df = (
            df.filter(col("tpep_pickup_datetime").isNotNull())
            .filter(col("tpep_dropoff_datetime").isNotNull())
            .filter(col("trip_distance") > 0)
            .filter(col("fare_amount") > 0)
            .filter(col("total_amount") > 0)
        )
        df = (
            df.withColumnRenamed("VendorID", "vendor_id")
            .withColumnRenamed("tpep_pickup_datetime", "pickup_datetime")
            .withColumnRenamed("tpep_dropoff_datetime", "dropoff_datetime")
            .withColumnRenamed("RatecodeID", "rate_code_id")
            .withColumnRenamed("PULocationID", "pu_location_id")
            .withColumnRenamed("DOLocationID", "do_location_id")
        )
        # some TLC datasets use Airport_fee casing; keep airport_fee default if missing
        if "cbd_congestion_fee" not in df.columns:
            df = df.withColumn("cbd_congestion_fee", lit(0.0))
    else:
        # Project JSON export
        df = (
            df.filter(col("pickup_datetime").isNotNull())
            .filter(col("dropoff_datetime").isNotNull())
            .filter(col("trip_distance") > 0)
            .filter(col("fare_amount") > 0)
            .filter(col("total_amount") > 0)
        )
        df = (
            df.withColumn("pickup_datetime", to_timestamp(col("pickup_datetime")))
            .withColumn("dropoff_datetime", to_timestamp(col("dropoff_datetime")))
            .withColumn("rate_code_id", lit(1))
            .withColumn("store_and_fwd_flag", lit("N"))
            .withColumn("payment_type", lit(1))
            .withColumn("extra", lit(0.0))
            .withColumn("mta_tax", lit(0.0))
            .withColumn("tolls_amount", lit(0.0))
            .withColumn("improvement_surcharge", lit(0.3))
            .withColumn("congestion_surcharge", lit(0.0))
            .withColumn("airport_fee", lit(0.0))
            .withColumn("cbd_congestion_fee", lit(0.0))
        )
        # Normalize pickup/dropoff location naming
        if "pu_location_id" not in df.columns and "pickup_location_id" in df.columns:
            df = df.withColumnRenamed("pickup_location_id", "pu_location_id")
        if "do_location_id" not in df.columns and "dropoff_location_id" in df.columns:
            df = df.withColumnRenamed("dropoff_location_id", "do_location_id")
        if "pu_location_id" not in df.columns:
            df = df.withColumn("pu_location_id", lit(0))
        if "do_location_id" not in df.columns:
            df = df.withColumn("do_location_id", lit(0))

    # Fill required columns that may be missing depending on source
    if "store_and_fwd_flag" not in df.columns:
        df = df.withColumn("store_and_fwd_flag", lit("N"))
    if "payment_type" not in df.columns:
        df = df.withColumn("payment_type", lit(0))
    if "extra" not in df.columns:
        df = df.withColumn("extra", lit(0.0))
    if "mta_tax" not in df.columns:
        df = df.withColumn("mta_tax", lit(0.0))
    if "tip_amount" not in df.columns:
        df = df.withColumn("tip_amount", lit(0.0))
    if "tolls_amount" not in df.columns:
        df = df.withColumn("tolls_amount", lit(0.0))
    if "improvement_surcharge" not in df.columns:
        df = df.withColumn("improvement_surcharge", lit(0.0))
    if "congestion_surcharge" not in df.columns:
        df = df.withColumn("congestion_surcharge", lit(0.0))
    if "airport_fee" not in df.columns:
        df = df.withColumn("airport_fee", lit(0.0))

    df = (
        df.withColumn("load_date", current_timestamp())
        .withColumn("year", year(col("pickup_datetime")))
        .withColumn("month", month(col("pickup_datetime")))
        .withColumn("day", dayofmonth(col("pickup_datetime")))
        .filter(col("pickup_datetime").isNotNull())
    )
    return df

def process_taxi_data(spark, input_path):
    """Process raw taxi data and append to Iceberg trips_v2."""
    print(f"Reading data from: {input_path}")
    df, source_format = _read_raw(spark, input_path)

    # Disk-friendly limit for demos: cap number of rows written to Iceberg.
    # Keep default small so the warehouse doesn't explode right before a report.
    max_rows = int(os.getenv("ICEBERG_MAX_ROWS", "200000"))
    if max_rows > 0:
        df = df.limit(max_rows)
    
    print(f"Raw data count (capped): {df.count()}")
    df.printSchema()

    processed_df = _normalize_to_trips_v2(df, source_format)

    final_df = processed_df.select(
        "vendor_id",
        "pickup_datetime",
        "dropoff_datetime", 
        "passenger_count",
        "trip_distance",
        "rate_code_id",
        "store_and_fwd_flag",
        "pu_location_id",
        "do_location_id",
        "payment_type",
        "fare_amount",
        "extra",
        "mta_tax",
        "tip_amount",
        "tolls_amount",
        "improvement_surcharge",
        "total_amount",
        "congestion_surcharge",
        "airport_fee",
        "cbd_congestion_fee",
        "load_date",
        "year",
        "month",
        "day"
    )
    
    print(f"Processed data count: {final_df.count()}")
    
    # Append into Iceberg (raw ingest). Downstream jobs can compact/dedupe if needed.
    final_df.writeTo("iceberg.nyc_taxi.trips_v2") \
        .option("merge-schema", "true") \
        .append()
    
    print("Successfully wrote data to Iceberg table")
    
    # Show some statistics
    spark.sql("""
        SELECT 
            year,
            month,
            count(*) as trip_count,
            avg(trip_distance) as avg_distance,
            avg(total_amount) as avg_amount
        FROM iceberg.nyc_taxi.trips_v2
        WHERE load_date >= current_date()
        GROUP BY year, month
        ORDER BY year DESC, month DESC
    """).show()

def create_aggregated_tables(spark):
    """Create a simple daily summary table for quick sanity-checks."""
    
    # Daily summary table
    daily_summary_sql = """
    CREATE OR REPLACE TABLE iceberg.nyc_taxi.daily_summary
    USING iceberg
    PARTITIONED BY (year, month)
    AS
    SELECT 
        date(pickup_datetime) as trip_date,
        year(pickup_datetime) as year,
        month(pickup_datetime) as month,
        count(*) as total_trips,
        sum(passenger_count) as total_passengers,
        avg(trip_distance) as avg_trip_distance,
        avg(fare_amount) as avg_fare_amount,
        avg(tip_amount) as avg_tip_amount,
        avg(total_amount) as avg_total_amount,
        max(load_date) as last_updated
    FROM iceberg.nyc_taxi.trips_v2
    WHERE date(pickup_datetime) = current_date()
    GROUP BY date(pickup_datetime), year(pickup_datetime), month(pickup_datetime)
    """
    
    try:
        spark.sql(daily_summary_sql)
        print("Created daily summary table")
    except Exception as e:
        print(f"Error creating daily summary: {e}")

def main():
    """Main function"""
    if len(sys.argv) != 2:
        print("Usage: nyc_taxi_to_iceberg.py <input_path.(parquet|json)>")
        sys.exit(1)
    
    input_path = sys.argv[1]
    
    # Create Spark session
    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")
    
    try:
        # Create tables
        create_iceberg_tables(spark)
        
        # Process data
        process_taxi_data(spark, input_path)
        
        # Create aggregated tables
        create_aggregated_tables(spark)
        
        print("ETL job completed successfully!")
        
    except Exception as e:
        print(f"Error in ETL job: {e}")
        raise
    finally:
        spark.stop()

if __name__ == "__main__":
    main()
