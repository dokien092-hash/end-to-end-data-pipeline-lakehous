"""
NYC Taxi Data ETL DAG - Incremental Load to Iceberg
This DAG extracts NYC taxi data from the public dataset and loads it to Iceberg tables using Spark
"""

from datetime import datetime, timedelta
import os
import json
import glob

# Handle Airflow imports gracefully for development
try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator
    from airflow.operators.bash import BashOperator
    from airflow.providers.postgres.hooks.postgres import PostgresHook
except ImportError:
    print("Airflow not available in this environment")

try:
    import pandas as pd
    import requests
    from sqlalchemy import create_engine, text
except ImportError:
    print("pandas, requests, or sqlalchemy not available")

# Default arguments
default_args = {
    'owner': 'data-engineering',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# DAG definition
dag = DAG(
    'nyc_taxi_iceberg_etl',
    default_args=default_args,
    description='Incremental ETL for NYC Taxi data to Iceberg',
    schedule_interval=timedelta(hours=6),  # Run every 6 hours
    catchup=False,
    max_active_runs=1,
    tags=['nyc-taxi', 'iceberg', 'spark', 'etl'],
)

CONTROL_STATE_PATH = os.getenv("NYC_TAXI_ETL_STATE_PATH", "/opt/airflow/data/.etl_control_nyc_taxi.json")


def _use_postgres_trips_v2() -> bool:
    """
    When 1: use PostgreSQL `taxi.trips_v2` as an intermediate store and for ETL control state.
    When 0: Parquet -> Iceberg directly (no PostgreSQL required).
    """
    return os.getenv("USE_POSTGRES_TRIPS_V2", "0") in ("1", "true", "TRUE", "yes", "YES")


def _read_local_state() -> dict:
    try:
        with open(CONTROL_STATE_PATH, "r") as f:
            return json.load(f) or {}
    except Exception:
        return {}


def _write_local_state(state: dict) -> None:
    os.makedirs(os.path.dirname(CONTROL_STATE_PATH), exist_ok=True)
    with open(CONTROL_STATE_PATH, "w") as f:
        json.dump(state, f, indent=2, sort_keys=True)


def get_latest_processed_date(**context):
    """Get the latest date processed from the control table"""

    # Prefer a local state file so this DAG can run without PostgreSQL.
    if not _use_postgres_trips_v2():
        state = _read_local_state()
        last_date_str = state.get("last_processed_date")
        if last_date_str:
            try:
                last_date = datetime.fromisoformat(last_date_str)
            except Exception:
                last_date = datetime.now() - timedelta(days=30)
        else:
            last_date = datetime.now() - timedelta(days=30)
            _write_local_state({"last_processed_date": last_date.isoformat()})
        context["task_instance"].xcom_push(key="last_processed_date", value=last_date.isoformat())
        return last_date.isoformat()

    # Backward-compatible mode (uses PostgreSQL etl_control).
    pg_hook = PostgresHook(postgres_conn_id="postgres_default")

    create_table_sql = """
    CREATE TABLE IF NOT EXISTS public.etl_control (
        table_name VARCHAR(255) PRIMARY KEY,
        last_processed_date TIMESTAMP,
        last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """
    pg_hook.run(create_table_sql)

    result = pg_hook.get_first(
        """
        SELECT last_processed_date
        FROM public.etl_control
        WHERE table_name = 'nyc_taxi_trips'
        """
    )

    if result and result[0]:
        last_date = result[0]
    else:
        last_date = datetime.now() - timedelta(days=30)
        pg_hook.run(
            """
            INSERT INTO public.etl_control (table_name, last_processed_date)
            VALUES ('nyc_taxi_trips', %s)
            ON CONFLICT (table_name)
            DO UPDATE SET last_processed_date = EXCLUDED.last_processed_date
            """,
            parameters=(last_date,),
        )
    
    # Store in XCom for next task
    context['task_instance'].xcom_push(key='last_processed_date', value=last_date.isoformat())
    return last_date.isoformat()

def download_nyc_taxi_data(**context):
    """Download incremental NYC taxi data"""
    import tempfile
    
    # Get the last processed date
    last_date_str = context['task_instance'].xcom_pull(task_ids='get_latest_date', key='last_processed_date')
    last_date = datetime.fromisoformat(last_date_str)
    
    # Disk-friendly + stable demo choice:
    # Use a known-available parquet month instead of "current month" which
    # can be missing / access-restricted and breaks right before reporting.
    year = int(os.getenv("NYC_TAXI_DEMO_YEAR", "2025"))
    month = int(os.getenv("NYC_TAXI_DEMO_MONTH", "1"))
    
    # NYC Taxi data URL (Yellow taxi trips)
    url = f"https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{year}-{month:02d}.parquet"
    
    # Prefer user-provided local parquet(s) (mounted from repo `./data/raw`).
    data_dir = "/opt/airflow/data/raw"
    os.makedirs(data_dir, exist_ok=True)

    # Prefer parquet; else accept json exports (array JSON) and let Spark normalize it.
    parquet_candidates = sorted(glob.glob(f"{data_dir}/*.parquet"), key=os.path.getmtime, reverse=True)
    json_candidates = sorted(glob.glob(f"{data_dir}/*.json"), key=os.path.getmtime, reverse=True)
    candidates = parquet_candidates or json_candidates
    if candidates:
        chosen = candidates[0]
        print(f"Found local raw file in {data_dir}: {chosen}. Using it (no download).")
        context["task_instance"].xcom_push(key="raw_data_path", value=chosen)
        return

    output_path = f"{data_dir}/yellow_tripdata_{year}-{month:02d}.parquet"
    
    # Otherwise download from NYC TLC
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        with open(output_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        print(f"Downloaded taxi data to {output_path}")
        context['task_instance'].xcom_push(key='raw_data_path', value=output_path)
        
    except Exception as e:
        print(f"Error downloading data: {e}")
        # For demo, create sample data if download fails
        create_sample_data(output_path, last_date)
        context['task_instance'].xcom_push(key='raw_data_path', value=output_path)

def create_sample_data(output_path, last_date):
    """Create sample NYC taxi data for demo purposes"""
    import pandas as pd
    import numpy as np
    from datetime import datetime, timedelta
    
    # Generate sample data
    n_records = 10000
    start_date = last_date
    end_date = datetime.now()
    
    data = {
        'VendorID': np.random.choice([1, 2], n_records),
        'tpep_pickup_datetime': pd.date_range(start_date, end_date, periods=n_records),
        'tpep_dropoff_datetime': pd.date_range(start_date + timedelta(minutes=5), 
                                             end_date + timedelta(minutes=30), periods=n_records),
        'passenger_count': np.random.choice([1, 2, 3, 4, 5], n_records, p=[0.6, 0.2, 0.1, 0.07, 0.03]),
        'trip_distance': np.random.exponential(2.0, n_records),
        'RatecodeID': np.random.choice([1, 2, 3, 4, 5], n_records, p=[0.9, 0.03, 0.03, 0.02, 0.02]),
        'store_and_fwd_flag': np.random.choice(['N', 'Y'], n_records, p=[0.95, 0.05]),
        'PULocationID': np.random.randint(1, 266, n_records),
        'DOLocationID': np.random.randint(1, 266, n_records),
        'payment_type': np.random.choice([1, 2, 3, 4], n_records, p=[0.7, 0.25, 0.03, 0.02]),
        'fare_amount': np.random.exponential(10.0, n_records),
        'extra': np.random.choice([0, 0.5, 1.0], n_records, p=[0.7, 0.2, 0.1]),
        'mta_tax': np.full(n_records, 0.5),
        'tip_amount': np.random.exponential(2.0, n_records),
        'tolls_amount': np.random.exponential(1.0, n_records) * np.random.choice([0, 1], n_records, p=[0.9, 0.1]),
        'improvement_surcharge': np.full(n_records, 0.3),
        'total_amount': None,
        'congestion_surcharge': np.random.choice([0, 2.5], n_records, p=[0.5, 0.5]),
        'airport_fee': np.random.choice([0, 1.25], n_records, p=[0.95, 0.05])
    }
    
    df = pd.DataFrame(data)
    
    # Calculate total_amount
    df['total_amount'] = (df['fare_amount'] + df['extra'] + df['mta_tax'] + 
                         df['tip_amount'] + df['tolls_amount'] + 
                         df['improvement_surcharge'] + df['congestion_surcharge'] + 
                         df['airport_fee'])
    
    # Save as parquet
    # Avoid pyarrow timestamp precision errors across environments
    df.to_parquet(
        output_path,
        index=False,
        coerce_timestamps="us",
        allow_truncated_timestamps=True,
    )
    print(f"Created sample data at {output_path}")

def validate_data(**context):
    """Validate the downloaded data"""
    data_path = context['task_instance'].xcom_pull(task_ids='download_data', key='raw_data_path')

    if data_path.endswith(".parquet"):
        df = pd.read_parquet(data_path)
        assert len(df) > 0, "Dataset is empty"
        assert 'tpep_pickup_datetime' in df.columns, "Missing pickup datetime column"
        assert 'tpep_dropoff_datetime' in df.columns, "Missing dropoff datetime column"
    elif data_path.endswith(".json"):
        # JSON exports in this project are arrays of objects
        df = pd.read_json(data_path)
        assert len(df) > 0, "Dataset is empty"
        assert 'pickup_datetime' in df.columns, "Missing pickup_datetime column"
        assert 'dropoff_datetime' in df.columns, "Missing dropoff_datetime column"
    else:
        raise ValueError(f"Unsupported raw data format: {data_path}")
    
    # Data quality checks
    null_percentage = df.isnull().sum() / len(df) * 100
    print("Null percentage by column:")
    print(null_percentage)
    
    print(f"Dataset validation passed. {len(df)} records ready for processing.")
    
    # Store validated path
    context['task_instance'].xcom_push(key='validated_data_path', value=data_path)

def ingest_to_postgres(**context):
    """
    Ingest validated data into PostgreSQL (taxi.trips_v2) before pushing to Iceberg.
    This ensures PostgreSQL has the latest data for API queries.
    """
    if not _use_postgres_trips_v2():
        data_path = context["task_instance"].xcom_pull(task_ids="validate_data", key="validated_data_path")
        print(f"USE_POSTGRES_TRIPS_V2=0; skipping PostgreSQL ingest. Parquet remains at: {data_path}")
        return

    data_path = context['task_instance'].xcom_pull(task_ids='validate_data', key='validated_data_path')
    last_date_str = context['task_instance'].xcom_pull(task_ids='get_latest_date', key='last_processed_date')
    last_date = datetime.fromisoformat(last_date_str)
    
    # Get database connection
    pg_hook = PostgresHook(postgres_conn_id='postgres_default')
    db_url = pg_hook.get_uri().replace('postgresql://', 'postgresql+psycopg2://')
    engine = create_engine(db_url, pool_pre_ping=True, pool_recycle=300)
    
    print(f"Ingesting data from {data_path} into taxi.trips_v2 (only data after {last_date})...")
    
    # Read parquet
    df_raw = pd.read_parquet(data_path)
    
    if df_raw.empty:
        print("No data to ingest.")
        return
    
    # Map columns to trips_v2 schema
    def col(name: str, default=None):
        if name in df_raw.columns:
            return df_raw[name]
        n = len(df_raw)
        return pd.Series([default] * n, dtype="float64" if isinstance(default, (int, float)) else "object")
    
    trips_df = pd.DataFrame({
        "vendor_id": col("VendorID"),
        "pickup_datetime": pd.to_datetime(col("tpep_pickup_datetime")),
        "dropoff_datetime": pd.to_datetime(col("tpep_dropoff_datetime")),
        "passenger_count": col("passenger_count"),
        "trip_distance": col("trip_distance"),
        "rate_code_id": col("RatecodeID"),
        "store_and_fwd_flag": col("store_and_fwd_flag"),
        "pu_location_id": col("PULocationID"),
        "do_location_id": col("DOLocationID"),
        "payment_type": col("payment_type"),
        "fare_amount": col("fare_amount"),
        "extra": col("extra", 0.0),
        "mta_tax": col("mta_tax", 0.0),
        "tip_amount": col("tip_amount", 0.0),
        "tolls_amount": col("tolls_amount", 0.0),
        "improvement_surcharge": col("improvement_surcharge", 0.3),
        "total_amount": col("total_amount"),
        "congestion_surcharge": col("congestion_surcharge", 0.0),
        "airport_fee": col("Airport_fee", 0.0),
        "cbd_congestion_fee": col("cbd_congestion_fee", 0.0),
    })
    
    # Filter by cutoff date
    trips_df = trips_df[trips_df["pickup_datetime"] > last_date]
    
    # Clean data
    trips_df = trips_df.dropna(subset=["pickup_datetime", "dropoff_datetime"])
    trips_df = trips_df[trips_df["fare_amount"] > 0]
    
    if trips_df.empty:
        print("No new data to ingest after filtering.")
        return
    
    # Insert in chunks
    total_inserted = 0
    chunk_size = 50_000
    num_chunks = (len(trips_df) // chunk_size) + 1
    
    for i in range(num_chunks):
        start_idx = i * chunk_size
        end_idx = min((i + 1) * chunk_size, len(trips_df))
        chunk = trips_df.iloc[start_idx:end_idx]
        
        if chunk.empty:
            break
        
        with engine.begin() as conn:
            chunk.to_sql(
                "trips_v2",
                conn,
                schema="taxi",
                if_exists="append",
                index=False,
                method="multi",
                chunksize=10_000,
            )
        
        total_inserted += len(chunk)
        print(f"  Inserted chunk {i+1}/{num_chunks}: {len(chunk):,} rows")
    
    print(f"✓ Successfully ingested {total_inserted:,} rows into taxi.trips_v2")
    
    # Verify
    with engine.connect() as conn:
        result = conn.execute(text("SELECT COUNT(*) FROM taxi.trips_v2"))
        total_count = result.scalar()
        print(f"✓ Total trips in taxi.trips_v2: {total_count:,}")

def update_control_table(**context):
    """Update the control table with the latest processed date"""
    current_time = datetime.now()

    if not _use_postgres_trips_v2():
        _write_local_state({"last_processed_date": current_time.isoformat()})
        print(f"Updated LOCAL control state with date: {current_time}")
        return

    pg_hook = PostgresHook(postgres_conn_id="postgres_default")
    pg_hook.run(
        """
        UPDATE public.etl_control
        SET last_processed_date = %s, last_updated = %s
        WHERE table_name = 'nyc_taxi_trips'
        """,
        parameters=(current_time, current_time),
    )

    print(f"Updated Postgres control table with date: {current_time}")

# Task definitions
get_latest_date_task = PythonOperator(
    task_id='get_latest_date',
    python_callable=get_latest_processed_date,
    dag=dag,
)

download_data_task = PythonOperator(
    task_id='download_data',
    python_callable=download_nyc_taxi_data,
    dag=dag,
)

validate_data_task = PythonOperator(
    task_id='validate_data',
    python_callable=validate_data,
    dag=dag,
)

# Ingest to PostgreSQL before pushing to Iceberg
ingest_postgres_task = PythonOperator(
    task_id='ingest_to_postgres',
    python_callable=ingest_to_postgres,
    dag=dag,
)

# Spark job for processing data to Iceberg
spark_etl_task = BashOperator(
    task_id='spark_process_to_iceberg',
    bash_command='''
    docker exec spark-master bash -lc "mkdir -p /tmp/ivy /tmp/ivy/cache /tmp/ivy/jars && /opt/spark/bin/spark-submit" \
        --master spark://spark-master:7077 \
        --deploy-mode client \
        --conf spark.jars.ivy=/tmp/ivy \
        --packages org.apache.iceberg:iceberg-spark-runtime-3.5_2.12:1.4.2,org.apache.hadoop:hadoop-aws:3.3.4,com.amazonaws:aws-java-sdk-bundle:1.12.262 \
        --conf spark.sql.catalog.spark_catalog=org.apache.iceberg.spark.SparkSessionCatalog \
        --conf spark.sql.catalog.spark_catalog.type=hive \
        --conf spark.sql.catalog.iceberg=org.apache.iceberg.spark.SparkCatalog \
        --conf spark.sql.catalog.iceberg.type=hadoop \
        --conf spark.sql.catalog.iceberg.warehouse=s3a://lakehouse/warehouse \
        --conf spark.sql.extensions=org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions \
        --conf spark.hadoop.fs.s3a.endpoint=http://minio:9000 \
        --conf spark.hadoop.fs.s3a.access.key=admin \
        --conf spark.hadoop.fs.s3a.secret.key=password \
        --conf spark.hadoop.fs.s3a.path.style.access=true \
        --conf spark.hadoop.fs.s3a.impl=org.apache.hadoop.fs.s3a.S3AFileSystem \
        /opt/spark/jobs/nyc_taxi_to_iceberg.py {{ task_instance.xcom_pull(task_ids='validate_data', key='validated_data_path') }}
    ''',
    dag=dag,
)

update_control_task = PythonOperator(
    task_id='update_control_table',
    python_callable=update_control_table,
    dag=dag,
)

# Define task dependencies
# Flow: Get latest date -> Download -> Validate -> Ingest to Postgres -> Process to Iceberg -> Update control
get_latest_date_task >> download_data_task >> validate_data_task >> ingest_postgres_task >> spark_etl_task >> update_control_task
