"""
DAG to sync data from Iceberg to ClickHouse using Spark.
This enables real-time analytics on ClickHouse while maintaining Iceberg as source of truth.
"""

from datetime import datetime, timedelta
import os

try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator
    from airflow.operators.bash import BashOperator
except ImportError:
    print("Airflow not available in this environment")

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
    'iceberg_to_clickhouse_sync',
    default_args=default_args,
    description='Sync data from Iceberg to ClickHouse for real-time analytics',
    schedule_interval=timedelta(hours=2),  # Run every 2 hours
    catchup=False,
    max_active_runs=1,
    tags=['iceberg', 'clickhouse', 'sync', 'spark'],
)


def get_last_sync_timestamp(**context):
    """Get the last sync timestamp from ClickHouse"""
    try:
        from clickhouse_driver import Client
        clickhouse_client = Client(
            host='clickhouse',
            port=9000,
            user='default',
            password='clickhouse',
            database='taxi_db'
        )
        
        result = clickhouse_client.execute(
            "SELECT max(pickup_datetime) FROM taxi_db.trips"
        )
        last_timestamp = result[0][0] if result and result[0][0] else None
        
        if last_timestamp:
            print(f"Last sync timestamp: {last_timestamp}")
            context['task_instance'].xcom_push(
                key='last_sync_timestamp',
                value=last_timestamp.isoformat()
            )
            return last_timestamp.isoformat()
        else:
            # Default to 7 days ago for initial sync
            default_time = datetime.now() - timedelta(days=7)
            context['task_instance'].xcom_push(
                key='last_sync_timestamp',
                value=default_time.isoformat()
            )
            return default_time.isoformat()
    except Exception as e:
        print(f"Error getting last sync timestamp: {e}")
        # Default to 7 days ago
        default_time = datetime.now() - timedelta(days=7)
        context['task_instance'].xcom_push(
            key='last_sync_timestamp',
            value=default_time.isoformat()
        )
        return default_time.isoformat()


# Spark job to sync from Iceberg to ClickHouse
spark_sync_task = BashOperator(
    task_id='spark_sync_iceberg_to_clickhouse',
    bash_command='''
    docker exec spark-master bash -lc "mkdir -p /tmp/ivy /tmp/ivy/cache /tmp/ivy/jars && /opt/spark/bin/spark-submit" \
        --master spark://spark-master:7077 \
        --deploy-mode client \
        --conf spark.jars.ivy=/tmp/ivy \
        --packages org.apache.iceberg:iceberg-spark-runtime-3.5_2.12:1.4.2,org.apache.hadoop:hadoop-aws:3.3.4,com.amazonaws:aws-java-sdk-bundle:1.12.262,com.clickhouse:clickhouse-jdbc:0.6.0 \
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
        /opt/spark/jobs/iceberg_to_clickhouse.py {{ task_instance.xcom_pull(task_ids='get_last_sync_timestamp', key='last_sync_timestamp') }}
    ''',
    dag=dag,
)

get_last_sync_task = PythonOperator(
    task_id='get_last_sync_timestamp',
    python_callable=get_last_sync_timestamp,
    dag=dag,
)

# Task dependencies
get_last_sync_task >> spark_sync_task
