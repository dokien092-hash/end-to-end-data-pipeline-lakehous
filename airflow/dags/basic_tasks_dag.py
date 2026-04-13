from __future__ import annotations

from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator


def _print_context(**context):
    ti = context["ti"]
    print("run_id:", context.get("run_id"))
    print("logical_date:", context.get("logical_date"))
    print("task_id:", ti.task_id)


with DAG(
    dag_id="basic_tasks_demo",
    description="Basic Airflow tasks demo (python + bash).",
    start_date=datetime(2025, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["demo", "basic"],
) as dag:
    hello_python = PythonOperator(
        task_id="hello_python",
        python_callable=_print_context,
    )

    hello_bash = BashOperator(
        task_id="hello_bash",
        bash_command="echo 'hello from bash' && date -u",
    )

    hello_python >> hello_bash

