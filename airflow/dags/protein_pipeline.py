import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.sensors.filesystem import FileSensor
from airflow.sdk import dag, task


@dag(
    dag_id="protein_pipeline",
    schedule=None,
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=30)},
)
def protein_pipeline():
    wait_for_data = FileSensor(
        task_id="wait_for_data",
        filepath="/app/data/proteins.csv",
        poke_interval=30,
        timeout=3600,
        mode="reschedule",
    )

    @task
    def check_data():
        path = Path("/app/data/proteins.csv")
        with path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if not {"sequence", "protein_family"}.issubset(reader.fieldnames or []):
                raise ValueError("Missing sequence or protein_family column")
            if next(reader, None) is None:
                raise ValueError("Dataset is empty")
        print(f"Data validated: {path}")

    process = BashOperator(
        task_id="process_data",
        bash_command="cd /app && /app/.venv/bin/python src/process_data.py",
    )

    train = BashOperator(
        task_id="train_model",
        bash_command=(
            "cd /app && /app/.venv/bin/python -c "
            "'import os; from src.training import train_model; "
            "train_model(epochs=int(os.environ[\"TRAINING_EPOCHS\"]))'"
        ),
    )

    @task
    def report():
        print("Protein pipeline completed")

    wait_for_data >> check_data() >> process >> train >> report()


protein_pipeline()
