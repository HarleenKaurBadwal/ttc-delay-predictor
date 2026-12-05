"""Daily TTC delay pipeline: download new data -> dbt build (models + tests) -> retrain model.

Works on Airflow 2.x (airflow.decorators) and 3.x (airflow.sdk).
Set the Airflow Variable ``ttc_synthetic=true`` to run on offline synthetic data.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta

try:  # Airflow 3
    from airflow.sdk import dag, task
except ImportError:  # Airflow 2
    from airflow.decorators import dag, task

PROJECT_ROOT = os.getenv("TTC_PROJECT_ROOT", "/opt/ttc")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

DEFAULT_ARGS = {"owner": "ttc", "retries": 2, "retry_delay": timedelta(minutes=10)}


def _synthetic() -> bool:
    from airflow.models import Variable

    return str(Variable.get("ttc_synthetic", default_var="false")).lower() == "true"


@dag(
    dag_id="ttc_delay_pipeline",
    schedule="@daily",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    default_args=DEFAULT_ARGS,
    tags=["ttc", "ml"],
    doc_md=__doc__,
)
def ttc_delay_pipeline():
    @task
    def download_delays() -> int:
        if _synthetic():
            from ttc.synthetic import generate

            generate()
            return -1
        from ttc.ingest import download_subway_delays

        return len(download_subway_delays(since_year=2023))

    @task
    def download_weather() -> int:
        if _synthetic():
            return -1  # synthetic weather is written together with the delays
        from datetime import date

        from ttc.ingest import download_weather as dl

        return len(dl(date(2023, 1, 1)))

    @task
    def dbt_build() -> None:
        """Runs every dbt model, seed and data-quality test; a failing test stops the DAG."""
        from ttc.pipeline import run_dbt

        run_dbt("build")

    @task
    def train_model() -> dict:
        from ttc.train import train

        m = train()
        return {"best_model": m["best_model"], "holdout_auc": m["holdout"]["roc_auc"], "holdout_f1": m["holdout"]["f1"]}

    @task
    def report(summary: dict) -> None:
        print(f"Model retrained: {summary}")

    [download_delays(), download_weather()] >> (built := dbt_build())
    built >> (trained := train_model())
    report(trained)


ttc_delay_pipeline()
