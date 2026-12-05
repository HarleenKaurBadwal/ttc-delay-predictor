from pathlib import Path

import pytest

DAG_FILE = Path(__file__).resolve().parents[1] / "airflow" / "dags" / "ttc_delay_pipeline.py"


def test_dag_file_compiles():
    compile(DAG_FILE.read_text(), str(DAG_FILE), "exec")


def test_dag_loads_with_expected_tasks():
    # importorskip: the repo's own airflow/ folder makes a bare `import airflow` succeed, so check a real submodule.
    DagBag = pytest.importorskip("airflow.models").DagBag

    bag = DagBag(dag_folder=str(DAG_FILE.parent), include_examples=False)
    assert not bag.import_errors
    dag = bag.get_dag("ttc_delay_pipeline")
    assert {"download_delays", "download_weather", "dbt_build", "train_model"} <= set(dag.task_ids)
