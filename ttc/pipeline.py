"""Run the whole pipeline locally without Airflow: ingest -> dbt build -> train."""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
from datetime import date

from ttc import config


def run_dbt(command: str = "build") -> None:
    env = {**os.environ, "TTC_DATA_DIR": str(config.DATA_DIR), "TTC_DUCKDB_PATH": str(config.WAREHOUSE_PATH)}
    subprocess.run(
        ["dbt", command, "--project-dir", str(config.DBT_DIR), "--profiles-dir", str(config.DBT_DIR)],
        check=True, env=env, cwd=config.DBT_DIR,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--since-year", type=int, default=2023)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("pipeline")

    log.info("step 1/3: data (%s)", "synthetic" if args.synthetic else "downloading from Toronto Open Data + ECCC")
    if args.synthetic:
        from ttc.synthetic import generate

        generate()
    else:
        from ttc.ingest import download_subway_delays, download_weather

        download_subway_delays(args.since_year)
        download_weather(date(args.since_year, 1, 1))

    log.info("step 2/3: dbt build (models + data-quality tests)")
    run_dbt("build")

    log.info("step 3/3: training and comparing models")
    from ttc.train import train

    train(fast=args.fast, folds=3 if args.fast else 5)


if __name__ == "__main__":
    main()
