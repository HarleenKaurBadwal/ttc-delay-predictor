"""Central configuration. Every path can be overridden with an environment variable."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = Path(os.getenv("TTC_DATA_DIR", PROJECT_ROOT / "data")).resolve()
RAW_DIR = DATA_DIR / "raw"
RAW_DELAYS_DIR = RAW_DIR / "delays"
RAW_WEATHER_DIR = RAW_DIR / "weather"
STATE_FILE = RAW_DIR / "_ingest_state.json"
WAREHOUSE_PATH = Path(os.getenv("TTC_DUCKDB_PATH", DATA_DIR / "warehouse.duckdb")).resolve()

ARTIFACTS_DIR = Path(os.getenv("TTC_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts")).resolve()
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
COMPARISON_MD_PATH = ARTIFACTS_DIR / "model_comparison.md"

DBT_DIR = PROJECT_ROOT / "dbt"

# --- Toronto Open Data (CKAN) -------------------------------------------------
CKAN_BASE = "https://ckan0.cf.opendata.inter.prod-toronto.ca/api/3/action"
SUBWAY_PACKAGE_ID = "ttc-subway-delay-data"

# --- Environment and Climate Change Canada -----------------------------------
# Toronto Pearson Intl A, hourly observations.
ECCC_STATION_ID = int(os.getenv("TTC_ECCC_STATION_ID", "51459"))
ECCC_BULK_URL = "https://climate.weather.gc.ca/climate_data/bulk_data_e.html"

# --- Modelling ----------------------------------------------------------------
LONG_DELAY_MINUTES = 10
RANDOM_STATE = 42
