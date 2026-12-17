# 🚇 TTC Delay Predictor

🔗 **Live demo:** https://subwaypulse.onrender.com (free hosting, so the first load can take about 50 seconds)

End-to-end ML pipeline that predicts whether a Toronto subway delay will last **more than 10 minutes**, from the line, station, time, incident code and weather.

![Dashboard](docs/dashboard.png)

## Architecture

```
Toronto Open Data (CKAN) ─┐                        ┌─> scikit-learn / XGBoost ─> artifacts/model.joblib
                          ├─> data/raw/*.csv ─> dbt (DuckDB) ─> marts.fct_delay_incidents        │
Environment Canada (ECCC) ┘   (ttc.ingest)     staging → intermediate → marts + tests            ▼
                                                                                   FastAPI + dashboard
                 └──────────── orchestrated daily by Airflow (airflow/dags) ────────────┘
```

| Layer | What it does | Where |
|---|---|---|
| Ingest | Pulls TTC subway delay logs from CKAN (only resources whose `last_modified` changed) and hourly Pearson weather from ECCC (past months once, current month every run) | `ttc/ingest.py` |
| Transform | dbt on DuckDB: types and cleans the raw logs (station names, line codes, duplicates), joins weather by hour, builds the labelled mart | `dbt/models` |
| Data quality | 30 dbt tests: unique/not-null keys, accepted values, ranges, referential integrity, weather coverage, label balance | `dbt/models/*/schema.yml`, `dbt/tests` |
| Model | 4 models (logistic regression, random forest, HistGradientBoosting, XGBoost), 5-fold stratified CV, F1/ROC AUC/PR AUC table, F1-tuned threshold, time-based hold-out | `ttc/train.py` |
| Serve | FastAPI `/predict`, `/metrics`, `/stats`, `/options` + dashboard at `/` | `api/` |
| Orchestrate | Airflow DAG: `download_delays` ∥ `download_weather` → `dbt_build` → `train_model` → `report` | `airflow/dags/ttc_delay_pipeline.py` |
| Ship | Dockerfile, docker-compose (API + Airflow), GitHub Actions CI | `Dockerfile`, `.github/workflows/ci.yml` |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install

make pipeline             # real data: download -> dbt build -> train
# or: make pipeline-synthetic   (offline, same schema)

make serve                # http://localhost:8000  (dashboard)  ·  /docs (API)
make test
```

### Docker

```bash
docker compose run --rm pipeline     # build data + model once (SYNTHETIC=true for offline)
docker compose up --build            # API on :8000, Airflow on :8080
```
Airflow prints the `admin` password in its logs on first start. Enable the `ttc_delay_pipeline` DAG; set the Airflow Variable `ttc_synthetic=true` to run it offline.

### Example request

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "line": "BD", "station": "KENNEDY", "timestamp": "2025-02-03T17:40:00",
  "delay_code": "MUPR1", "temp_c": -14, "precip_mm": 2, "is_snow": true }'
# {"probability_long_delay": 0.97, "is_long_delay": true, "threshold": 0.508, "model": "logistic_regression"}
```

## Modelling notes

* **Label:** `min_delay > 10` among incidents with a non-zero delay (0-minute entries are logged events with no service impact).
* **Features:** line, station, direction, delay code + category, cyclical hour/day/month, time band, rush hour, weekend, temperature, precipitation, wind, visibility, snow/rain, cold snap. Shared by training and the API (`ttc/features.py`), so there's no train/serve skew.
* **Evaluation:** model selection by mean CV ROC AUC on the oldest 80%; the newest 20% is a time-based hold-out the models never see, which is closer to how the model is used.
* The delay code is the strongest signal. It is known as soon as an incident is logged; the API also accepts `UNKNOWN`.

## Results

Results in `artifacts/model_comparison.md` are regenerated on each run. The screenshot above is from the **synthetic** dataset (whose signal is linear, which is why logistic regression wins there); run `make pipeline` to get numbers on real TTC data.

## Data sources

* [TTC Subway Delay Data](https://open.toronto.ca/dataset/ttc-subway-delay-data/), City of Toronto Open Data (Open Government Licence – Toronto)
* [Historical climate data](https://climate.weather.gc.ca/), Environment and Climate Change Canada, station 51459 (Toronto Pearson), hourly

Bus and streetcar logs are published as separate datasets with a different schema; adding them means a new ingest function and staging model.
