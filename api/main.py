"""FastAPI service: predictions, model metrics, data summaries and a small dashboard."""

from __future__ import annotations

import json
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import duckdb
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ttc import config
from ttc.features import build_features

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="TTC Delay Predictor", version="0.1.0",
              description="Predicts whether a TTC subway delay will last longer than 10 minutes.")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class DelayRequest(BaseModel):
    line: Literal["YU", "BD", "SHP", "SRT"] = Field(examples=["YU"])
    station: str = Field(examples=["BLOOR-YONGE"])
    timestamp: datetime = Field(examples=["2025-01-15T08:15:00"])
    bound: Literal["N", "S", "E", "W", "UNKNOWN"] = "UNKNOWN"
    delay_code: str = Field("UNKNOWN", examples=["MUATC"], description="TTC delay code, if known")
    temp_c: Optional[float] = Field(None, examples=[-6.0])
    precip_mm: Optional[float] = Field(None, examples=[1.2])
    wind_kmh: Optional[float] = Field(None, examples=[25])
    visibility_km: Optional[float] = Field(None, examples=[5])
    is_snow: bool = False
    is_rain: bool = False


class DelayPrediction(BaseModel):
    probability_long_delay: float
    is_long_delay: bool
    threshold: float
    model: str


CATEGORY_BY_PREFIX = {"E": "equipment", "M": "miscellaneous", "P": "plant", "S": "security", "T": "transportation"}


@lru_cache(maxsize=1)
def load_model() -> dict:
    if not config.MODEL_PATH.exists():
        raise HTTPException(503, "Model not trained yet. Run `make pipeline` first.")
    return joblib.load(config.MODEL_PATH)


@lru_cache(maxsize=1)
def load_metrics() -> dict:
    if not config.METRICS_PATH.exists():
        raise HTTPException(503, "Metrics not available. Run `make pipeline` first.")
    return json.loads(config.METRICS_PATH.read_text())


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": config.MODEL_PATH.exists()}


@app.get("/metrics")
def metrics() -> dict:
    m = load_metrics()
    keys = ["trained_at", "n_rows", "n_train", "n_test", "data_start", "data_end", "long_delay_rate",
            "cv_folds", "best_model", "threshold", "cv_results", "holdout"]
    return {k: m[k] for k in keys}


@app.get("/options")
def options() -> dict:
    m = load_metrics()
    return {"stations_by_line": m["stations_by_line"], "delay_codes": m["categories"]["delay_code"],
            "bounds": m["categories"]["bound"]}


@app.post("/predict", response_model=DelayPrediction)
def predict(req: DelayRequest) -> DelayPrediction:
    bundle = load_model()
    code = req.delay_code.strip().upper() or "UNKNOWN"
    row = pd.DataFrame([{
        "incident_ts": req.timestamp, "line": req.line, "station": req.station.strip().upper(),
        "bound": req.bound, "delay_code": code,
        "incident_category": CATEGORY_BY_PREFIX.get(code[:1], "unknown") if code != "UNKNOWN" else "unknown",
        "temp_c": req.temp_c, "precip_mm": req.precip_mm, "wind_kmh": req.wind_kmh,
        "visibility_km": req.visibility_km, "is_snow": req.is_snow, "is_rain": req.is_rain,
    }])
    proba = float(bundle["pipeline"].predict_proba(build_features(row))[0, 1])
    return DelayPrediction(probability_long_delay=round(proba, 4), is_long_delay=proba >= bundle["threshold"],
                           threshold=round(bundle["threshold"], 4), model=bundle["model_name"])


@app.get("/stats")
def stats() -> dict:
    """Long-delay rates from the warehouse, for the dashboard charts."""
    if not config.WAREHOUSE_PATH.exists():
        raise HTTPException(503, "Warehouse not built yet.")
    with duckdb.connect(str(config.WAREHOUSE_PATH), read_only=True) as con:
        q = lambda sql: con.sql(sql).df().to_dict(orient="records")  # noqa: E731
        base = "from marts.fct_delay_incidents"
        return {
            "by_hour": q(f"""select hour(incident_ts) as hour, count(*) as n, avg(is_long_delay::int) as rate {base}
                             group by 1 order by 1"""),
            "by_line": q(f"select line, count(*) as n, avg(is_long_delay::int) as rate {base} group by 1 order by 1"),
            "by_weather": q(f"""select case when is_snow then 'Snow' when is_rain then 'Rain' else 'Dry' end as weather,
                                count(*) as n, avg(is_long_delay::int) as rate {base} group by 1 order by 3 desc"""),
            "top_stations": q(f"""select station, count(*) as n, avg(is_long_delay::int) as rate {base}
                                  group by 1 having count(*) >= 100 order by rate desc limit 10"""),
        }
