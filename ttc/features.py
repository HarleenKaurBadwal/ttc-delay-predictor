"""Feature engineering shared by training and the API, so both see identical inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = ["line", "station", "bound", "delay_code", "incident_category", "time_band"]
NUMERIC = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
           "temp_c", "precip_mm", "wind_kmh", "visibility_km"]
BINARY = ["is_weekend", "is_rush_hour", "is_snow", "is_rain", "is_cold_snap"]
FEATURES = CATEGORICAL + NUMERIC + BINARY

RUSH_HOURS = {7, 8, 9, 16, 17, 18}


def _time_band(hour: int) -> str:
    if hour in (7, 8, 9):
        return "am_peak"
    if hour in (16, 17, 18):
        return "pm_peak"
    if 10 <= hour <= 15:
        return "midday"
    if 19 <= hour <= 21:
        return "evening"
    return "late_night"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw incident rows (incident_ts + categorical + weather columns) into model features."""
    ts = pd.to_datetime(df["incident_ts"])
    hour, dow, month = ts.dt.hour, ts.dt.dayofweek, ts.dt.month
    out = pd.DataFrame(index=df.index)
    out["line"] = df["line"].astype(str)
    out["station"] = df["station"].fillna("UNKNOWN").astype(str).str.upper()
    out["bound"] = df.get("bound", pd.Series("UNKNOWN", index=df.index)).fillna("UNKNOWN").astype(str)
    out["delay_code"] = df.get("delay_code", pd.Series("UNKNOWN", index=df.index)).fillna("UNKNOWN").astype(str).str.upper()
    out["incident_category"] = df.get("incident_category", pd.Series("unknown", index=df.index)).fillna("unknown").astype(str)
    out["time_band"] = hour.map(_time_band)
    out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    out["dow_sin"], out["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    out["month_sin"], out["month_cos"] = np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)
    for col in ["temp_c", "precip_mm", "wind_kmh", "visibility_km"]:
        out[col] = pd.to_numeric(df.get(col), errors="coerce")
    out["is_weekend"] = (dow >= 5).astype(int)
    out["is_rush_hour"] = hour.isin(RUSH_HOURS).astype(int)
    out["is_snow"] = df.get("is_snow", False).fillna(False).astype(int)
    out["is_rain"] = df.get("is_rain", False).fillna(False).astype(int)
    out["is_cold_snap"] = (out["temp_c"] < -10).astype(int)
    return out[FEATURES]


def build_preprocessor() -> ColumnTransformer:
    cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30, sparse_output=False)
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    return ColumnTransformer(
        [("cat", cat, CATEGORICAL), ("num", num, NUMERIC), ("bin", "passthrough", BINARY)],
        verbose_feature_names_out=False,
    )
