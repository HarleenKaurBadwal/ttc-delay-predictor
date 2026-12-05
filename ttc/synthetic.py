"""Offline synthetic data with the same schema (and the same kinds of mess) as the real feeds.

Used for CI and for running the pipeline without internet access. The signal is
deliberately plausible: snow, rush hour, certain incident types and some lines
raise the chance of a long delay.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ttc import config

STATIONS = {
    "YU": ["FINCH", "NORTH YORK CTR", "SHEPPARD-YONGE", "YORK MILLS", "LAWRENCE", "EGLINTON", "DAVISVILLE",
           "ST CLAIR", "BLOOR-YONGE", "WELLESLEY", "COLLEGE", "DUNDAS", "QUEEN", "KING", "UNION", "ST ANDREW",
           "OSGOODE", "ST PATRICK", "QUEEN'S PARK", "MUSEUM", "ST GEORGE", "SPADINA", "DUPONT", "ST CLAIR WEST",
           "EGLINTON WEST", "WILSON", "DOWNSVIEW PARK", "VAUGHAN MC"],
    "BD": ["KIPLING", "ISLINGTON", "ROYAL YORK", "OLD MILL", "JANE", "RUNNYMEDE", "HIGH PARK", "KEELE",
           "DUNDAS WEST", "LANSDOWNE", "DUFFERIN", "OSSINGTON", "CHRISTIE", "BATHURST", "SPADINA", "ST GEORGE",
           "BAY", "BLOOR-YONGE", "SHERBOURNE", "CASTLE FRANK", "BROADVIEW", "CHESTER", "PAPE", "DONLANDS",
           "GREENWOOD", "COXWELL", "WOODBINE", "MAIN STREET", "VICTORIA PARK", "WARDEN", "KENNEDY"],
    "SHP": ["SHEPPARD-YONGE", "BAYVIEW", "BESSARION", "LESLIE", "DON MILLS"],
}
LINE_WEIGHTS = {"YU": 0.52, "BD": 0.42, "SHP": 0.06}
BOUNDS = {"YU": ["N", "S"], "BD": ["E", "W"], "SHP": ["E", "W"]}

# code -> (relative frequency, base log-odds of a long delay)
CODES = {
    "MUIS": (0.12, -3.0), "MUPAA": (0.09, -2.2), "SUDP": (0.10, -1.6), "MUSAN": (0.08, -1.8),
    "MUATC": (0.06, -0.9), "PUOPO": (0.05, -1.0), "EUDO": (0.07, -1.3), "TUSC": (0.06, -2.4),
    "MUO": (0.05, -1.5), "SUUT": (0.04, 0.8), "MUPR1": (0.03, 1.6), "PUSTC": (0.04, -0.2),
    "EUBK": (0.05, -0.6), "SUO": (0.06, -1.4), "MUWEA": (0.03, 0.2), "PUTWZ": (0.04, -0.4),
    "TUNOA": (0.03, -2.8),
}


def _weather(start: pd.Timestamp, end: pd.Timestamp, rng: np.random.Generator) -> pd.DataFrame:
    hours = pd.date_range(start, end, freq="h")
    doy = hours.dayofyear.to_numpy()
    temp = 8 - 14 * np.cos(2 * np.pi * (doy - 15) / 365) + 4 * np.sin(2 * np.pi * hours.hour / 24) \
        + rng.normal(0, 4, len(hours))
    wet = rng.random(len(hours)) < 0.11
    precip = np.where(wet, rng.gamma(1.2, 1.4, len(hours)), 0.0).round(1)
    snowing = wet & (temp < 0.5)
    conditions = np.where(snowing, "Snow", np.where(wet, "Rain", np.where(rng.random(len(hours)) < 0.3, "Cloudy", "Clear")))
    vis = np.clip(np.where(snowing, rng.normal(4, 2, len(hours)), rng.normal(22, 6, len(hours))), 0.2, 48).round(1)
    df = pd.DataFrame({
        "observed_at": hours.strftime("%Y-%m-%d %H:%M"),
        "temp_c": temp.round(1),
        "precip_mm": precip,
        "rel_humidity": np.clip(rng.normal(70, 15, len(hours)), 15, 100).round(),
        "wind_kmh": np.clip(rng.gamma(2.5, 6, len(hours)), 0, 90).round(),
        "visibility_km": vis,
        "conditions": conditions,
    })
    # Real ECCC files have gaps: blank out ~1.5% of hours.
    gaps = rng.random(len(df)) < 0.015
    df.loc[gaps, ["temp_c", "precip_mm", "wind_kmh", "visibility_km", "conditions"]] = None
    return df


def generate(n_rows: int = 40000, start: str = "2023-01-01", end: str = "2025-10-31", seed: int = config.RANDOM_STATE) -> None:
    rng = np.random.default_rng(seed)
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(hours=23)
    weather = _weather(start_ts, end_ts, rng)

    # Incident timestamps: more during rush hours, almost none 02:00-05:00 (service closed).
    hour_w = np.array([2, 1.2, .3, .1, .1, .5, 3, 6, 7, 5, 4, 4, 4, 4, 4, 5, 6, 7, 6, 5, 4, 3.5, 3, 2.5])
    days = rng.integers(0, (end_ts.normalize() - start_ts).days + 1, n_rows)
    hours = rng.choice(24, n_rows, p=hour_w / hour_w.sum())
    minutes = rng.integers(0, 60, n_rows)
    ts = start_ts + pd.to_timedelta(days, "D") + pd.to_timedelta(hours, "h") + pd.to_timedelta(minutes, "m")

    lines = rng.choice(list(LINE_WEIGHTS), n_rows, p=list(LINE_WEIGHTS.values()))
    stations = np.array([rng.choice(STATIONS[ln]) for ln in lines])
    bounds = np.array([rng.choice(BOUNDS[ln]) for ln in lines])
    code_names = list(CODES)
    code_p = np.array([CODES[c][0] for c in code_names])
    codes = rng.choice(code_names, n_rows, p=code_p / code_p.sum())

    w = weather.set_index(pd.to_datetime(weather["observed_at"]))
    wx = w.reindex(ts.floor("h"))
    snow = (wx["conditions"] == "Snow").to_numpy()
    cold = (wx["temp_c"].fillna(5) < -10).to_numpy()
    precip = wx["precip_mm"].fillna(0).to_numpy()

    rush = np.isin(ts.hour, [7, 8, 9, 16, 17, 18])
    late = np.isin(ts.hour, [22, 23, 0, 1])
    terminal = np.isin(stations, ["FINCH", "KIPLING", "KENNEDY", "VAUGHAN MC", "DON MILLS"])
    logit = (-0.8 + np.array([CODES[c][1] for c in codes]) + 0.9 * snow + 0.6 * cold + 0.12 * precip
             + 0.35 * rush + 0.45 * late - 0.5 * terminal + np.where(lines == "SHP", 0.4, 0)
             + np.where(lines == "BD", 0.15, 0) + rng.normal(0, 0.6, n_rows))
    long_delay = rng.random(n_rows) < 1 / (1 + np.exp(-logit))

    zero = rng.random(n_rows) < 0.30  # real logs: ~30% of entries have 0 minutes of delay
    min_delay = np.where(long_delay, rng.integers(11, 45, n_rows), rng.integers(2, 11, n_rows))
    min_delay = np.where(zero & ~long_delay, 0, min_delay)
    min_gap = np.where(min_delay == 0, 0, min_delay + rng.integers(3, 8, n_rows))

    df = pd.DataFrame({
        "date": ts.strftime("%Y-%m-%d"), "time": ts.strftime("%H:%M"), "day": ts.day_name(),
        "station": [f"{s} STATION" for s in stations], "code": codes,
        "min_delay": min_delay, "min_gap": min_gap, "bound": bounds, "line": lines,
        "vehicle": rng.integers(5000, 6200, n_rows),
    })

    # Mess that the dbt staging layer has to clean, as in the real feed.
    idx = rng.choice(n_rows, n_rows // 50, replace=False)
    df.loc[idx[: len(idx) // 4], "line"] = "YU/BD"
    df.loc[idx[len(idx) // 4: len(idx) // 2], "station"] = df.loc[idx[len(idx) // 4: len(idx) // 2], "station"].str.lower()
    df.loc[idx[len(idx) // 2: 3 * len(idx) // 4], "bound"] = None
    dupes = df.sample(n_rows // 200, random_state=seed)  # exact duplicate rows
    df = pd.concat([df, dupes], ignore_index=True)

    config.RAW_DELAYS_DIR.mkdir(parents=True, exist_ok=True)
    config.RAW_WEATHER_DIR.mkdir(parents=True, exist_ok=True)
    for f in list(config.RAW_DELAYS_DIR.glob("*.csv")) + list(config.RAW_WEATHER_DIR.glob("*.csv")):
        f.unlink()
    df.to_csv(config.RAW_DELAYS_DIR / "subway_synthetic.csv", index=False)
    weather.to_csv(config.RAW_WEATHER_DIR / "weather_synthetic.csv", index=False)
    print(f"synthetic: {len(df):,} delay rows, {len(weather):,} weather hours -> {config.RAW_DIR}")


if __name__ == "__main__":
    generate()
