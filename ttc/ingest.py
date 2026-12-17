"""Download TTC subway delay logs and Environment Canada hourly weather.

Raw files land in ``data/raw`` as clean snake_case CSVs. dbt reads them from there.
Downloads are incremental: a small state file remembers each CKAN resource's
``last_modified`` and which weather months are complete, so a scheduled run only
fetches what is new.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import re
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from ttc import config

log = logging.getLogger(__name__)
TIMEOUT = 60
# Some open-data portals reject the default python-requests user agent from cloud hosts.
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}


# ----------------------------------------------------------------------------- helpers
def _snake(col: str) -> str:
    col = re.sub(r"\(.*?\)", "", str(col))  # drop units like "(°C)"
    col = re.sub(r"[^0-9a-zA-Z]+", "_", col).strip("_").lower()
    return col


def _load_state() -> dict:
    if config.STATE_FILE.exists():
        return json.loads(config.STATE_FILE.read_text())
    return {"resources": {}, "weather_months": []}


def _save_state(state: dict) -> None:
    config.STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.STATE_FILE.write_text(json.dumps(state, indent=2, sort_keys=True))


# ----------------------------------------------------------------------------- delays
DELAY_COLUMNS = ["date", "time", "day", "station", "code", "min_delay", "min_gap", "bound", "line", "vehicle"]


def normalise_delays(df: pd.DataFrame) -> pd.DataFrame:
    """Rename TTC columns to snake_case and keep the standard set."""
    df = df.rename(columns={c: _snake(c) for c in df.columns})
    for col in DELAY_COLUMNS:
        if col not in df.columns:
            df[col] = None
    out = df[DELAY_COLUMNS].copy()
    # XLSX years store date/time as datetime objects; make them plain strings.
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out["time"] = out["time"].astype(str).str.slice(0, 5)
    return out


def _resource_frame(resource: dict) -> pd.DataFrame:
    url = resource["url"]
    resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
    resp.raise_for_status()
    fmt = (resource.get("format") or "").upper()
    if fmt == "XLSX" and not resource.get("datastore_active"):
        sheets = pd.read_excel(io.BytesIO(resp.content), sheet_name=None)
        return pd.concat(sheets.values(), ignore_index=True)
    return pd.read_csv(io.BytesIO(resp.content))


def download_subway_delays(since_year: int = 2023) -> list[Path]:
    """Fetch every delay resource from ``since_year`` onward that changed since the last run."""
    meta = requests.get(
        f"{config.CKAN_BASE}/package_show", params={"id": config.SUBWAY_PACKAGE_ID}, headers=HEADERS, timeout=TIMEOUT
    )
    meta.raise_for_status()
    resources = meta.json()["result"]["resources"]
    state = _load_state()
    config.RAW_DELAYS_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for res in resources:
        name = res.get("name", "")
        years = [int(y) for y in re.findall(r"20\d\d", name)]
        is_data = "delay" in name.lower() and "code" not in name.lower() and "readme" not in name.lower()
        is_datastore_dump = res.get("datastore_active")
        is_yearly_xlsx = (res.get("format") or "").upper() == "XLSX" and not is_datastore_dump
        if not is_data or not years or max(years) < since_year:
            continue
        if not (is_datastore_dump or is_yearly_xlsx):
            continue  # skip duplicate CSV/JSON/XML copies of the datastore resource
        if res.get("last_modified") and state["resources"].get(res["id"]) == res.get("last_modified"):
            log.info("unchanged, skipping: %s", name)
            continue
        log.info("downloading: %s", name)
        df = normalise_delays(_resource_frame(res))
        log.info("  %s rows", f"{len(df):,}")
        path = config.RAW_DELAYS_DIR / f"subway_{_snake(name)}.csv"
        df.to_csv(path, index=False)
        state["resources"][res["id"]] = res.get("last_modified")
        written.append(path)

    _save_state(state)
    return written


# ----------------------------------------------------------------------------- weather
WEATHER_RENAME = {
    "date_time_lst": "observed_at",
    "date_time": "observed_at",
    "temp": "temp_c",
    "precip_amount": "precip_mm",
    "rel_hum": "rel_humidity",
    "wind_spd": "wind_kmh",
    "visibility": "visibility_km",
    "weather": "conditions",
}
WEATHER_COLUMNS = ["observed_at", "temp_c", "precip_mm", "rel_humidity", "wind_kmh", "visibility_km", "conditions"]


def normalise_weather(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={c: _snake(c) for c in df.columns}).rename(columns=WEATHER_RENAME)
    for col in WEATHER_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df[WEATHER_COLUMNS]


def _months(start: date, end: date):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def download_weather(start: date, end: date | None = None) -> list[Path]:
    """Download hourly weather month by month. Past months are fetched once; the current month every run."""
    end = end or date.today()
    state = _load_state()
    done = set(state.get("weather_months", []))
    config.RAW_WEATHER_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    today = date.today()

    for y, m in _months(start, end):
        key = f"{y}-{m:02d}"
        if key in done:
            continue
        params = {
            "format": "csv", "stationID": config.ECCC_STATION_ID, "Year": y, "Month": m,
            "Day": 1, "timeframe": 1, "submit": "Download Data",
        }
        log.info("weather %s", key)
        resp = requests.get(config.ECCC_BULK_URL, params=params, headers=HEADERS, timeout=TIMEOUT)
        resp.raise_for_status()
        text = resp.content.decode("utf-8-sig", errors="replace")
        if not text.lstrip().startswith('"Longitude'):
            log.warning("weather %s: unexpected response, skipping: %r", key, text[:200])
            continue
        df = normalise_weather(pd.read_csv(io.StringIO(text)))
        path = config.RAW_WEATHER_DIR / f"weather_{key}.csv"
        df.to_csv(path, index=False)
        written.append(path)
        if (y, m) < (today.year, today.month):
            done.add(key)

    state["weather_months"] = sorted(done)
    _save_state(state)
    return written


# ----------------------------------------------------------------------------- CLI
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Download TTC delay + weather data")
    p.add_argument("--since-year", type=int, default=2023)
    p.add_argument("--synthetic", action="store_true", help="generate offline synthetic data instead")
    p.add_argument("--rows", type=int, default=40000)
    args = p.parse_args()

    if args.synthetic:
        from ttc.synthetic import generate

        generate(n_rows=args.rows)
        return
    download_subway_delays(args.since_year)
    download_weather(date(args.since_year, 1, 1))


if __name__ == "__main__":
    main()
