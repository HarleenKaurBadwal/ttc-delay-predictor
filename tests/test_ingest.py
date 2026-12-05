import pandas as pd

from ttc.ingest import _snake, normalise_delays, normalise_weather


def test_snake_case_drops_units():
    assert _snake("Temp (°C)") == "temp"
    assert _snake("Min Delay") == "min_delay"
    assert _snake("Date/Time (LST)") == "date_time"


def test_normalise_delays_maps_ttc_columns():
    raw = pd.DataFrame({"_id": [1], "Date": ["2025-01-02"], "Time": ["08:15"], "Day": ["Thursday"],
                        "Station": ["BLOOR STATION"], "Code": ["MUATC"], "Min Delay": [12], "Min Gap": [16],
                        "Bound": ["S"], "Line": ["YU"], "Vehicle": [5321]})
    out = normalise_delays(raw)
    assert list(out.columns) == ["date", "time", "day", "station", "code", "min_delay", "min_gap", "bound", "line", "vehicle"]
    assert out.loc[0, "date"] == "2025-01-02" and out.loc[0, "min_delay"] == 12


def test_normalise_weather_maps_eccc_columns():
    raw = pd.DataFrame({"Date/Time (LST)": ["2025-01-02 08:00"], "Temp (°C)": [-4.1], "Precip. Amount (mm)": [0.4],
                        "Rel Hum (%)": [80], "Wind Spd (km/h)": [22], "Visibility (km)": [6.4], "Weather": ["Snow"]})
    out = normalise_weather(raw)
    assert out.loc[0, "observed_at"] == "2025-01-02 08:00"
    assert out.loc[0, "temp_c"] == -4.1 and out.loc[0, "conditions"] == "Snow"
