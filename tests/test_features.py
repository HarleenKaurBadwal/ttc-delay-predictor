import pandas as pd

from ttc.features import FEATURES, build_features, build_preprocessor


def _rows():
    return pd.DataFrame({
        "incident_ts": ["2025-01-06 08:30", "2025-01-11 23:10"], "line": ["YU", "BD"], "station": ["union", None],
        "bound": ["S", None], "delay_code": ["MUATC", None], "incident_category": ["miscellaneous", None],
        "temp_c": [-12.0, None], "precip_mm": [1.0, 0.0], "wind_kmh": [20, 5], "visibility_km": [3, 20],
        "is_snow": [True, False], "is_rain": [False, False],
    })


def test_build_features_shapes_and_flags():
    X = build_features(_rows())
    assert list(X.columns) == FEATURES
    assert X.loc[0, "is_rush_hour"] == 1 and X.loc[0, "time_band"] == "am_peak"
    assert X.loc[1, "is_weekend"] == 1 and X.loc[1, "time_band"] == "late_night"
    assert X.loc[0, "is_cold_snap"] == 1
    assert X.loc[1, "station"] == "UNKNOWN" and X.loc[0, "station"] == "UNION"


def test_preprocessor_handles_unseen_categories():
    X = build_features(pd.concat([_rows()] * 20, ignore_index=True))
    pre = build_preprocessor().fit(X)
    new = build_features(_rows().assign(station="NEW STATION", delay_code="ZZZ"))
    assert pre.transform(new).shape[0] == 2
