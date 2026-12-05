-- Attach the weather observed in the hour each incident happened.
select
    d.*,
    left(d.delay_code, 1)            as code_prefix,
    w.temp_c,
    w.precip_mm,
    w.rel_humidity,
    w.wind_kmh,
    w.visibility_km,
    w.conditions,
    w.is_snow,
    w.is_rain,
    w.weather_hour is not null       as has_weather
from {{ ref('stg_subway_delays') }} d
left join {{ ref('stg_weather_hourly') }} w
    on date_trunc('hour', d.incident_ts) = w.weather_hour
