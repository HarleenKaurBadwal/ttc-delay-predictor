-- Modelling table: incidents that actually caused a delay, with the long-delay label.
select
    i.incident_id,
    i.incident_ts,
    i.line,
    coalesce(i.station, 'UNKNOWN')                       as station,
    coalesce(i.bound, 'UNKNOWN')                         as bound,
    i.delay_code,
    coalesce(c.incident_category, 'unknown')             as incident_category,
    i.min_delay,
    i.min_gap,
    i.temp_c,
    i.precip_mm,
    i.wind_kmh,
    i.visibility_km,
    coalesce(i.is_snow, false)                           as is_snow,
    coalesce(i.is_rain, false)                           as is_rain,
    i.has_weather,
    i.min_delay > {{ var('long_delay_minutes') }}        as is_long_delay
from {{ ref('int_delays_with_weather') }} i
left join {{ ref('delay_code_categories') }} c
    on i.code_prefix = c.code_prefix
where i.min_delay > 0          -- 0-minute entries are logged events with no service impact
  and i.line in ('YU', 'BD', 'SHP', 'SRT')
