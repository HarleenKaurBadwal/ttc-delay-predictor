-- One row per hour of Environment Canada observations (Toronto Pearson).
with raw as (
    select *
    from read_csv(
        '{{ var("raw_dir") }}/weather/*.csv',
        header = true, all_varchar = true, union_by_name = true
    )
),

typed as (
    select
        date_trunc('hour', coalesce(
            try_strptime(trim(observed_at), '%Y-%m-%d %H:%M'),
            try_strptime(trim(observed_at), '%Y-%m-%d %H:%M:%S')
        ))                                         as weather_hour,
        try_cast(temp_c as double)                 as temp_c,
        try_cast(precip_mm as double)              as precip_mm,
        try_cast(rel_humidity as double)           as rel_humidity,
        try_cast(wind_kmh as double)               as wind_kmh,
        try_cast(visibility_km as double)          as visibility_km,
        nullif(trim(conditions), '')               as conditions
    from raw
)

select
    *,
    coalesce(lower(conditions) like '%snow%', false)                              as is_snow,
    coalesce(lower(conditions) similar to '.*(rain|drizzle|shower).*', false)     as is_rain
from typed
where weather_hour is not null
qualify row_number() over (partition by weather_hour order by temp_c is null) = 1
