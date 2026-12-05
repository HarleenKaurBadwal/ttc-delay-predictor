-- One row per subway delay incident: typed, cleaned, de-duplicated.
with raw as (
    select *
    from read_csv(
        '{{ var("raw_dir") }}/delays/*.csv',
        header = true, all_varchar = true, union_by_name = true, filename = true
    )
),

typed as (
    select
        coalesce(
            try_strptime(trim(date) || ' ' || trim(time), '%Y-%m-%d %H:%M'),
            try_strptime(trim(date) || ' ' || trim(time), '%Y/%m/%d %H:%M'),
            try_strptime(trim(date) || ' ' || trim(time), '%d-%b-%y %H:%M')
        )                                                          as incident_ts,
        -- "BLOOR STATION", "St George YUS Station" -> "BLOOR", "ST GEORGE"
        nullif(trim(regexp_replace(
            regexp_replace(upper(trim(station)), '\s+(STATION|STN)\b.*$', ''),
            '\s+(YUS|YU|BD|SHP)( LINE)?$', '')), '')               as station,
        upper(trim(code))                                          as delay_code,
        try_cast(try_cast(min_delay as double) as integer)         as min_delay,
        try_cast(try_cast(min_gap as double) as integer)           as min_gap,
        case when upper(trim(bound)) in ('N', 'S', 'E', 'W') then upper(trim(bound)) end as bound,
        case
            when upper(trim(line)) in ('YU', 'YUS', 'Y/U', 'YONGE-UNIVERSITY') then 'YU'
            when upper(trim(line)) in ('BD', 'B/D', 'BLOOR-DANFORTH', 'BLOOR DANFORTH') then 'BD'
            when upper(trim(line)) in ('SHP', 'SHEP', 'SHEPPARD') then 'SHP'
            when upper(trim(line)) in ('SRT', 'SCARBOROUGH RT') then 'SRT'
            else 'OTHER'
        end                                                        as line,
        upper(trim(line))                                          as line_raw,
        try_cast(try_cast(vehicle as double) as integer)           as vehicle,
        filename                                                   as source_file
    from raw
),

keyed as (
    select
        md5(concat_ws('|', incident_ts, station, delay_code, min_delay, min_gap, bound, line_raw, vehicle)) as incident_id,
        *
    from typed
    where incident_ts is not null
      and min_delay is not null
)

select * exclude (line_raw)
from keyed
qualify row_number() over (partition by incident_id order by source_file) = 1
