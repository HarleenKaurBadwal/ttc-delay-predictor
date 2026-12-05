-- min_gap (headway) should not be far below the delay itself; flag rows as a warning.
{{ config(severity = 'warn', warn_if = '>100') }}
select incident_id
from {{ ref('stg_subway_delays') }}
where min_gap is not null and min_gap > 0 and min_gap + 5 < min_delay
