-- Fails if too few incidents could be matched to an hour of weather (a sign the weather feed is stale).
{{ config(severity = 'warn') }}
select coverage
from (select avg(case when has_weather then 1 else 0 end) as coverage
      from {{ ref('int_delays_with_weather') }})
where coverage < {{ var('min_weather_coverage') }}
