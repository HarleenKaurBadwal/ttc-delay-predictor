-- Guards against a broken label: the long-delay share must be strictly between 1% and 60%.
select share
from (select avg(case when is_long_delay then 1 else 0 end) as share from {{ ref('fct_delay_incidents') }})
where share <= 0.01 or share >= 0.60
