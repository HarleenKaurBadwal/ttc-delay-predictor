{# Generic data-quality tests, written in-house so the project needs no package download. #}

{% test non_negative(model, column_name) %}
select * from {{ model }} where {{ column_name }} < 0
{% endtest %}

{% test between(model, column_name, min_value, max_value) %}
select * from {{ model }}
where {{ column_name }} is not null
  and ({{ column_name }} < {{ min_value }} or {{ column_name }} > {{ max_value }})
{% endtest %}

{% test not_in_future(model, column_name) %}
select * from {{ model }} where {{ column_name }} > current_timestamp + interval 1 day
{% endtest %}
