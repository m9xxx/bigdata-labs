{% macro is_peak_hour(hour_col) %}
  case
    when {{ hour_col }} between 7 and 10 then 1
    when {{ hour_col }} between 16 and 19 then 1
    else 0
  end
{% endmacro %}
