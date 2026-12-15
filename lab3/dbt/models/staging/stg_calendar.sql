select
    cast(date as date) as date,
    dow,
    is_weekend,
    is_holiday,
    holiday_name
from {{ source('raw', 'calendar') }}
