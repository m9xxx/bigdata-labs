select
    cast(date as date) as date,
    flu_index
from {{ source('raw', 'flu') }}
