select
    d.date,
    d.admission_type_id,
    d.admission_type,
    d.encounters,
    d.early_readmits,
    d.early_readmits_alive,
    d.avg_los,
    f.flu_index,
    c.is_holiday,
    c.is_weekend,
    c.holiday_name
from {{ ref('fct_encounters_daily') }} d
left join {{ ref('stg_flu') }} f on d.date = f.date
left join {{ ref('stg_calendar') }} c on d.date = c.date
