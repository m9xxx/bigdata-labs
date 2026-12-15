select
    e.admit_date as date,
    e.admission_type_id,
    coalesce(t.admission_type, 'Unknown') as admission_type,
    count(*) as encounters,
    sum(e.early_readmit) as early_readmits,
    avg(e.time_in_hospital) as avg_los,
    sum(case when e.is_expired = 0 then e.early_readmit else 0 end) as early_readmits_alive
from {{ ref('stg_encounters') }} e
left join {{ ref('stg_admission_types') }} t using (admission_type_id)
group by 1, 2, 3
