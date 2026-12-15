select
    encounter_id,
    patient_nbr,
    gender,
    age,
    admission_type_id,
    discharge_disposition_id,
    time_in_hospital,
    coalesce(medical_specialty, 'Unknown') as medical_specialty,
    num_medications,
    number_inpatient,
    early_readmit,
    is_expired,
    cast(admit_ts as timestamp) as admit_ts,
    cast(date_trunc('day', admit_ts) as date) as admit_date
from {{ source('raw', 'encounters') }}
