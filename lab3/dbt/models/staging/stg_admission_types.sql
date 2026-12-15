select
    admission_type_id,
    description as admission_type
from {{ source('raw', 'admission_types') }}
