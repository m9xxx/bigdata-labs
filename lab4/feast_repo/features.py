from datetime import timedelta
from pathlib import Path
from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float64, Int64

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "feast_offline.parquet"

patient = Entity(name="entity_id", join_keys=["entity_id"], description="encounter_id", value_type=ValueType.INT64)

source = FileSource(
    name="risk_source",
    path=str(FEATURES),
    timestamp_field="event_timestamp",
)

risk_features = FeatureView(
    name="risk_features",
    entities=[patient],
    ttl=timedelta(days=4000),
    schema=[
        Field(name="age_mid", dtype=Float64),
        Field(name="is_female", dtype=Int64),
        Field(name="time_in_hospital", dtype=Float64),
        Field(name="num_lab_procedures", dtype=Float64),
        Field(name="num_procedures", dtype=Float64),
        Field(name="num_medications", dtype=Float64),
        Field(name="number_outpatient", dtype=Float64),
        Field(name="number_emergency", dtype=Float64),
        Field(name="number_inpatient", dtype=Float64),
        Field(name="number_diagnoses", dtype=Float64),
        Field(name="admission_type_id", dtype=Int64),
        Field(name="insulin_up", dtype=Int64),
        Field(name="diabetes_med", dtype=Int64),
        Field(name="med_change", dtype=Int64),
    ],
    source=source,
    online=True,
)
