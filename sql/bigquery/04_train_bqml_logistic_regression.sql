-- Train or replace the BigQuery ML Logistic Regression baseline.
-- Source: docs/bigquery.md, section 2.
-- IMPORTANT: CREATE OR REPLACE MODEL retrains/replaces this model and can incur
-- BigQuery ML charges. Run only when you intentionally want to retrain it.
-- The October-December 2025 window has already been used for model evaluation
-- and threshold exploration; it is not an untouched final test set.

CREATE OR REPLACE MODEL
  `project-f718dbaa-5c4f-488f-95a.shipment_ml.shipment_delay_logreg_v1`
OPTIONS (
  MODEL_TYPE = 'LOGISTIC_REG',
  INPUT_LABEL_COLS = ['is_delayed'],
  DATA_SPLIT_METHOD = 'CUSTOM',
  DATA_SPLIT_COL = 'is_eval'
)
AS
SELECT
  -- Geographic features
  origin_region,
  destination_region,

  -- Shipment characteristics
  distance_km,
  package_weight_kg,
  package_type,
  service_level,

  -- Operational features
  pickup_hour,
  day_of_week,

  -- Environmental features
  weather_condition,
  traffic_level,

  -- Derived features
  shipment_month,
  promised_delivery_hour,

  -- Prediction target
  is_delayed,

  -- TRUE = evaluation, FALSE = training
  shipment_date >= DATE '2025-10-01' AS is_eval
FROM
  `project-f718dbaa-5c4f-488f-95a.shipment_ml.shipments_curated`;
