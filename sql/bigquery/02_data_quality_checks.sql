-- Repeatable data-quality checks for the curated shipment view.
-- Source: reconstructed from the checks recorded in docs/PROJECT_CONTEXT.md.
-- Run each SELECT and inspect its result before training or scoring.

-- 1. Basic row count.
SELECT
  COUNT(*) AS total_rows
FROM
  `project-f718dbaa-5c4f-488f-95a.shipment_ml.shipments_curated`;

-- 2. NULL checks for the model input features and target.
SELECT
  COUNTIF(shipment_id IS NULL) AS null_shipment_id,
  COUNTIF(shipment_date IS NULL) AS null_shipment_date,
  COUNTIF(origin_region IS NULL) AS null_origin_region,
  COUNTIF(destination_region IS NULL) AS null_destination_region,
  COUNTIF(distance_km IS NULL) AS null_distance_km,
  COUNTIF(package_weight_kg IS NULL) AS null_package_weight_kg,
  COUNTIF(package_type IS NULL) AS null_package_type,
  COUNTIF(service_level IS NULL) AS null_service_level,
  COUNTIF(pickup_hour IS NULL) AS null_pickup_hour,
  COUNTIF(day_of_week IS NULL) AS null_day_of_week,
  COUNTIF(weather_condition IS NULL) AS null_weather_condition,
  COUNTIF(traffic_level IS NULL) AS null_traffic_level,
  COUNTIF(shipment_month IS NULL) AS null_shipment_month,
  COUNTIF(promised_delivery_hour IS NULL) AS null_promised_delivery_hour,
  COUNTIF(is_delayed IS NULL) AS null_is_delayed
FROM
  `project-f718dbaa-5c4f-488f-95a.shipment_ml.shipments_curated`;

-- 3. Duplicate shipment IDs.
-- A healthy result has duplicate_shipment_id_groups = 0 and duplicate_rows_beyond_first = 0.
SELECT
  COUNT(*) AS duplicate_shipment_id_groups,
  COALESCE(SUM(row_count - 1), 0) AS duplicate_rows_beyond_first
FROM (
  SELECT
    shipment_id,
    COUNT(*) AS row_count
  FROM
    `project-f718dbaa-5c4f-488f-95a.shipment_ml.shipments_curated`
  GROUP BY
    shipment_id
  HAVING
    COUNT(*) > 1
);

-- 4. Target-label validation. A healthy result has invalid_target_rows = 0.
SELECT
  COUNTIF(is_delayed IS NULL OR is_delayed NOT IN (0, 1)) AS invalid_target_rows
FROM
  `project-f718dbaa-5c4f-488f-95a.shipment_ml.shipments_curated`;
