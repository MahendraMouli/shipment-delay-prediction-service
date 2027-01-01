-- Create the curated shipment view used by BigQuery ML and downstream analysis.
-- Source: docs/bigquery.md, section 1.
-- Post-delivery outcome fields (actual_delivery_time and delay_minutes) are
-- intentionally excluded to prevent target leakage.

CREATE OR REPLACE VIEW
  `project-f718dbaa-5c4f-488f-95a.shipment_ml.shipments_curated`
AS
SELECT
  shipment_id,
  CAST(shipment_date AS DATE) AS shipment_date,
  origin_region,
  destination_region,
  distance_km,
  package_weight_kg,
  package_type,
  service_level,
  pickup_hour,
  day_of_week,
  weather_condition,
  traffic_level,
  EXTRACT(MONTH FROM CAST(shipment_date AS DATE)) AS shipment_month,
  EXTRACT(HOUR FROM CAST(promised_delivery_time AS TIMESTAMP)) AS promised_delivery_hour,
  CAST(is_delayed AS INT64) AS is_delayed
FROM
  `project-f718dbaa-5c4f-488f-95a.shipment_ml.shipments_raw`;
