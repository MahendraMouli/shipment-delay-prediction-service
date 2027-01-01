-- Compute the confusion matrix on the October-December 2025 evaluation window.
-- Source: docs/bigquery.md, section 4.
-- The threshold is explicitly set to 0.5 for the baseline comparison.

SELECT
  *
FROM
  ML.CONFUSION_MATRIX(
    MODEL `project-f718dbaa-5c4f-488f-95a.shipment_ml.shipment_delay_logreg_v1`,
    (
      SELECT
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
        shipment_month,
        promised_delivery_hour,
        is_delayed
      FROM
        `project-f718dbaa-5c4f-488f-95a.shipment_ml.shipments_curated`
      WHERE
        shipment_date >= DATE '2025-10-01'
    ),
    STRUCT(0.5 AS threshold)
  );
