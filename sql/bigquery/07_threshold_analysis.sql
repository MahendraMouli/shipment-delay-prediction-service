-- Evaluate binary-classification performance over a range of thresholds.
-- Source: docs/bigquery.md, section 5.
-- IMPORTANT: This evaluation window has already been used for exploration.
-- Do not treat the selected threshold as an unbiased production threshold.

SELECT
  threshold,
  true_positives,
  false_positives,
  true_negatives,
  false_negatives,
  ROUND(
    SAFE_DIVIDE(
      true_positives,
      true_positives + false_positives
    ),
    4
  ) AS precision,
  ROUND(recall, 4) AS recall,
  ROUND(
    SAFE_DIVIDE(
      2 * true_positives,
      2 * true_positives + false_positives + false_negatives
    ),
    4
  ) AS f1_score,
  ROUND(
    SAFE_DIVIDE(
      false_positives,
      false_positives + true_negatives
    ),
    4
  ) AS false_positive_rate
FROM
  ML.ROC_CURVE(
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
    GENERATE_ARRAY(0.01, 0.50, 0.01)
  )
ORDER BY
  threshold DESC;
