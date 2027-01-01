-- Score the October-December 2025 evaluation window and inspect the 20
-- shipments with the highest predicted probability of delay.
-- Reconstructed from the project context: the exact earlier query was not
-- present in docs/bigquery.md, so this version follows the documented feature
-- contract and BigQuery ML.PREDICT output schema.
-- The target (is_delayed) is deliberately excluded from the model input and
-- joined back only after prediction for retrospective comparison.

WITH prediction_input AS (
  SELECT
    shipment_id,
    shipment_date,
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
    promised_delivery_hour
  FROM
    `project-f718dbaa-5c4f-488f-95a.shipment_ml.shipments_curated`
  WHERE
    shipment_date >= DATE '2025-10-01'
),
scored AS (
  SELECT
    *
  FROM
    ML.PREDICT(
      MODEL `project-f718dbaa-5c4f-488f-95a.shipment_ml.shipment_delay_logreg_v1`,
      (SELECT * FROM prediction_input),
      STRUCT(0.5 AS threshold)
    )
),
scored_with_probability AS (
  SELECT
    shipment_id,
    shipment_date,
    SAFE_CAST(predicted_is_delayed AS INT64) AS predicted_is_delayed,
    (
      SELECT
        probability.prob
      FROM
        UNNEST(predicted_is_delayed_probs) AS probability
      WHERE
        probability.label = '1'
    ) AS delay_probability
  FROM
    scored
)
SELECT
  predictions.shipment_id,
  predictions.shipment_date,
  predictions.predicted_is_delayed,
  predictions.delay_probability,
  actual.is_delayed AS actual_is_delayed
FROM
  scored_with_probability AS predictions
JOIN
  `project-f718dbaa-5c4f-488f-95a.shipment_ml.shipments_curated` AS actual
USING
  (shipment_id)
ORDER BY
  delay_probability DESC
LIMIT 20;
