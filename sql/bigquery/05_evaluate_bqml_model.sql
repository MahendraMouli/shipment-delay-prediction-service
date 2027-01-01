-- Evaluate the BigQuery ML model using its configured custom data split.
-- Source: docs/bigquery.md, section 3.

SELECT
  *
FROM
  ML.EVALUATE(
    MODEL `project-f718dbaa-5c4f-488f-95a.shipment_ml.shipment_delay_logreg_v1`
  );
