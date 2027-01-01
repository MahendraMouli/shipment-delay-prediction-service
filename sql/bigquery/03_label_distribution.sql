-- Inspect the on-time/delayed class balance in the curated dataset.
-- Source: prior project analysis query.

SELECT
  is_delayed,
  COUNT(*) AS shipment_count,
  ROUND(
    COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (),
    2
  ) AS percentage
FROM
  `project-f718dbaa-5c4f-488f-95a.shipment_ml.shipments_curated`
GROUP BY
  is_delayed
ORDER BY
  is_delayed;
