# BigQuery SQL workflow

These SQL files make the BigQuery work for the shipment-delay project repeatable and reviewable in Git.

## Project resources

- GCP project: `project-f718dbaa-5c4f-488f-95a`
- BigQuery dataset: `shipment_ml`
- Raw table: `shipment_ml.shipments_raw`
- Curated view: `shipment_ml.shipments_curated`
- BigQuery ML model: `shipment_ml.shipment_delay_logreg_v1`
- Intended location: `us-central1`

The raw table already exists and was populated during the earlier project work. This SQL folder does not recreate or reload it. Terraform adoption/import of existing BigQuery resources will be handled separately.

## Execution order

| File | Purpose | Notes |
|---|---|---|
| `01_create_curated_view.sql` | Create the curated view and derive model features | Replaces the existing view definition |
| `02_data_quality_checks.sql` | Check row count, nulls, duplicate IDs and target labels | Run before training |
| `03_label_distribution.sql` | Inspect on-time/delayed class balance | Useful for understanding class imbalance |
| `04_train_bqml_logistic_regression.sql` | Train or replace the BQML Logistic Regression model | Can incur BigQuery ML charges; run intentionally |
| `05_evaluate_bqml_model.sql` | Evaluate using the model's custom split | Default model evaluation |
| `06_confusion_matrix.sql` | Confusion matrix on the October-December 2025 window | Threshold 0.5 |
| `07_threshold_analysis.sql` | Compare metrics across thresholds | Exploratory only; the evaluation window has already been used |
| `08_batch_predictions_top_risk.sql` | Score the evaluation window and inspect the top 20 risk scores | Retrospective evaluation/inspection, not a prospective production scoring job |

Run the files in order when recreating the analytical workflow. For routine checks, run only the relevant query rather than retraining the model.

## Important modelling notes

- `actual_delivery_time` and `delay_minutes` are post-delivery fields and are excluded from model inputs to prevent target leakage.
- The chronological split is January-September 2025 for training and October-December 2025 for evaluation.
- The October-December 2025 window has already been used for model comparison and threshold exploration. It must not be described as an untouched final test set.
- The 0.17 threshold identified during exploration is not a production-approved threshold. A later workflow should create separate train, validation and final test time windows and choose a threshold based on business costs.
- `08_batch_predictions_top_risk.sql` is reconstructed from the project's feature contract and BigQuery ML prediction output schema. It should be run once in BigQuery to verify the output schema before being treated as a previously executed query.

## Source and provenance

- Files `01`, `04`, `05`, `06` and `07` preserve the queries in the user's existing `docs/bigquery.md` notes, with formatting and explanatory comments added.
- `02` and `03` are repeatable checks based on the schema and validation work already recorded in project progress.
- `08` is a reconstructed batch-prediction query, not a verbatim copy of the earlier console query.
