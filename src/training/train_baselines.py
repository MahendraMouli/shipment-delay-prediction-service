#!/usr/bin/env python3
"""Train a reproducible scikit-learn Logistic Regression shipment-delay baseline.

This mirrors the BigQuery ML baseline's feature set and chronological split:
- Training: shipment_date < 2025-10-01
- Evaluation: shipment_date >= 2025-10-01

The script intentionally does not use actual_delivery_time or delay_minutes,
which are post-delivery fields and would leak the target.
"""

from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LOGGER = logging.getLogger("shipment_baseline")

TARGET_COLUMN = "is_delayed"
DEFAULT_EVALUATION_START = "2025-10-01"

NUMERIC_FEATURES = [
    "distance_km",
    "package_weight_kg",
    "pickup_hour",
    "shipment_month",
    "promised_delivery_hour",
]

CATEGORICAL_FEATURES = [
    "origin_region",
    "destination_region",
    "package_type",
    "service_level",
    "day_of_week",
    "weather_condition",
    "traffic_level",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_RAW_COLUMNS = [
    "shipment_id",
    "shipment_date",
    "origin_region",
    "destination_region",
    "distance_km",
    "package_weight_kg",
    "package_type",
    "service_level",
    "pickup_hour",
    "day_of_week",
    "weather_condition",
    "traffic_level",
    "promised_delivery_time",
    "actual_delivery_time",
    "delay_minutes",
    TARGET_COLUMN,
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/generated/shipments.csv"),
        help="Path to the generated shipment CSV (default: data/generated/shipments.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/baseline_v1"),
        help="Directory for the trained pipeline, metrics, and evaluation predictions.",
    )
    parser.add_argument(
        "--evaluation-start",
        default=DEFAULT_EVALUATION_START,
        help=f"First evaluation date, inclusive (default: {DEFAULT_EVALUATION_START}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Classification threshold for the primary reported metrics (default: 0.5).",
    )
    return parser.parse_args()


def load_and_prepare_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}. Run the project data generator first "
            "or pass the correct path with --input."
        )

    df = pd.read_csv(csv_path)
    missing_columns = sorted(set(REQUIRED_RAW_COLUMNS) - set(df.columns))
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {missing_columns}")

    if df.empty:
        raise ValueError("The input CSV contains no records.")

    shipment_ids = df["shipment_id"]
    has_null_ids = bool(shipment_ids.isna().any())
    has_blank_ids = bool(shipment_ids.astype(str).str.strip().eq("").any())
    if has_null_ids or has_blank_ids:
        raise ValueError("shipment_id contains NULL or blank values.")

    duplicate_count = int(shipment_ids.duplicated().sum())
    if duplicate_count:
        raise ValueError(f"Found {duplicate_count} duplicate shipment_id values.")

    # Parse dates before deriving the same two features used in the BQML view.
    shipment_dates = pd.to_datetime(df["shipment_date"], errors="coerce")
    df["shipment_date"] = shipment_dates
    if bool(shipment_dates.isna().any()):
        bad_count = int(shipment_dates.isna().sum())
        raise ValueError(f"Found {bad_count} invalid or missing shipment_date values.")

    promised_ts = pd.to_datetime(
        df["promised_delivery_time"], errors="coerce", utc=True
    )
    if promised_ts.isna().any():
        bad_count = int(promised_ts.isna().sum())
        raise ValueError(f"Found {bad_count} invalid or missing promised_delivery_time values.")

    df["shipment_month"] = shipment_dates.dt.month.astype("int64")
    # BigQuery EXTRACT(HOUR FROM TIMESTAMP) uses UTC unless a time zone is specified.
    df["promised_delivery_hour"] = promised_ts.dt.hour.astype("int64")

    target = pd.Series(pd.to_numeric(df[TARGET_COLUMN], errors="coerce"))
    if bool(target.isna().any()):
        raise ValueError("is_delayed contains missing or non-numeric values.")
    observed_labels = set(target.unique().tolist())
    if not observed_labels.issubset({0, 1}):
        raise ValueError(f"is_delayed must contain only 0 and 1; found: {observed_labels}")
    df[TARGET_COLUMN] = target.astype("int64")

    # Enforce numeric types instead of silently treating malformed values as categories.
    for column in NUMERIC_FEATURES:
        df[column] = pd.to_numeric(df[column], errors="raise")

    return df


def build_model_pipeline() -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    classifier = LogisticRegression(
        solver="lbfgs",
        max_iter=2_000,
        class_weight=None,  # Keep the natural class distribution for this baseline.
        random_state=42,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def calculate_metrics(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype("int64")
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()

    # Both classes must be present in the evaluation data for these ranking metrics.
    if len(np.unique(y_true)) != 2:
        raise ValueError("Evaluation data must contain both target classes (0 and 1).")

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        # sklearn's inferred signature types zero_division as str, but 0 is a valid value.
        "precision": float(precision_score(y_true, predictions, zero_division=0)),  # pyright: ignore[reportArgumentType]
        "recall": float(recall_score(y_true, predictions, zero_division=0)),  # pyright: ignore[reportArgumentType]
        "f1": float(f1_score(y_true, predictions, zero_division=0)),  # pyright: ignore[reportArgumentType]
        "roc_auc": float(roc_auc_score(y_true, probabilities)),  # pyright: ignore[reportArgumentType]
        "pr_auc_average_precision": float(average_precision_score(y_true, probabilities)),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if not 0.0 < args.threshold < 1.0:
        raise ValueError("--threshold must be greater than 0 and less than 1.")

    evaluation_start = pd.Timestamp(args.evaluation_start)
    df = load_and_prepare_data(args.input)

    evaluation_mask = df["shipment_date"] >= evaluation_start
    train_df = df.loc[~evaluation_mask].copy()
    evaluation_df = df.loc[evaluation_mask].copy()

    if train_df.empty or evaluation_df.empty:
        raise ValueError(
            "Chronological split produced an empty partition. Check --evaluation-start "
            "and the shipment_date range in the CSV."
        )

    for split_name, split_df in (("training", train_df), ("evaluation", evaluation_df)):
        labels = set(split_df[TARGET_COLUMN].unique().tolist())
        if labels != {0, 1}:
            raise ValueError(
                f"The {split_name} split must contain both labels 0 and 1; found {labels}."
            )

    x_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]
    x_eval = evaluation_df[FEATURE_COLUMNS]
    y_eval = evaluation_df[TARGET_COLUMN]

    LOGGER.info("Rows: total=%d, train=%d, evaluation=%d", len(df), len(train_df), len(evaluation_df))
    LOGGER.info(
        "Date ranges: train=%s..%s | evaluation=%s..%s",
        train_df["shipment_date"].min().date(),
        train_df["shipment_date"].max().date(),
        evaluation_df["shipment_date"].min().date(),
        evaluation_df["shipment_date"].max().date(),
    )
    LOGGER.info(
        "Delayed share: train=%.2f%% | evaluation=%.2f%%",
        100.0 * y_train.mean(),
        100.0 * y_eval.mean(),
    )

    model = build_model_pipeline()
    LOGGER.info("Training Logistic Regression baseline...")
    model.fit(x_train, y_train)

    classifier = model.named_steps["classifier"]
    positive_class_index = int(np.flatnonzero(classifier.classes_ == 1)[0])
    eval_probabilities = model.predict_proba(x_eval)[:, positive_class_index]
    metrics = calculate_metrics(y_eval.to_numpy(), eval_probabilities, args.threshold)

    # A useful reference: the accuracy of always predicting the majority class.
    majority_class = int(y_eval.value_counts().idxmax())
    majority_accuracy = float((y_eval == majority_class).mean())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "shipment_delay_logreg_sklearn_v1.joblib"
    metrics_path = args.output_dir / "metrics.json"
    predictions_path = args.output_dir / "evaluation_predictions.csv"

    joblib.dump(model, model_path, compress=3)

    predictions_df = pd.DataFrame(
        {
            "shipment_id": evaluation_df["shipment_id"].to_numpy(),
            "shipment_date": evaluation_df["shipment_date"].dt.strftime("%Y-%m-%d").to_numpy(),
            "actual_is_delayed": y_eval.to_numpy(),
            "delay_probability": eval_probabilities,
            "predicted_is_delayed": (eval_probabilities >= args.threshold).astype("int64"),
        }
    )
    predictions_df.to_csv(predictions_path, index=False)

    metrics_document = {
        "model_name": "shipment_delay_logreg_sklearn_v1",
        "algorithm": "LogisticRegression",
        "input_csv": str(args.input),
        "evaluation_start_date": evaluation_start.strftime("%Y-%m-%d"),
        "threshold": args.threshold,
        "row_counts": {
            "total": int(len(df)),
            "training": int(len(train_df)),
            "evaluation": int(len(evaluation_df)),
        },
        "class_distribution": {
            "training_delayed_share": float(y_train.mean()),
            "evaluation_delayed_share": float(y_eval.mean()),
        },
        "majority_class_baseline": {
            "predicted_class": majority_class,
            "accuracy": majority_accuracy,
        },
        "evaluation_metrics": metrics,
        "features": FEATURE_COLUMNS,
        "excluded_columns": [
            "shipment_id",
            "shipment_date",
            "promised_delivery_time",
            "actual_delivery_time",
            "delay_minutes",
            "is_delayed (target)",
        ],
        "library_versions": {
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
        },
    }
    metrics_path.write_text(json.dumps(metrics_document, indent=2), encoding="utf-8")

    print("\n=== Evaluation results ===")
    print(f"Threshold:             {args.threshold:.2f}")
    print(f"Accuracy:              {metrics['accuracy']:.4f}")
    print(f"Precision:             {metrics['precision']:.4f}")
    print(f"Recall:                {metrics['recall']:.4f}")
    print(f"F1:                    {metrics['f1']:.4f}")
    print(f"ROC-AUC:               {metrics['roc_auc']:.4f}")
    print(f"PR-AUC (avg precision):{metrics['pr_auc_average_precision']:.4f}")
    print("\n=== Confusion matrix ===")
    print("                 Predicted 0    Predicted 1")
    print(
        f"Actual 0         {metrics['confusion_matrix']['true_negative']:>10}"
        f"    {metrics['confusion_matrix']['false_positive']:>10}"
    )
    print(
        f"Actual 1         {metrics['confusion_matrix']['false_negative']:>10}"
        f"    {metrics['confusion_matrix']['true_positive']:>10}"
    )
    print("\n=== Majority-class reference ===")
    print(f"Always predict {majority_class}: accuracy={majority_accuracy:.4f}")
    print("\nSaved artifacts:")
    print(f"  Model:       {model_path}")
    print(f"  Metrics:     {metrics_path}")
    print(f"  Predictions: {predictions_path}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        LOGGER.error("Training failed: %s", exc)
        raise SystemExit(1) from exc
