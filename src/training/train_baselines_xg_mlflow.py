#!/usr/bin/env python3
"""Train comparable Logistic Regression and XGBoost shipment-delay baselines.

Both models use the same feature contract, chronological split, and 0.5
classification threshold. The October-December window is an evaluation window
for this learning experiment; do not use it repeatedly for hyperparameter or
threshold selection and then describe it as an untouched final test set.

Target leakage is prevented by excluding actual_delivery_time and
 delay_minutes from model inputs.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn as mlflow_sklearn
import numpy as np
import pandas as pd
import sklearn
import xgboost
from mlflow.models import infer_signature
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
from xgboost import XGBClassifier # pyright: ignore

LOGGER = logging.getLogger("shipment_baselines")

TARGET_COLUMN = "is_delayed"
DEFAULT_EVALUATION_START = "2025-10-01"
RANDOM_STATE = 42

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
        help="Path to the generated shipment CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/baseline_v1"),
        help=(
            "Logistic Regression artifact directory. XGBoost and comparison "
            "artifacts are written to sibling directories."
        ),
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
        help="Classification threshold used for both models (default: 0.5).",
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001"),
        help="MLflow Tracking Server URI (default: http://127.0.0.1:5001).",
    )
    parser.add_argument(
        "--experiment-name",
        default="shipment-delay-prediction",
        help="MLflow experiment that groups this project's runs.",
    )
    return parser.parse_args()


def make_one_hot_encoder() -> OneHotEncoder:
    """Build an encoder compatible with both newer and older scikit-learn."""
    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True,
            dtype=np.float32,  # pyright: ignore[reportArgumentType]
        )
    except TypeError:  # scikit-learn before sparse_output was introduced
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=True,  # pyright: ignore[reportCallIssue]
            dtype=np.float32,  # pyright: ignore[reportArgumentType]
        )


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

    duplicate_count = int(df["shipment_id"].duplicated().sum())
    if duplicate_count:
        raise ValueError(f"Found {duplicate_count} duplicate shipment_id values.")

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
        raise ValueError(
            f"Found {bad_count} invalid or missing promised_delivery_time values."
        )

    # Match the derived features in the BigQuery curated view.
    df["shipment_month"] = shipment_dates.dt.month.astype("int64")
    # BigQuery TIMESTAMP hour extraction is UTC unless a timezone is specified.
    df["promised_delivery_hour"] = promised_ts.dt.hour.astype("int64")

    target = pd.Series(pd.to_numeric(df[TARGET_COLUMN], errors="coerce"))
    if bool(target.isna().any()):
        raise ValueError("is_delayed contains missing or non-numeric values.")
    observed_labels = set(target.unique().tolist())
    if not observed_labels.issubset({0, 1}):
        raise ValueError(f"is_delayed must contain only 0 and 1; found: {observed_labels}")
    df[TARGET_COLUMN] = target.astype("int64")

    for column in NUMERIC_FEATURES:
        df[column] = pd.to_numeric(df[column], errors="raise")

    return df


def build_preprocessor(*, scale_numeric: bool) -> ColumnTransformer:
    """Create train-fitted preprocessing; scaling is only used for Logistic Regression."""
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", make_one_hot_encoder()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_logistic_pipeline() -> Pipeline:
    classifier = LogisticRegression(
        solver="lbfgs",
        max_iter=2_000,
        class_weight=None,
        random_state=RANDOM_STATE,
    )
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("classifier", classifier),
        ]
    )


def build_xgboost_pipeline() -> Pipeline:
    """A modest CPU-friendly tree baseline; no class reweighting or tuning yet."""
    classifier = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,
        reg_lambda=1.0,
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    return Pipeline(
        steps=[
            # Tree models do not need standardization; retain imputation and OHE.
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("classifier", classifier),
        ]
    )


def calculate_metrics(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    if len(np.unique(y_true)) != 2:
        raise ValueError("Evaluation data must contain both target classes (0 and 1).")

    predictions = (probabilities >= threshold).astype("int64")
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel() 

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


def train_and_evaluate(
    *,
    model_name: str,
    algorithm: str,
    pipeline: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_eval: pd.DataFrame,
    y_eval: pd.Series,
    evaluation_df: pd.DataFrame,
    input_csv: Path,
    evaluation_start: pd.Timestamp,
    threshold: float,
    output_dir: Path,
    majority_accuracy: float,
) -> dict[str, Any]:
    """Train one model and record its parameters, metrics, model, and artifacts."""
    LOGGER.info("Training %s...", model_name)
    result: dict[str, Any] | None = None

    # This script is called from the parent comparison run in main().
    with mlflow.start_run(run_name=algorithm, nested=True) as run:
        training_started = time.perf_counter()
        pipeline.fit(x_train, y_train)
        training_seconds = time.perf_counter() - training_started

        probabilities = pipeline.predict_proba(x_eval)[:, 1]
        metrics = calculate_metrics(y_eval.to_numpy(), probabilities, threshold)

        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = output_dir / f"{model_name}.joblib"
        metrics_path = output_dir / "metrics.json"
        predictions_path = output_dir / "evaluation_predictions.csv"

        # Preserve the project's existing local artifacts in addition to MLflow copies.
        joblib.dump(pipeline, model_path, compress=3)

        predictions_df = pd.DataFrame(
            {
                "shipment_id": evaluation_df["shipment_id"].to_numpy(),
                "shipment_date": evaluation_df["shipment_date"].dt.strftime("%Y-%m-%d").to_numpy(),
                "actual_is_delayed": y_eval.to_numpy(),
                "delay_probability": probabilities,
                "predicted_is_delayed": (probabilities >= threshold).astype("int64"),
            }
        )
        predictions_df.to_csv(predictions_path, index=False)

        metrics_document = {
            "model_name": model_name,
            "algorithm": algorithm,
            "input_csv": str(input_csv),
            "evaluation_start_date": evaluation_start.strftime("%Y-%m-%d"),
            "threshold": threshold,
            "training_seconds": training_seconds,
            "row_counts": {
                "training": int(len(x_train)),
                "evaluation": int(len(x_eval)),
            },
            "class_distribution": {
                "training_delayed_share": float(y_train.mean()),
                "evaluation_delayed_share": float(y_eval.mean()),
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
                "xgboost": xgboost.__version__,
            },
        }
        metrics_path.write_text(json.dumps(metrics_document, indent=2), encoding="utf-8")

        # Log the classifier's actual configuration rather than maintaining a second
        # hard-coded copy of the hyperparameters in the tracking code.
        classifier_params = pipeline.named_steps["classifier"].get_params(deep=False)
        logged_params: dict[str, Any] = {
            "model_name": model_name,
            "algorithm": algorithm,
            "input_file": input_csv.name,
            "evaluation_start_date": evaluation_start.strftime("%Y-%m-%d"),
            "threshold": threshold,
            "training_rows": len(x_train),
            "evaluation_rows": len(x_eval),
            "training_delayed_share": float(y_train.mean()),
            "evaluation_delayed_share": float(y_eval.mean()),
            "numeric_features": ",".join(NUMERIC_FEATURES),
            "categorical_features": ",".join(CATEGORICAL_FEATURES),
            "numeric_scaling": algorithm == "Logistic Regression",
            "categorical_encoding": "one_hot",
            "split_strategy": "chronological",
        }
        for key, value in classifier_params.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                logged_params[f"classifier.{key}"] = "None" if value is None else value
        mlflow.log_params(logged_params)

        mlflow.set_tags(
            {
                "model_family": algorithm,
                "dataset": input_csv.name,
                "split_strategy": "chronological",
                "evaluation_window": f"{evaluation_start.strftime('%Y-%m-%d')} onward; reused for baseline comparison",
                "target": TARGET_COLUMN,
                "leakage_features_excluded": "true",
            }
        )

        confusion = metrics["confusion_matrix"]
        mlflow_metrics = {
            key: float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float, np.number))
        }
        mlflow_metrics.update(
            {
                "training_seconds": float(training_seconds),
                "majority_class_accuracy": float(majority_accuracy),
                "confusion_matrix_tn": float(confusion["true_negative"]),
                "confusion_matrix_fp": float(confusion["false_positive"]),
                "confusion_matrix_fn": float(confusion["false_negative"]),
                "confusion_matrix_tp": float(confusion["true_positive"]),
            }
        )
        mlflow.log_metrics(mlflow_metrics)

        # Store evaluation outputs as run artifacts. The MLflow model is logged
        # separately using the sklearn flavor so it can later be loaded/deployed.
        mlflow.log_artifact(str(metrics_path), artifact_path="evaluation")
        mlflow.log_artifact(str(predictions_path), artifact_path="evaluation")

        input_example = x_eval.head(5).copy()
        input_example[NUMERIC_FEATURES] = (
            input_example[NUMERIC_FEATURES].astype("float64")
        )
        signature = infer_signature(
            input_example,
            pipeline.predict(input_example)
        )

        trusted_types = ["numpy.dtype"]

        if algorithm == "XGBoost":
            trusted_types.extend(
                [
                    "xgboost.core.Booster",
                    "xgboost.sklearn.XGBClassifier",
                ]
            )

        mlflow_sklearn.log_model(
            sk_model=pipeline,
            name="model",
            signature=signature,
            input_example=input_example,
            serialization_format="skops",
            skops_trusted_types=trusted_types,
        )
        run_id = run.info.run_id

        LOGGER.info(
            "%s trained in %.2f seconds; accuracy=%.4f precision=%.4f recall=%.4f "
            "F1=%.4f ROC-AUC=%.4f PR-AUC=%.4f",
            model_name,
            training_seconds,
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
            metrics["roc_auc"],
            metrics["pr_auc_average_precision"],
        )
        print(f"\n=== {algorithm} evaluation ===")
        print(f"Training time:         {training_seconds:.2f} seconds")
        print(f"Threshold:             {threshold:.2f}")
        print(f"Accuracy:              {metrics['accuracy']:.4f}")
        print(f"Precision:             {metrics['precision']:.4f}")
        print(f"Recall:                {metrics['recall']:.4f}")
        print(f"F1:                    {metrics['f1']:.4f}")
        print(f"ROC-AUC:               {metrics['roc_auc']:.4f}")
        print(f"PR-AUC (avg precision): {metrics['pr_auc_average_precision']:.4f}")
        print("Confusion matrix [ [TN, FP], [FN, TP] ]:")
        print(
            "  [[{tn}, {fp}],\n   [{fn}, {tp}]]".format(
                tn=metrics["confusion_matrix"]["true_negative"],
                fp=metrics["confusion_matrix"]["false_positive"],
                fn=metrics["confusion_matrix"]["false_negative"],
                tp=metrics["confusion_matrix"]["true_positive"],
            )
        )
        print(f"Saved model:            {model_path}")
        print(f"Saved metrics:          {metrics_path}")
        print(f"Saved predictions:      {predictions_path}")
        print(f"MLflow run ID:          {run_id}")

        result = {
            "model_name": model_name,
            "algorithm": algorithm,
            "training_seconds": training_seconds,
            "mlflow_run_id": run_id,
            **metrics,
        }

    if result is None:
        raise RuntimeError(f"MLflow run for {model_name} did not produce a result.")

    return result

def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if not 0.0 < args.threshold < 1.0:
        raise ValueError("--threshold must be greater than 0 and less than 1.")

    evaluation_start = pd.Timestamp(args.evaluation_start)
    if not isinstance(evaluation_start, pd.Timestamp):
        raise ValueError("--evaluation-start must be a valid date.")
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
    LOGGER.info("Using identical features, split, and threshold=%.2f for both models.", args.threshold)

    # Configure the client to send runs to the Tracking Server, not directly to SQLite.
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)
    LOGGER.info("MLflow tracking URI: %s", mlflow.get_tracking_uri())
    LOGGER.info("MLflow experiment: %s", args.experiment_name)

    evaluation_rows = []
    majority_class = int(y_eval.value_counts().idxmax())
    majority_accuracy = float((y_eval.to_numpy() == majority_class).mean())

    # Parent run groups the model-specific child runs and owns the comparison report.
    with mlflow.start_run(run_name="baseline-model-comparison"):
        mlflow.log_params(
            {
                "input_file": args.input.name,
                "evaluation_start_date": evaluation_start.strftime("%Y-%m-%d"),
                "threshold": args.threshold,
                "total_rows": len(df),
                "training_rows": len(train_df),
                "evaluation_rows": len(evaluation_df),
                "feature_count": len(FEATURE_COLUMNS),
                "split_strategy": "chronological",
            }
        )
        mlflow.log_metrics({"majority_class_accuracy": majority_accuracy})
        mlflow.set_tags(
            {
                "run_purpose": "compare_logistic_regression_and_xgboost",
                "dataset": args.input.name,
                "target": TARGET_COLUMN,
                "evaluation_window": f"{evaluation_start.strftime('%Y-%m-%d')} onward; reused for baseline comparison",
            }
        )

        lr_result = train_and_evaluate(
            model_name="shipment_delay_logreg_sklearn_v1",
            algorithm="Logistic Regression",
            pipeline=build_logistic_pipeline(),
            x_train=x_train,
            y_train=y_train,
            x_eval=x_eval,
            y_eval=y_eval,
            evaluation_df=evaluation_df,
            input_csv=args.input,
            evaluation_start=evaluation_start,
            threshold=args.threshold,
            output_dir=args.output_dir,
            majority_accuracy=majority_accuracy,
        )
        evaluation_rows.append(lr_result)

        xgb_output_dir = args.output_dir.parent / "xgboost_v1"
        xgb_result = train_and_evaluate(
            model_name="shipment_delay_xgboost_v1",
            algorithm="XGBoost",
            pipeline=build_xgboost_pipeline(),
            x_train=x_train,
            y_train=y_train,
            x_eval=x_eval,
            y_eval=y_eval,
            evaluation_df=evaluation_df,
            input_csv=args.input,
            evaluation_start=evaluation_start,
            threshold=args.threshold,
            output_dir=xgb_output_dir,
            majority_accuracy=majority_accuracy,
        )
        evaluation_rows.append(xgb_result)

        comparison_dir = args.output_dir.parent / "model_comparison"
        comparison_dir.mkdir(parents=True, exist_ok=True)
        comparison_df = pd.DataFrame(
            [
                {
                    "model": row["algorithm"],
                    "threshold": row["threshold"],
                    "accuracy": row["accuracy"],
                    "precision": row["precision"],
                    "recall": row["recall"],
                    "f1": row["f1"],
                    "roc_auc": row["roc_auc"],
                    "pr_auc_average_precision": row["pr_auc_average_precision"],
                    "training_seconds": row["training_seconds"],
                }
                for row in evaluation_rows
            ]
        )
        comparison_csv = comparison_dir / "model_comparison.csv"
        comparison_json = comparison_dir / "model_comparison.json"
        comparison_df.to_csv(comparison_csv, index=False)
        comparison_json.write_text(json.dumps(evaluation_rows, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(comparison_csv), artifact_path="comparison")
        mlflow.log_artifact(str(comparison_json), artifact_path="comparison")

        # Summary metrics on the parent run make the comparison easy to filter in the UI.
        for row in evaluation_rows:
            prefix = "logreg" if row["algorithm"] == "Logistic Regression" else "xgboost"
            mlflow.log_metrics(
                {
                    f"{prefix}_f1": float(row["f1"]),
                    f"{prefix}_roc_auc": float(row["roc_auc"]),
                    f"{prefix}_pr_auc": float(row["pr_auc_average_precision"]),
                }
            )

        print("\n=== Dataset and baseline reference ===")
        print(f"Training rows:          {len(train_df)}")
        print(f"Evaluation rows:        {len(evaluation_df)}")
        print(f"Majority-class model:   always predict {majority_class}")
        print(f"Majority-class accuracy:{majority_accuracy:.4f}")
        print("\n=== Model comparison ===")
        print(comparison_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
        print(f"\nComparison CSV:         {comparison_csv}")
        print(f"Comparison JSON:        {comparison_json}")
        print(f"\nView experiment in MLflow: {args.tracking_uri}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        LOGGER.error("Training failed: %s", exc)
        raise SystemExit(1) from exc
