import logging
from typing import Any

import numpy as np
import pandas as pd

from src.inference.model_loader import LoadedModel
from src.inference.schemas import (
    PredictionResponse,
    ShipmentFeatures,
)


LOGGER = logging.getLogger(__name__)


# Must match the training pipeline's feature contract.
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


def predict_shipment(
    loaded_model: LoadedModel,
    shipment: ShipmentFeatures,
    threshold: float,
) -> PredictionResponse:
    """Generate a shipment-delay prediction."""

    # Validate the classification threshold.
    threshold = float(threshold)

    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")

    model: Any = loaded_model.estimator

    # Convert the validated Pydantic object into a dictionary.
    shipment_data = shipment.model_dump()

    # Verify that the incoming data matches the model feature contract.
    missing_features = set(FEATURE_COLUMNS) - set(shipment_data)
    unexpected_features = set(shipment_data) - set(FEATURE_COLUMNS)

    if missing_features or unexpected_features:
        raise ValueError(
            f"Feature mismatch. Missing: {sorted(missing_features)}, "
            f"Unexpected: {sorted(unexpected_features)}"
        )

    # Construct a single-row DataFrame with the exact training feature order.
    features_df = pd.DataFrame(
        [shipment_data],
        columns=FEATURE_COLUMNS,
    )

    # Keep numeric input types consistent with the MLflow model signature.
    features_df[NUMERIC_FEATURES] = (
        features_df[NUMERIC_FEATURES].astype("float64")
    )

    # Retrieve the classifier's actual class ordering.
    classes = getattr(model, "classes_", None)

    if classes is None:
        named_steps = getattr(model, "named_steps", {})
        classifier = named_steps.get("classifier")
        classes = getattr(classifier, "classes_", None)

    if classes is None:
        raise RuntimeError("Loaded model does not expose its class labels.")

    positive_class_indices = np.flatnonzero(
        np.asarray(classes) == 1
    )

    if len(positive_class_indices) != 1:
        raise RuntimeError(
            "Expected exactly one positive class with label 1."
        )

    positive_class_index = int(positive_class_indices[0])

    # Generate prediction probabilities.
    probabilities = np.asarray(
        model.predict_proba(features_df),
        dtype="float64",
    )

    if (
        probabilities.ndim != 2
        or probabilities.shape[0] != 1
        or positive_class_index >= probabilities.shape[1]
    ):
        raise RuntimeError("Unexpected model probability output shape.")

    delay_probability = float(
        probabilities[0, positive_class_index]
    )

    if not np.isfinite(delay_probability) or not 0.0 <= delay_probability <= 1.0:
        raise RuntimeError("Model returned an invalid delay probability.")

    # Convert the probability into a binary prediction.
    predicted_is_delayed = bool(
        delay_probability >= threshold
    )

    LOGGER.debug(
        "Prediction completed: model_id=%s",
        loaded_model.logged_model_id,
    )

    return PredictionResponse(
        delay_probability=delay_probability,
        predicted_is_delayed=predicted_is_delayed,
        threshold=threshold,
        model_id=loaded_model.logged_model_id,
    )