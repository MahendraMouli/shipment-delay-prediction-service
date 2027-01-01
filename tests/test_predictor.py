from __future__ import annotations

import numpy as np
import pytest

from src.inference.model_loader import LoadedModel
from src.inference.predictor import (
    FEATURE_COLUMNS,
    predict_shipment,
)
from src.inference.schemas import ShipmentFeatures
from tests.fakes import FakeEstimator


def test_predict_shipment_returns_expected_response(
    loaded_model: LoadedModel,
    valid_shipment_payload: dict[str, object],
) -> None:
    shipment = ShipmentFeatures.model_validate(valid_shipment_payload)

    result = predict_shipment(
        loaded_model=loaded_model,
        shipment=shipment,
        threshold=0.5,
    )

    assert result.delay_probability == pytest.approx(0.75)
    assert result.predicted_is_delayed is True
    assert result.threshold == 0.5
    assert result.model_id == "m-test-model-123"


def test_predictor_builds_dataframe_with_training_feature_order(
    loaded_model: LoadedModel,
    fake_estimator: FakeEstimator,
    valid_shipment_payload: dict[str, object],
) -> None:
    shipment = ShipmentFeatures.model_validate(valid_shipment_payload)

    predict_shipment(loaded_model, shipment, threshold=0.5)

    assert fake_estimator.last_input is not None
    assert fake_estimator.last_input.columns.tolist() == FEATURE_COLUMNS
    assert len(fake_estimator.last_input) == 1


def test_predictor_finds_positive_class_when_class_order_is_reversed(
    valid_shipment_payload: dict[str, object],
) -> None:
    # classes_ is [1, 0], so the positive-class probability is column 0.
    estimator = FakeEstimator(probabilities=(0.8, 0.2), classes=(1, 0))
    model = LoadedModel(
        estimator=estimator,
        logged_model_id="m-reversed-classes",
        model_uri="models:/m-reversed-classes",
        resolved_model_uri="models:/m-reversed-classes",
    )
    shipment = ShipmentFeatures.model_validate(valid_shipment_payload)

    result = predict_shipment(model, shipment, threshold=0.5)

    assert result.delay_probability == pytest.approx(0.8)
    assert result.predicted_is_delayed is True


@pytest.mark.parametrize("threshold", [-0.01, 1.01, float("nan"), float("inf")])
def test_predictor_rejects_invalid_threshold(
    loaded_model: LoadedModel,
    valid_shipment_payload: dict[str, object],
    threshold: float,
) -> None:
    shipment = ShipmentFeatures.model_validate(valid_shipment_payload)

    with pytest.raises(ValueError, match="Threshold must be between 0 and 1"):
        predict_shipment(loaded_model, shipment, threshold)


def test_predictor_rejects_model_without_positive_class(
    valid_shipment_payload: dict[str, object],
) -> None:
    estimator = FakeEstimator(classes=(0, 2))
    model = LoadedModel(
        estimator=estimator,
        logged_model_id="m-invalid-classes",
        model_uri="models:/m-invalid-classes",
        resolved_model_uri="models:/m-invalid-classes",
    )
    shipment = ShipmentFeatures.model_validate(valid_shipment_payload)

    with pytest.raises(RuntimeError, match="positive class"):
        predict_shipment(model, shipment, threshold=0.5)


def test_predictor_rejects_invalid_probability_output(
    valid_shipment_payload: dict[str, object],
) -> None:
    estimator = FakeEstimator(probabilities=(0.2, 1.2))
    model = LoadedModel(
        estimator=estimator,
        logged_model_id="m-invalid-probability",
        model_uri="models:/m-invalid-probability",
        resolved_model_uri="models:/m-invalid-probability",
    )
    shipment = ShipmentFeatures.model_validate(valid_shipment_payload)

    with pytest.raises(RuntimeError, match="invalid delay probability"):
        predict_shipment(model, shipment, threshold=0.5)
