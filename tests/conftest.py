from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from src.inference.model_loader import LoadedModel
from tests.fakes import FakeEstimator


@pytest.fixture

def fake_estimator() -> FakeEstimator:
    return FakeEstimator()


@pytest.fixture

def loaded_model(fake_estimator: FakeEstimator) -> LoadedModel:
    return LoadedModel(
        estimator=fake_estimator,
        logged_model_id="m-test-model-123",
        model_uri="models:/m-test-model-123",
        resolved_model_uri="models:/m-test-model-123",
    )


@pytest.fixture

def valid_shipment_payload() -> dict[str, object]:
    return {
        "origin_region": "North",
        "destination_region": "West",
        "distance_km": 269.29,
        "package_weight_kg": 10.22,
        "package_type": "Small Parcel",
        "service_level": "2-Day",
        "pickup_hour": 14,
        "day_of_week": "Sunday",
        "weather_condition": "Clear",
        "traffic_level": "Low",
        "shipment_month": 2,
        "promised_delivery_hour": 23,
    }


@pytest.fixture

def api_client(
    monkeypatch: pytest.MonkeyPatch,
    loaded_model: LoadedModel,
) -> Iterator[TestClient]:
    """Start the app with a fake model, avoiding a real MLflow dependency."""
    import importlib

    main_module = importlib.import_module("src.inference.main")

    monkeypatch.setattr(main_module, "load_model", lambda: loaded_model)
    monkeypatch.setenv("PREDICTION_THRESHOLD", "0.5")

    with TestClient(main_module.app) as client:
        yield client
