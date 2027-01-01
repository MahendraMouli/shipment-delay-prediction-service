from __future__ import annotations

import importlib

import pytest
from fastapi.testclient import TestClient


def test_healthz_returns_200(api_client: TestClient) -> None:
    response = api_client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readyz_returns_loaded_model_id(api_client: TestClient) -> None:
    response = api_client.get("/readyz")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "model_id": "m-test-model-123",
    }


def test_readyz_returns_503_when_model_is_missing(api_client: TestClient) -> None:
    main_module = importlib.import_module("src.inference.main")
    main_module.app.state.loaded_model = None

    response = api_client.get("/readyz")

    assert response.status_code == 503
    assert response.json()["detail"] == "Model is not loaded."


def test_predict_returns_prediction(
    api_client: TestClient,
    valid_shipment_payload: dict[str, object],
) -> None:
    response = api_client.post("/v1/predict", json=valid_shipment_payload)

    assert response.status_code == 200
    body = response.json()
    assert body["delay_probability"] == pytest.approx(0.75)
    assert body["predicted_is_delayed"] is True
    assert body["threshold"] == 0.5
    assert body["model_id"] == "m-test-model-123"


def test_predict_rejects_hour_above_23(
    api_client: TestClient,
    valid_shipment_payload: dict[str, object],
) -> None:
    payload = {**valid_shipment_payload, "promised_delivery_hour": 48}

    response = api_client.post("/v1/predict", json=payload)

    assert response.status_code == 422
    assert any(
        error["loc"][-1] == "promised_delivery_hour"
        for error in response.json()["detail"]
    )


def test_predict_rejects_unknown_outcome_field(
    api_client: TestClient,
    valid_shipment_payload: dict[str, object],
) -> None:
    payload = {**valid_shipment_payload, "delay_minutes": 120}

    response = api_client.post("/v1/predict", json=payload)

    assert response.status_code == 422
    assert any(error["type"] == "extra_forbidden" for error in response.json()["detail"])


def test_predict_rejects_missing_required_feature(
    api_client: TestClient,
    valid_shipment_payload: dict[str, object],
) -> None:
    payload = dict(valid_shipment_payload)
    payload.pop("distance_km")

    response = api_client.post("/v1/predict", json=payload)

    assert response.status_code == 422
    assert any(error["loc"][-1] == "distance_km" for error in response.json()["detail"])


def test_predict_returns_generic_500_on_inference_failure(
    api_client: TestClient,
    valid_shipment_payload: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_module = importlib.import_module("src.inference.main")

    def fail_prediction(*args, **kwargs):
        raise RuntimeError("internal implementation detail")

    monkeypatch.setattr(main_module, "predict_shipment", fail_prediction)

    response = api_client.post("/v1/predict", json=valid_shipment_payload)

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Prediction failed. Check application logs."
    }
