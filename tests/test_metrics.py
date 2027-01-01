from __future__ import annotations

import importlib

import pytest
from fastapi.testclient import TestClient


def test_metrics_endpoint_exposes_request_and_latency_metrics(
    api_client: TestClient,
) -> None:
    health_response = api_client.get("/healthz")
    assert health_response.status_code == 200

    response = api_client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "# HELP shipment_api_http_requests_total" in response.text
    assert (
        'shipment_api_http_requests_total{method="GET",route="/healthz",'
        'status_code="200"}'
    ) in response.text
    assert (
        'shipment_api_http_request_duration_seconds_count'
        '{method="GET",route="/healthz"}'
    ) in response.text


def test_metrics_endpoint_does_not_instrument_scrape_requests(
    api_client: TestClient,
) -> None:
    response = api_client.get("/metrics")

    assert response.status_code == 200
    assert 'route="/metrics"' not in response.text


def test_metrics_count_validation_errors(
    api_client: TestClient,
) -> None:
    response = api_client.post(
        "/v1/predict",
        json={"unexpected_field": "not-a-valid-shipment"},
    )

    assert response.status_code == 422

    metrics_response = api_client.get("/metrics")

    assert (
        'shipment_api_http_errors_total{method="POST",'
        'route="/v1/predict",status_code="422"}'
    ) in metrics_response.text


def test_metrics_count_prediction_errors(
    api_client: TestClient,
    valid_shipment_payload: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_module = importlib.import_module("src.inference.main")

    def fail_prediction(*args, **kwargs):
        raise RuntimeError("internal implementation detail")

    monkeypatch.setattr(main_module, "predict_shipment", fail_prediction)

    response = api_client.post(
        "/v1/predict",
        json=valid_shipment_payload,
    )

    assert response.status_code == 500

    metrics_response = api_client.get("/metrics")

    assert (
        'shipment_api_http_errors_total{method="POST",'
        'route="/v1/predict",status_code="500"}'
    ) in metrics_response.text
