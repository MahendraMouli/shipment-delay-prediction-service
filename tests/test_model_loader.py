from __future__ import annotations

import pytest

from src.inference import model_loader
from tests.fakes import FakeEstimator


@pytest.fixture
def model_loader_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.test:5001")
    monkeypatch.setenv("MLFLOW_MODEL_URI", "models:/m-test-model-123")


def test_load_model_success(
    monkeypatch: pytest.MonkeyPatch,
    model_loader_environment: None,
) -> None:
    estimator = FakeEstimator()
    calls: dict[str, str] = {}

    monkeypatch.setattr(
        model_loader.mlflow,
        "set_tracking_uri",
        lambda uri: calls.update(tracking_uri=uri),
    )
    monkeypatch.setattr(
        model_loader,
        "load_sklearn_model",
        lambda uri: calls.update(model_uri=uri) or estimator,
    )

    result = model_loader.load_model()

    assert result.estimator is estimator
    assert result.logged_model_id == "m-test-model-123"
    assert result.model_uri == "models:/m-test-model-123"
    assert calls == {
        "tracking_uri": "http://mlflow.test:5001",
        "model_uri": "models:/m-test-model-123",
    }


def test_load_model_requires_model_uri(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.test:5001")
    monkeypatch.setenv("MLFLOW_MODEL_URI", "")

    with pytest.raises(ValueError, match="MLFLOW_MODEL_URI is not configured"):
        model_loader.load_model()


def test_load_model_rejects_non_logged_model_uri(
    monkeypatch: pytest.MonkeyPatch,
    model_loader_environment: None,
) -> None:
    monkeypatch.setenv("MLFLOW_MODEL_URI", "runs:/some-run/model")

    with pytest.raises(ValueError, match="models:/<model_id>"):
        model_loader.load_model()


def test_load_model_rejects_model_without_predict_proba(
    monkeypatch: pytest.MonkeyPatch,
    model_loader_environment: None,
) -> None:
    monkeypatch.setattr(model_loader.mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(
        model_loader,
        "load_sklearn_model",
        lambda uri: object(),
    )

    with pytest.raises(TypeError, match="does not implement predict_proba"):
        model_loader.load_model()


def test_load_model_wraps_mlflow_loading_error(
    monkeypatch: pytest.MonkeyPatch,
    model_loader_environment: None,
) -> None:
    monkeypatch.setattr(model_loader.mlflow, "set_tracking_uri", lambda uri: None)

    def fail_loading(uri: str):
        raise OSError("artifact store unavailable")

    monkeypatch.setattr(
        model_loader,
        "load_sklearn_model",
        fail_loading,
    )

    with pytest.raises(RuntimeError, match="Could not load MLflow model"):
        model_loader.load_model()
