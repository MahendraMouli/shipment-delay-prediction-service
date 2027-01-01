import logging
import os
from dataclasses import dataclass
from typing import Any

import mlflow
from mlflow.sklearn import load_model as load_sklearn_model
from mlflow.tracking import MlflowClient


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedModel:
    """Container holding a loaded estimator and its Registry identity."""

    estimator: Any
    logged_model_id: str | None
    model_uri: str
    resolved_model_uri: str
    registered_model_name: str | None = None
    registered_model_version: str | None = None
    model_alias: str | None = None


def extract_logged_model_id(version_info) -> str | None:
    """Extract the logged model ID from a Registry ModelVersion."""

    # Prefer the explicit model_id when available.
    if version_info.model_id:
        return version_info.model_id

    # MLflow 3 can expose the logged model ID through source.
    source = (version_info.source or "").strip()

    prefix = "models:/"

    if not source.startswith(prefix):
        return None

    source_reference = source.removeprefix(prefix)

    # Accept only a direct logged-model URI: models:/m-...
    if (
        source_reference.startswith("m-")
        and "/" not in source_reference
        and "@" not in source_reference
    ):
        return source_reference

    return None

def resolve_model_uri(
    model_uri: str,
    client: MlflowClient,
) -> tuple[str | None, str, str | None, str | None, str | None]:
    """Resolve a logged-model ID, Registry alias, or fixed version URI."""

    reference = model_uri.removeprefix("models:/").strip()

    if not reference:
        raise ValueError("MLFLOW_MODEL_URI contains an empty reference.")

    # Registry alias: models:/registered-name@alias
    if "@" in reference:
        if reference.count("@") != 1 or "/" in reference:
            raise ValueError("Invalid MLflow Registry alias URI.")

        model_name, alias = reference.rsplit("@", 1)

        if not model_name or not alias:
            raise ValueError("Registry model name and alias are required.")

        version_info = client.get_model_version_by_alias(
            name=model_name,
            alias=alias,
        )

        version = str(version_info.version)
     
        model_id = extract_logged_model_id(version_info)

        resolved_uri = f"models:/{model_name}/{version}"

        LOGGER.info(
            "Resolved model alias '%s' to version %s",
            alias,
            version,
        )

        return (
            model_id,
            resolved_uri,
            model_name,
            version,
            alias,
        )

    # Explicit Registry version: models:/registered-name/version
    if "/" in reference:
        model_name, version = reference.rsplit("/", 1)

        if not model_name or not version.isdigit():
            raise ValueError("Invalid registered model version URI.")

        version_info = client.get_model_version(
            name=model_name,
            version=version,
        )

        model_id = extract_logged_model_id(version_info)
        resolved_uri = f"models:/{model_name}/{version_info.version}"


        return (
            model_id,
            resolved_uri,
            model_name,
            str(version_info.version),
            None,
        )

    # Direct logged-model ID: models:/m-...
    if not reference.startswith("m-"):
        raise ValueError(
            "Expected a logged-model ID or registered model URI."
        )

    return reference, model_uri, None, None, None


def load_model() -> LoadedModel:
    """Resolve and load a trained model from MLflow."""

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://127.0.0.1:5001",
    ).strip()

    model_uri = os.getenv("MLFLOW_MODEL_URI", "").strip()

    if not tracking_uri:
        raise ValueError("MLFLOW_TRACKING_URI cannot be empty.")

    if not model_uri:
        raise ValueError("MLFLOW_MODEL_URI is not configured.")

    if not model_uri.startswith("models:/"):
        raise ValueError(
            "Unsupported MLFLOW_MODEL_URI. Expected one of: "
            "models:/<model_id>, "
            "models:/<registered_model_name>/<version>, "
            "or models:/<registered_model_name>@<alias>."
        )

    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient(
        tracking_uri=tracking_uri,
    )

    LOGGER.info("MLflow tracking URI: %s", tracking_uri)
    LOGGER.info("Configured model reference: %s", model_uri)

    try:
        (
            model_id,
            resolved_uri,
            registered_model_name,
            registered_model_version,
            model_alias,
        ) = resolve_model_uri(model_uri, client)

        LOGGER.info("Loading resolved model URI: %s", resolved_uri)

        estimator = load_sklearn_model(resolved_uri)

    except Exception as exc:
        LOGGER.exception("Failed to load configured MLflow model.")

        raise RuntimeError(
            f"Could not load MLflow model: {model_uri}"
        ) from exc

    if not callable(getattr(estimator, "predict_proba", None)):
        raise TypeError(
            "Loaded model does not implement predict_proba()."
        )

    LOGGER.info(
        "Model loaded successfully: "
        "logged_model_id=%s, registered_model=%s, "
        "version=%s, alias=%s",
        model_id,
        registered_model_name,
        registered_model_version,
        model_alias,
    )

    return LoadedModel(
        estimator=estimator,
        logged_model_id=model_id,
        model_uri=model_uri,
        resolved_model_uri=resolved_uri,
        registered_model_name=registered_model_name,
        registered_model_version=registered_model_version,
        model_alias=model_alias,
    )