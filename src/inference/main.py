import logging
import math
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.inference.metrics import PrometheusHTTPMiddleware
from src.inference.model_loader import LoadedModel, load_model
from src.inference.predictor import predict_shipment
from src.inference.schemas import PredictionResponse, ShipmentFeatures


LOGGER = logging.getLogger(__name__)


def get_prediction_threshold() -> float:
    """Read and validate the classification threshold."""

    raw_threshold = os.getenv("PREDICTION_THRESHOLD", "0.5")

    try:
        threshold = float(raw_threshold)
    except ValueError as exc:
        raise ValueError(
            "PREDICTION_THRESHOLD must be a valid number."
        ) from exc

    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(
            "PREDICTION_THRESHOLD must be between 0 and 1."
        )

    return threshold


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load application resources during startup and release them at shutdown."""

    LOGGER.info("Starting Shipment Delay Prediction API...")

    # Read application configuration.
    threshold = get_prediction_threshold()

    # Load the MLflow model once during application startup.
    loaded_model = load_model()

    # Store shared application resources in FastAPI application state.
    app.state.loaded_model = loaded_model
    app.state.prediction_threshold = threshold

    LOGGER.info(
        "Application ready. Model ID: %s | Threshold: %.2f",
        loaded_model.logged_model_id,
        threshold,
    )

    yield

    # Application shutdown.
    app.state.loaded_model = None

    LOGGER.info("Shipment Delay Prediction API shutting down.")


app = FastAPI(
    title="Shipment Delay Prediction API",
    description="Predict whether a shipment will be delivered late.",
    version="1.0.0",
    lifespan=lifespan,
)

# Keep one Uvicorn worker per container/pod when using the default
# process-local Prometheus registry. See the metrics module for details.
app.add_middleware(PrometheusHTTPMiddleware)


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Expose application and Python process metrics for Prometheus scraping."""

    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.get("/healthz", tags=["Health"])
def healthz():
    """Check whether the API process is running."""

    return {"status": "ok"}


@app.get("/readyz", tags=["Health"])
def readyz(request: Request):
    """Check whether the model has been loaded successfully."""

    loaded_model = getattr(
        request.app.state,
        "loaded_model",
        None,
    )

    if loaded_model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded.",
        )

    return {
        "status": "ready",
        "model_id": loaded_model.logged_model_id,
    }


@app.post(
    "/v1/predict",
    response_model=PredictionResponse,
    tags=["Predictions"],
)
def predict(
    shipment: ShipmentFeatures,
    request: Request,
):
    """Predict whether a shipment will be delayed."""

    loaded_model: LoadedModel | None = getattr(
        request.app.state,
        "loaded_model",
        None,
    )

    if loaded_model is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction service is not ready.",
        )

    threshold = request.app.state.prediction_threshold

    try:
        result = predict_shipment(
            loaded_model=loaded_model,
            shipment=shipment,
            threshold=threshold,
        )

        return result

    except Exception as exc:
        LOGGER.exception("Shipment prediction failed.")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check application logs.",
        ) from exc
