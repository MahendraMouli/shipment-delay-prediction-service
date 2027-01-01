from pydantic import BaseModel, ConfigDict, Field


class ShipmentFeatures(BaseModel):
    """Validated input features required by the shipment-delay model."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    # Geographic features
    origin_region: str = Field(min_length=1, max_length=64)
    destination_region: str = Field(min_length=1, max_length=64)

    # Shipment characteristics
    distance_km: float = Field(ge=0, allow_inf_nan=False)
    package_weight_kg: float = Field(ge=0, allow_inf_nan=False)
    package_type: str = Field(min_length=1, max_length=64)
    service_level: str = Field(min_length=1, max_length=64)

    # Operational features
    pickup_hour: int = Field(ge=0, le=23)
    day_of_week: str = Field(min_length=1, max_length=20)

    # Environmental features
    weather_condition: str = Field(min_length=1, max_length=32)
    traffic_level: str = Field(min_length=1, max_length=32)

    # Derived features
    shipment_month: int = Field(ge=1, le=12)
    promised_delivery_hour: int = Field(ge=0, le=23)


class PredictionResponse(BaseModel):
    """Structured response returned by the prediction API."""

    model_config = ConfigDict(extra="forbid")

    delay_probability: float = Field(ge=0, le=1)
    predicted_is_delayed: bool
    threshold: float = Field(ge=0, le=1)
    model_id: str | None