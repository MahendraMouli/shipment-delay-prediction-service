
import numpy as np
import pandas as pd

from pathlib import Path


# Number of shipment records to generate
DEFAULT_NUM_RECORDS = 50_000

# Shipment regions
REGIONS = [
    "North",
    "South",
    "East",
    "West",
    "Central",
]

# Package categories
PACKAGE_TYPES = [
    "Document",
    "Small Parcel",
    "Medium Parcel",
    "Large Parcel",
]

# Delivery service commitments
SERVICE_LEVELS = [
    "Same Day",
    "Next Day",
    "2-Day",
    "Standard",
    "Economy",
]

SERVICE_LEVEL_HOURS = {
    "Same Day": 12,
    "Next Day": 24,
    "2-Day": 48,
    "Standard": 72,
    "Economy": 120,
}

# Environmental conditions
WEATHER_CONDITIONS = [
    "Clear",
    "Cloudy",
    "Rain",
    "Storm",
]

TRAFFIC_LEVELS = [
    "Low",
    "Medium",
    "High",
]


def generate_shipment_features(
    num_records: int = DEFAULT_NUM_RECORDS,
    seed: int = 42,
) -> pd.DataFrame:

    rng = np.random.default_rng(seed)

    # Generate unique shipment IDs
    shipment_ids = [
        f"SHP{i:06d}" for i in range(1, num_records + 1)
    ]

    # Generate shipment dates across one year
    shipment_dates = pd.DatetimeIndex(
        pd.Timestamp("2025-01-01")
        + pd.to_timedelta(
            rng.integers(0, 365, size=num_records),
            unit="D",
        )
    )

    # Generate origin and destination regions
    origin_regions = rng.choice(REGIONS, size=num_records)
    destination_regions = rng.choice(REGIONS, size=num_records)

    # Generate numerical attributes
    distance_km = np.clip(
        rng.gamma(shape=2.5, scale=350, size=num_records),
        20,
        3000,
    ).round(2)

    package_weight_kg = np.clip(
        rng.lognormal(mean=1.5, sigma=0.9, size=num_records),
        0.1,
        70,
    ).round(2)

    pickup_hour = rng.integers(0, 24, size=num_records)

    # Generate categorical attributes
    package_types = rng.choice(
        PACKAGE_TYPES,
        size=num_records,
        p=[0.15, 0.40, 0.30, 0.15],
    )

    service_levels = rng.choice(
        SERVICE_LEVELS,
        size=num_records,
        p=[0.05, 0.15, 0.20, 0.40, 0.20],
    )

    weather_conditions = rng.choice(
        WEATHER_CONDITIONS,
        size=num_records,
        p=[0.50, 0.25, 0.20, 0.05],
    )

    traffic_levels = rng.choice(
        TRAFFIC_LEVELS,
        size=num_records,
        p=[0.30, 0.45, 0.25],
    )

    # Derive day of week from shipment date
    day_of_week = shipment_dates.day_name()

    # Assemble the dataset
    df = pd.DataFrame({
        "shipment_id": shipment_ids,
        "shipment_date": shipment_dates,
        "origin_region": origin_regions,
        "destination_region": destination_regions,
        "distance_km": distance_km,
        "package_weight_kg": package_weight_kg,
        "package_type": package_types,
        "service_level": service_levels,
        "pickup_hour": pickup_hour,
        "day_of_week": day_of_week,
        "weather_condition": weather_conditions,
        "traffic_level": traffic_levels,
    })

    return df


def add_delivery_outcomes(
    df: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:

    # Use a separate random generator for outcome simulation
    rng = np.random.default_rng(seed)

    # 1. Calculate pickup timestamp
    pickup_datetime = (
        df["shipment_date"]
        + pd.to_timedelta(df["pickup_hour"].to_numpy(), unit="h")
    )

    # 2. Calculate promised delivery timestamp
    promised_hours = df["service_level"].map(
        lambda level: SERVICE_LEVEL_HOURS[level]
    )

    promised_delivery_time = (
        pickup_datetime
        + pd.to_timedelta(promised_hours.to_numpy(), unit="h")
    )

    # 3. Calculate probability of delay
    delay_probability = (
        0.05
        + (df["distance_km"] > 1000) * 0.10
        + (df["weather_condition"] == "Rain") * 0.10
        + (df["weather_condition"] == "Storm") * 0.25
        + (df["traffic_level"] == "High") * 0.15
        + (df["pickup_hour"] >= 18) * 0.05
    )

    delay_probability = np.clip(
        delay_probability,
        0.01,
        0.90,
    )

    # 4. Simulate delivery deviation in minutes
    is_delayed = rng.random(len(df)) < delay_probability

    delivery_deviation = np.where(
        is_delayed,
        rng.integers(15, 361, size=len(df)),
        -rng.integers(0, 181, size=len(df)),
    )

    # 5. Calculate actual delivery timestamp
    actual_delivery_time = (
        promised_delivery_time
        + pd.to_timedelta(delivery_deviation, unit="m")
    )

    # 6. Calculate delay duration and target label
    df = df.copy()

    df["promised_delivery_time"] = promised_delivery_time
    df["actual_delivery_time"] = actual_delivery_time

    df["delay_minutes"] = np.maximum(
        delivery_deviation, 0
    )

    df["is_delayed"] = (
        actual_delivery_time > promised_delivery_time
    ).astype(int)

    return df


def generate_dataset(num_records=50000, seed=42):
    features = generate_shipment_features(num_records, seed=seed)
    dataset = add_delivery_outcomes(features, seed=seed)

    return dataset


def main():
    df = generate_dataset(num_records=50000)

    output_dir = Path(__file__).resolve().parents[1] / "data" / "generated"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "shipments.csv"
    df.to_csv(output_file, index=False)

    print(f"Dataset generated successfully: {output_file}")
    print(f"Dataset shape: {df.shape}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"Delayed shipment percentage: {df['is_delayed'].mean() * 100:.2f}%")


if __name__ == "__main__":
    main()