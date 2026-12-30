"""Train the Carbonwise K-Means lifestyle clustering model."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "carbon_data.csv"
MODEL_DIR = BASE_DIR / "model"

MODEL_PATH = MODEL_DIR / "kmeans_model.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"

FEATURES = [
    "monthly_travel_km",
    "electricity_kwh",
    "lpg_kg",
    "food_index",
    "weekly_waste_kg"
]

FOOD_ENCODING = {
    "vegan": 1,
    "vegetarian": 2,
    "non_vegetarian": 3
}


def prepare_dataset():
    """Load and preprocess the actual project dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    data = pd.read_csv(DATASET_PATH)

    required_columns = [
        "distance",
        "electricity",
        "lpg",
        "food",
        "waste"
    ]

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing dataset columns: {missing}"
        )

    # Convert weekly travel distance to monthly distance.
    data["monthly_travel_km"] = (
        pd.to_numeric(data["distance"], errors="coerce") * 4.345
    )

    data["electricity_kwh"] = pd.to_numeric(
        data["electricity"], errors="coerce"
    )

    data["lpg_kg"] = pd.to_numeric(
        data["lpg"], errors="coerce"
    )

    data["weekly_waste_kg"] = pd.to_numeric(
        data["waste"], errors="coerce"
    )

    data["food_index"] = (
        data["food"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(FOOD_ENCODING)
    )

    data = data.dropna(subset=FEATURES)

    if len(data) < 3:
        raise ValueError(
            "At least 3 valid dataset records are required "
            "for 3-cluster K-Means."
        )

    if (data[FEATURES] < 0).any().any():
        raise ValueError(
            "Dataset contains negative activity values."
        )

    return data[FEATURES]


def train_model():
    """Train and save the scaler and K-Means model."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    data = prepare_dataset()

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)

    model = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=20
    )

    model.fit(scaled_data)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    print("Carbonwise ML model trained successfully!")
    print(f"Training records: {len(data)}")
    print(f"Model saved: {MODEL_PATH}")
    print(f"Scaler saved: {SCALER_PATH}")

    return model, scaler


if __name__ == "__main__":
    train_model()