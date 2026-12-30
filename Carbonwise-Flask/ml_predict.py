"""Prediction module for the Carbonwise K-Means model."""

from pathlib import Path

import joblib
import numpy as np

from model.train_model import (
    MODEL_PATH,
    SCALER_PATH,
    FOOD_ENCODING,
    train_model
)


FOOD_INDEX = {
    "vegan": 1,
    "vegetarian": 2,
    "non_vegetarian": 3
}


def load_model():
    """Load trained model or train it if artifacts are missing."""

    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        return train_model()

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    return model, scaler


def predict_cluster(distance, electricity, lpg,
                    food="vegetarian", waste=0):
    """Predict a user's lifestyle cluster."""

    values = [
        float(distance),
        float(electricity),
        float(lpg),
        float(waste)
    ]

    if not all(np.isfinite(value) and value >= 0 for value in values):
        raise ValueError("Activity values must be valid non-negative numbers.")

    food = str(food).strip().lower()

    if food not in FOOD_INDEX:
        raise ValueError("Invalid food category.")

    # Convert weekly travel into monthly travel.
    monthly_travel = float(distance) * 4.345

    input_data = np.array([[
        monthly_travel,
        float(electricity),
        float(lpg),
        FOOD_INDEX[food],
        float(waste)
    ]])

    model, scaler = load_model()

    scaled_input = scaler.transform(input_data)

    cluster = model.predict(scaled_input)[0]

    return int(cluster)


def cluster_label(cluster):
    """Give a descriptive label based on cluster-centre ranking."""

    model, _ = load_model()

    cluster = int(cluster)

    if cluster < 0 or cluster >= len(model.cluster_centers_):
        return "Activity profile"

    # Cluster IDs are arbitrary, so rank their centres dynamically.
    centre_scores = model.cluster_centers_.sum(axis=1)

    ordered_clusters = np.argsort(centre_scores)

    labels = [
        "Lower activity profile",
        "Moderate activity profile",
        "Higher activity profile"
    ]

    rank = int(np.where(ordered_clusters == cluster)[0][0])

    return labels[rank]