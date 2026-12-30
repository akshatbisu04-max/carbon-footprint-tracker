
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


BASE_DIR = Path(__file__).parent

DATA_PATH = BASE_DIR / "data" / "vehicle_emissions_training.csv"
MODEL_PATH = BASE_DIR / "vehicle_emissions_dl.keras"
PREPROCESSOR_PATH = BASE_DIR / "dl_preprocessor.pkl"

CATEGORICAL = [
    "category",
    "energy_source",
    "fuel_type",
]

NUMERIC = [
    "distance_km",
    "efficiency",
]

TARGET = "emissions_kg_co2"


def train_model():

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    required = CATEGORICAL + NUMERIC + [TARGET]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df[required].dropna().copy()

    for col in NUMERIC + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna()

    if len(df) < 100:
        raise ValueError(
            "Collect at least 100 labelled rows before training. "
            "A substantially larger dataset is recommended."
        )

    if (df[NUMERIC] <= 0).any().any():
        raise ValueError("Distance and efficiency must be positive.")

    if (df[TARGET] < 0).any():
        raise ValueError("Emission values cannot be negative.")

    X = df[CATEGORICAL + NUMERIC]
    y = df[TARGET].astype("float32")

    # Split training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                CATEGORICAL
            ),
            (
                "num",
                StandardScaler(),
                NUMERIC
            )
        ]
    )

    X_train = preprocessor.fit_transform(X_train).astype("float32")
    X_test = preprocessor.transform(X_test).astype("float32")

    # Artificial Neural Network
    model = tf.keras.Sequential([

        tf.keras.layers.Input(
            shape=(X_train.shape[1],)
        ),

        tf.keras.layers.Dense(
            64,
            activation="relu"
        ),

        tf.keras.layers.Dropout(0.20),

        tf.keras.layers.Dense(
            32,
            activation="relu"
        ),

        tf.keras.layers.Dropout(0.10),

        tf.keras.layers.Dense(
            16,
            activation="relu"
        ),

        tf.keras.layers.Dense(1)
    ])

    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="mse",
        metrics=["mae"]
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=15,
        restore_best_weights=True
    )

    # Train ANN
    history = model.fit(
        X_train,
        y_train,
        validation_split=0.20,
        epochs=200,
        batch_size=16,
        callbacks=[early_stop],
        verbose=1
    )

    # Evaluate on unseen test data
    predictions = model.predict(
        X_test,
        verbose=0
    ).flatten()

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    print("\nANN Model Evaluation")
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

    # Save trained model and preprocessor
    model.save(MODEL_PATH)

    joblib.dump(
        preprocessor,
        PREPROCESSOR_PATH
    )

    print("\nDeep Learning model saved successfully!")


if __name__ == "__main__":
    train_model()

