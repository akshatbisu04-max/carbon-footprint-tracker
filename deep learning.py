
import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split


def forecast_lstm(history, window=6):
    """
    Predict next month's emissions using previous 6 months.
    Requires at least 24 consecutive monthly records.
    """

    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Input, LSTM, Dense
    from tensorflow.keras.callbacks import EarlyStopping

    if history.empty:
        raise ValueError("No monthly history available.")

    data = history[["report_month", "total_kg_co2e"]].copy()

    data["report_month"] = pd.to_datetime(
        data["report_month"], format="%Y-%m", errors="coerce"
    )

    data["total_kg_co2e"] = pd.to_numeric(
        data["total_kg_co2e"], errors="coerce"
    )

    data = data.dropna().sort_values("report_month")

    # One record per month is expected.
    data = data.groupby("report_month", as_index=False)[
        "total_kg_co2e"
    ].mean()

    if len(data) < 24:
        raise ValueError(
            "LSTM needs at least 24 monthly records. "
            "36-60 months are recommended."
        )

    # Check whether monthly records are continuous.
    periods = data["report_month"].dt.to_period("M")
    expected = pd.period_range(
        periods.min(), periods.max(), freq="M"
    )

    if len(periods) != len(expected):
        raise ValueError(
            "Monthly history has missing months. "
            "Add the missing monthly records before training."
        )

    values = data["total_kg_co2e"].to_numpy(
        dtype=np.float32
    ).reshape(-1, 1)

    if not np.isfinite(values).all():
        raise ValueError("Emissions data contains invalid values.")

    if np.any(values < 0):
        raise ValueError("Emissions cannot be negative.")

    if np.std(values) < 1e-8:
        raise ValueError(
            "Emissions are almost constant; LSTM cannot learn a useful trend."
        )

    # Chronological split to reduce future-data leakage.
    train_end = int(len(values) * 0.8)

    scaler = MinMaxScaler()
    scaler.fit(values[:train_end])

    scaled = scaler.transform(values)

    X, y, target_indices = [], [], []

    for i in range(window, len(scaled)):
        X.append(scaled[i-window:i])
        y.append(scaled[i, 0])
        target_indices.append(i)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    target_indices = np.array(target_indices)

    train_mask = target_indices < train_end
    test_mask = target_indices >= train_end

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    if len(X_train) < 8 or len(X_test) == 0:
        raise ValueError(
            "Not enough training/testing sequences. "
            "Collect more monthly records."
        )

    tf.keras.utils.set_random_seed(42)

    model = Sequential([
        Input(shape=(window, 1)),
        LSTM(32, activation="tanh"),
        Dense(16, activation="relu"),
        Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"]
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    model.fit(
        X_train,
        y_train,
        epochs=100,
        batch_size=8,
        validation_split=0.2,
        callbacks=[early_stop],
        shuffle=False,
        verbose=0
    )

    # Evaluate on later, unseen sequences.
    test_prediction = model.predict(
        X_test, verbose=0
    )

    test_prediction = scaler.inverse_transform(
        test_prediction
    ).flatten()

    actual_test = scaler.inverse_transform(
        y_test.reshape(-1, 1)
    ).flatten()

    test_mae = float(
        np.mean(np.abs(actual_test - test_prediction))
    )

    # Forecast next month using latest 6 months.
    last_window = scaled[-window:].reshape(
        1, window, 1
    )

    next_scaled = model.predict(
        last_window, verbose=0
    )

    next_prediction = float(
        scaler.inverse_transform(next_scaled)[0, 0]
    )

    next_prediction = max(0.0, next_prediction)

    last_month = data["report_month"].iloc[-1]
    next_month = last_month + pd.DateOffset(months=1)

    result_df = pd.DataFrame({
        "Month": data["report_month"].dt.strftime("%Y-%m").tolist()
        + [next_month.strftime("%Y-%m")],

        "Emissions": data["total_kg_co2e"].tolist()
        + [next_prediction],

        "Type": ["Historical"] * len(data)
        + ["LSTM Prediction"]
    })

    return {
        "prediction": next_prediction,
        "mae": test_mae,
        "chart_data": result_df,
        "model": model
    }


def detect_anomalies(history):
    """
    Deep-learning anomaly detection using an Autoencoder.
    Each row represents one month's activity.
    """

    import tensorflow as tf
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Input, Dense
    from tensorflow.keras.callbacks import EarlyStopping

    features = [
        "electricity_kwh",
        "public_travel_km",
        "private_km",
        "electricity_kg_co2",
        "public_transport_kg_co2",
        "private_transport_kg_co2e",
        "food_kg_co2e",
        "total_kg_co2e"
    ]

    if history.empty:
        raise ValueError("No monthly history available.")

    available = [
        col for col in features if col in history.columns
    ]

    if len(available) < 3:
        raise ValueError(
            "Not enough activity columns are available."
        )

    data = history.copy()

    for col in available:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    # Replace missing values with column medians.
    X = data[available].replace(
        [np.inf, -np.inf], np.nan
    )

    X = X.fillna(X.median()).fillna(0.0)

    if len(X) < 30:
        raise ValueError(
            "Autoencoder needs at least 30 monthly records. "
            "100+ records are recommended."
        )

    if X.shape[1] < 3:
        raise ValueError("At least 3 numeric features are required.")

    if np.any(X.to_numpy() < 0):
        raise ValueError(
            "Negative activity/emission values need to be checked."
        )

    # Scale features before neural network training.
    scaler = StandardScaler()
    scaled = scaler.fit_transform(X).astype(np.float32)

    X_train, _ = train_test_split(
        scaled,
        test_size=0.2,
        random_state=42
    )

    tf.keras.utils.set_random_seed(42)

    input_dim = scaled.shape[1]

    inputs = Input(shape=(input_dim,))

    encoded = Dense(16, activation="relu")(inputs)
    encoded = Dense(8, activation="relu")(encoded)

    decoded = Dense(16, activation="relu")(encoded)
    outputs = Dense(input_dim, activation="linear")(decoded)

    autoencoder = Model(inputs, outputs)

    autoencoder.compile(
        optimizer="adam",
        loss="mse"
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    autoencoder.fit(
        X_train,
        X_train,
        epochs=100,
        batch_size=8,
        validation_split=0.2,
        callbacks=[early_stop],
        shuffle=True,
        verbose=0
    )

    reconstructed = autoencoder.predict(
        scaled, verbose=0
    )

    errors = np.mean(
        np.square(scaled - reconstructed),
        axis=1
    )

    # Threshold learned from training reconstruction errors.
    train_reconstructed = autoencoder.predict(
        X_train, verbose=0
    )

    train_errors = np.mean(
        np.square(X_train - train_reconstructed),
        axis=1
    )

    threshold = float(
        np.percentile(train_errors, 95)
    )

    result = data[["report_month"]].copy()

    result["Actual Emissions"] = pd.to_numeric(
        data["total_kg_co2e"], errors="coerce"
    )

    result["Anomaly Score"] = errors

    result["Status"] = np.where(
        errors > threshold,
        "Potential Anomaly",
        "Normal"
    )

    return {
        "results": result,
        "threshold": threshold,
        "anomaly_count": int(
            (errors > threshold).sum()
        )
    }

