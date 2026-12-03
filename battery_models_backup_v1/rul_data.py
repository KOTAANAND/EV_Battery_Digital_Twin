import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


def prepare_rul_data(sequence_length=10):

    df = pd.read_csv("data/battery_features.csv")

    # Use only the degradation region where RUL is known
    df = df[df["RUL"] > 0].copy()

    # Add SOH and cycle because both contain degradation information
    features = [
        "voltage",
        "current",
        "temperature",
        "capacity",
        "SOH",
        "cycle"
    ]

    raw_values = df[features].values
    raw_targets = df["RUL"].values

    X = []
    y = []

    for i in range(len(df) - sequence_length):

        X.append(
            raw_values[i:i + sequence_length]
        )

        y.append(
            raw_targets[i + sequence_length]
        )

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    # Chronological split
    total = len(X)

    train_end = int(total * 0.70)
    val_end = int(total * 0.80)

    X_train = X[:train_end]
    X_val = X[train_end:val_end]
    X_test = X[val_end:]

    y_train = y[:train_end]
    y_val = y[train_end:val_end]
    y_test = y[val_end:]

    # Fit feature scaler ONLY on training data
    feature_scaler = StandardScaler()

    feature_scaler.fit(
        X_train.reshape(-1, len(features))
    )

    def scale_features(X_data):

        shape = X_data.shape

        scaled = feature_scaler.transform(
            X_data.reshape(-1, len(features))
        )

        return scaled.reshape(shape).astype(np.float32)

    X_train = scale_features(X_train)
    X_val = scale_features(X_val)
    X_test = scale_features(X_test)

    # Scale RUL using training data only
    rul_scaler = StandardScaler()

    rul_scaler.fit(
        y_train.reshape(-1, 1)
    )

    y_train = rul_scaler.transform(
        y_train.reshape(-1, 1)
    ).flatten().astype(np.float32)

    y_val = rul_scaler.transform(
        y_val.reshape(-1, 1)
    ).flatten().astype(np.float32)

    y_test = rul_scaler.transform(
        y_test.reshape(-1, 1)
    ).flatten().astype(np.float32)

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        feature_scaler,
        rul_scaler
    )