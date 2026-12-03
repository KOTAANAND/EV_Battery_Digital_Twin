import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from battery_models.sequence_builder import create_sequences


FEATURES = [
    "SOH",
    "voltage",
    "current",
    "temperature"
]


def prepare_lstm_data(
    csv_path,
    sequence_length=10,
    train_ratio=0.8
):
    df = pd.read_csv(csv_path)
    df = df.sort_values("cycle").reset_index(drop=True)

    split_index = int(len(df) * train_ratio)

    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()

    scaler = StandardScaler()

    train_df[FEATURES] = scaler.fit_transform(
        train_df[FEATURES]
    )

    test_df[FEATURES] = scaler.transform(
        test_df[FEATURES]
    )

    X_train, y_train = create_sequences(
        train_df,
        sequence_length
    )

    X_test, y_test = create_sequences(
        test_df,
        sequence_length
    )

    return X_train, X_test, y_train, y_test, scaler