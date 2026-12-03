import numpy as np
import pandas as pd


FEATURES = [
    "SOH",
    "voltage",
    "current",
    "temperature"
]


def create_sequences(df, sequence_length=10):
    df = df.sort_values("cycle").reset_index(drop=True)

    X = []
    y = []

    for i in range(sequence_length, len(df)):
        sequence = df[FEATURES].iloc[i-sequence_length:i].values
        target = df["RUL"].iloc[i]

        X.append(sequence)
        y.append(target)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)