import torch
import pandas as pd
import numpy as np

from battery_models.train_rul import RULLSTM
from battery_models.rul_data import prepare_rul_data


# ============================================================
# LOAD DATA
# ============================================================

(
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test,
    feature_scaler,
    rul_scaler
) = prepare_rul_data(sequence_length=10)


# ============================================================
# LOAD TRAINED LSTM
# ============================================================

checkpoint = torch.load(
    "data/rul_lstm_v2.pth",
    map_location="cpu",
    weights_only=False
)

model = RULLSTM(
    input_size=checkpoint["input_size"],
    hidden_size=checkpoint["hidden_size"]
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


# ============================================================
# PREDICT
# ============================================================

X_test_tensor = torch.tensor(X_test)

with torch.no_grad():
    predictions_scaled = model(
        X_test_tensor
    ).numpy()


# Convert back to actual cycles

predictions = rul_scaler.inverse_transform(
    predictions_scaled.reshape(-1, 1)
).flatten()

actual = rul_scaler.inverse_transform(
    y_test.reshape(-1, 1)
).flatten()


# RUL cannot be negative

predictions = np.maximum(
    predictions,
    0
)


# ============================================================
# METRICS
# ============================================================

mae = np.mean(
    np.abs(actual - predictions)
)

rmse = np.sqrt(
    np.mean(
        (actual - predictions) ** 2
    )
)


# ============================================================
# RESULTS
# ============================================================

print()
print("=" * 70)
print("LSTM RUL VALIDATION")
print("=" * 70)

print(
    f"Test samples : {len(actual)}"
)

print(
    f"MAE          : {mae:.2f} cycles"
)

print(
    f"RMSE         : {rmse:.2f} cycles"
)

print()
print("Sample predictions")
print("-" * 70)

for i in range(len(actual)):
    print(
        f"Actual: {actual[i]:.1f} | "
        f"Predicted: {predictions[i]:.1f} | "
        f"Error: {abs(actual[i] - predictions[i]):.1f}"
    )