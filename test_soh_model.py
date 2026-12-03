import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load data
df = pd.read_csv("data/battery_features.csv")

# Load trained SOH model
model = joblib.load("data/soh_model.pkl")

# Features used during training
features = [
    "cycle",
    "voltage",
    "current",
    "temperature"
]

X = df[features]
y_actual = df["SOH"]

# Predict SOH
y_pred = model.predict(X)

# Keep predictions within physical range
y_pred = np.clip(y_pred, 0, 100)

# Metrics
mae = mean_absolute_error(y_actual, y_pred)

rmse = np.sqrt(
    mean_squared_error(
        y_actual,
        y_pred
    )
)

r2 = r2_score(
    y_actual,
    y_pred
)

print("=" * 70)
print("SOH MODEL VALIDATION")
print("=" * 70)

print(f"Samples : {len(df)}")
print(f"MAE     : {mae:.4f}%")
print(f"RMSE    : {rmse:.4f}%")
print(f"R²      : {r2:.6f}")

print("=" * 70)
print("SAMPLE PREDICTIONS")
print("=" * 70)

print(
    f"{'Cycle':>8} "
    f"{'Actual SOH':>14} "
    f"{'Predicted SOH':>17} "
    f"{'Error':>12}"
)

print("-" * 70)

for i in range(len(df)):
    error = abs(
        y_actual.iloc[i] -
        y_pred[i]
    )

    print(
        f"{df['cycle'].iloc[i]:8.0f} "
        f"{y_actual.iloc[i]:14.2f} "
        f"{y_pred[i]:17.2f} "
        f"{error:12.2f}"
    )

# Save validation results
results = pd.DataFrame({
    "cycle": df["cycle"],
    "actual_soh": y_actual,
    "predicted_soh": y_pred,
    "absolute_error": np.abs(
        y_actual - y_pred
    )
})

results.to_csv(
    "data/soh_validation_results.csv",
    index=False
)

print("=" * 70)
print(
    "Results saved to "
    "data/soh_validation_results.csv"
)