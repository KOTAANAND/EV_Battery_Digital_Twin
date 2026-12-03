import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error
from battery_models.degradation_rul import estimate_rul


# ============================================================
# LOAD DATA AND MODEL
# ============================================================

df = pd.read_csv("data/battery_features.csv")

soh_model = joblib.load("data/soh_model.pkl")


# ============================================================
# PREDICT SOH FOR ENTIRE DATASET
# ============================================================

X = df[
    ["cycle", "voltage", "current", "temperature"]
]

df["predicted_soh"] = soh_model.predict(X)

df["predicted_soh"] = np.clip(
    df["predicted_soh"],
    0,
    100
)


# ============================================================
# RUL VALIDATION
# ============================================================

history_cycle = []
history_soh = []

results = []


test_cycles = [
    140,
    148,
    216,
    240,
    260,
    298,
    320,
    340,
    348,
    352
]


for _, row in df.iterrows():

    cycle = float(row["cycle"])
    predicted_soh = float(row["predicted_soh"])

    history_cycle.append(cycle)
    history_soh.append(predicted_soh)

    if cycle in test_cycles:

        slope, estimated_eol, predicted_rul = estimate_rul(
            history_cycle,
            history_soh,
            cycle,
            predicted_soh,
            window=min(45, len(history_soh)),
            eol_soh=80.0
        )

        actual_rul = float(row["RUL"])

        results.append({
            "Cycle": cycle,
            "Actual SOH": float(row["SOH"]),
            "Predicted SOH": predicted_soh,
            "Actual RUL": actual_rul,
            "Predicted RUL": predicted_rul,
            "EOL": estimated_eol,
            "Slope": slope
        })


# ============================================================
# DISPLAY RESULTS
# ============================================================

results_df = pd.DataFrame(results)


print()
print("RUL VALIDATION")
print("=" * 100)

print(
    results_df[
        [
            "Cycle",
            "Actual SOH",
            "Predicted SOH",
            "Actual RUL",
            "Predicted RUL",
            "EOL"
        ]
    ].to_string(
        index=False,
        formatters={
            "Actual SOH": "{:.2f}".format,
            "Predicted SOH": "{:.2f}".format,
            "Actual RUL": "{:.1f}".format,
            "Predicted RUL": "{:.1f}".format,
            "EOL": "{:.1f}".format
        }
    )
)


# ============================================================
# ERROR METRICS
# ============================================================

actual = results_df["Actual RUL"]
predicted = results_df["Predicted RUL"]

mae = mean_absolute_error(
    actual,
    predicted
)

rmse = np.sqrt(
    mean_squared_error(
        actual,
        predicted
    )
)


print()
print("=" * 100)
print("RUL MODEL PERFORMANCE")
print("=" * 100)

print(f"MAE  : {mae:.2f} cycles")
print(f"RMSE : {rmse:.2f} cycles")


# ============================================================
# SAVE RESULTS
# ============================================================

results_df.to_csv(
    "data/rul_validation_results.csv",
    index=False
)

print()
print("Validation results saved to:")
print("data/rul_validation_results.csv")