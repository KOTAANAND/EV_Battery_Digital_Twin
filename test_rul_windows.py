import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error
from battery_models.degradation_rul import estimate_rul


# ============================================================
# LOAD DATA AND SOH MODEL
# ============================================================

df = pd.read_csv("data/battery_features.csv")

soh_model = joblib.load("data/soh_model.pkl")


# ============================================================
# PREDICT SOH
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
# TEST SETTINGS
# ============================================================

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

windows = [
    15,
    20,
    30,
    45,
    60,
    90
]


# ============================================================
# TEST EACH WINDOW
# ============================================================

all_results = []

for window in windows:

    history_cycle = []
    history_soh = []

    predictions = []
    actuals = []

    for _, row in df.iterrows():

        cycle = float(row["cycle"])
        predicted_soh = float(row["predicted_soh"])

        history_cycle.append(cycle)
        history_soh.append(predicted_soh)

        if cycle in test_cycles:

            result = estimate_rul(
                history_cycle,
                history_soh,
                cycle,
                predicted_soh,
                window=min(window, len(history_soh)),
                eol_soh=80.0
            )

            predicted_rul = float(result[2])
            actual_rul = float(row["RUL"])

            predictions.append(predicted_rul)
            actuals.append(actual_rul)

    mae = mean_absolute_error(
        actuals,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            actuals,
            predictions
        )
    )

    all_results.append({
        "Window": window,
        "MAE": mae,
        "RMSE": rmse
    })


# ============================================================
# DISPLAY RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)

print()
print("RUL WINDOW COMPARISON")
print("=" * 70)

print(
    results_df.to_string(
        index=False,
        formatters={
            "MAE": "{:.2f}".format,
            "RMSE": "{:.2f}".format
        }
    )
)


# ============================================================
# BEST WINDOW
# ============================================================

best_mae_row = results_df.loc[
    results_df["MAE"].idxmin()
]

best_rmse_row = results_df.loc[
    results_df["RMSE"].idxmin()
]

print()
print("=" * 70)

print(
    f"Best Window by MAE  : "
    f"{int(best_mae_row['Window'])} cycles"
)

print(
    f"Lowest MAE          : "
    f"{best_mae_row['MAE']:.2f} cycles"
)

print()

print(
    f"Best Window by RMSE : "
    f"{int(best_rmse_row['Window'])} cycles"
)

print(
    f"Lowest RMSE         : "
    f"{best_rmse_row['RMSE']:.2f} cycles"
)


# ============================================================
# SAVE RESULTS
# ============================================================

results_df.to_csv(
    "data/rul_window_comparison.csv",
    index=False
)

print()
print(
    "Results saved to "
    "data/rul_window_comparison.csv"
)