import pandas as pd
import numpy as np
import joblib

from battery_models.degradation_rul import estimate_rul


df = pd.read_csv("data/battery_features.csv")

soh_model = joblib.load(
    "data/soh_model.pkl"
)

history_cycle = []
history_soh = []

print("Cycle | Actual SOH | Predicted SOH | EOL | RUL")
print("-" * 65)

for _, row in df.iterrows():

    cycle = float(row["cycle"])
    voltage = float(row["voltage"])
    current = float(row["current"])
    temperature = float(row["temperature"])

    X = pd.DataFrame([
        {
            "cycle": cycle,
            "voltage": voltage,
            "current": current,
            "temperature": temperature
        }
    ])

    predicted_soh = float(
        soh_model.predict(X)[0]
    )

    predicted_soh = np.clip(
        predicted_soh,
        0,
        100
    )

    history_cycle.append(cycle)
    history_soh.append(predicted_soh)

    if len(history_soh) >= 10:

        slope, eol, rul = estimate_rul(
            history_cycle,
            history_soh,
            cycle,
            predicted_soh,
            window=min(30, len(history_soh)),
            eol_soh=80.0
        )

        if cycle in [100, 120, 140, 148, 160, 180, 200, 216, 240, 260, 280, 300, 320, 340, 348, 352]:

            actual_soh = float(row["SOH"])

            print(
                f"{cycle:.0f} | "
                f"{actual_soh:.2f} | "
                f"{predicted_soh:.2f} | "
                f"{eol:.1f} | "
                f"{rul:.1f}"
            )