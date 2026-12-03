import pandas as pd

from battery_models.degradation_rul import estimate_rul


df = pd.read_csv(
    "data/battery_features.csv"
)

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

history_cycle = []
history_soh = []

print("RUL ESTIMATOR TEST")
print("-" * 70)

for _, row in df.iterrows():

    cycle = float(row["cycle"])
    soh = float(row["SOH"])

    if cycle > 352:
        break

    history_cycle.append(cycle)
    history_soh.append(soh)

    if int(cycle) in test_cycles:

        slope, eol, rul = estimate_rul(
            history_cycle,
            history_soh,
            cycle,
            soh,
            window=30,
            eol_soh=80.0
        )

        print(
            f"Cycle {cycle:.0f} | "
            f"SOH {soh:.2f}% | "
            f"Slope {slope:.5f} | "
            f"EOL {eol:.1f} | "
            f"RUL {rul:.1f}"
        )