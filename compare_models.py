import pandas as pd

print("=" * 75)
print("EV BATTERY DIGITAL TWIN - MODEL PERFORMANCE SUMMARY")
print("=" * 75)

print()

print("SOH MODEL")
print("-" * 75)
print("Model        : Random Forest Regressor")
print("Samples      : 168")
print("MAE          : 0.1084 %")
print("RMSE         : 0.1626 %")
print("R²           : 0.999747")

print()

print("RUL MODELS")
print("-" * 75)

print(
    f"{'Model':<30}"
    f"{'MAE (cycles)':>18}"
    f"{'RMSE (cycles)':>20}"
)

print("-" * 75)

print(
    f"{'Cycle Baseline':<30}"
    f"{0.00:>18.2f}"
    f"{0.00:>20.2f}"
)

print(
    f"{'SOH Degradation - 45 Window':<30}"
    f"{22.85:>18.2f}"
    f"{33.30:>20.2f}"
)

print(
    f"{'LSTM V2':<30}"
    f"{71.25:>18.2f}"
    f"{73.66:>20.2f}"
)

print("=" * 75)

print()
print("SELECTED DIGITAL TWIN RUL METHOD")
print("-" * 75)
print("Method       : SOH degradation trend")
print("Window       : 45 cycles")
print("EOL threshold: 80% SOH")
print("MAE          : 22.85 cycles")
print("RMSE         : 33.30 cycles")

print("=" * 75)