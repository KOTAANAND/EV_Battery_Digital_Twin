import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


EOL_SOH = 80.0


def estimate_rul(
    df,
    current_cycle,
    predicted_soh,
    window=20,
    eol_soh=EOL_SOH
):
    """
    Estimate RUL using recent SOH degradation trend.

    Returns:
        degradation_slope
        estimated_eol_cycle
        estimated_rul
    """

    history = df[df["cycle"] <= current_cycle].copy()

    if len(history) < 3:
        return 0.0, float(current_cycle), 0.0

    # Use recent measurements only
    recent = history.tail(window)

    X = recent[["cycle"]].values
    y = recent["SOH"].values

    # Linear degradation trend
    model = LinearRegression()
    model.fit(X, y)

    slope = float(model.coef_[0])

    # Battery already below EOL
    if predicted_soh <= eol_soh:
        return slope, float(current_cycle), 0.0

    # Prevent invalid positive/zero degradation rates
    if slope >= 0:
        return slope, float("inf"), float("inf")

    # SOH = slope * cycle + intercept
    intercept = float(model.intercept_)

    estimated_eol_cycle = (
        (eol_soh - intercept) / slope
    )

    # Never place EOL before current cycle
    estimated_eol_cycle = max(
        estimated_eol_cycle,
        float(current_cycle)
    )

    estimated_rul = (
        estimated_eol_cycle - current_cycle
    )

    return (
        slope,
        estimated_eol_cycle,
        max(0.0, estimated_rul)
    )