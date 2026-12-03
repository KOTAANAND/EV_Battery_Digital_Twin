import numpy as np
from sklearn.linear_model import LinearRegression


EOL_SOH = 80.0


def estimate_rul(
    history_cycle,
    history_soh,
    current_cycle,
    predicted_soh,
    window=30,
    eol_soh=EOL_SOH
):
    """
    Estimate remaining useful life from recent predicted SOH trend.

    Parameters
    ----------
    history_cycle : list
        Previous battery cycles.

    history_soh : list
        Previous predicted SOH values.

    current_cycle : float
        Current battery cycle.

    predicted_soh : float
        Current predicted SOH.

    window : int
        Number of recent points used for degradation trend.

    eol_soh : float
        End-of-life SOH threshold.
    """

    if len(history_cycle) < 3 or len(history_soh) < 3:
        return 0.0, float(current_cycle), 0.0

    # Use only recent predicted SOH history
    recent_cycle = np.array(history_cycle[-window:], dtype=float)
    recent_soh = np.array(history_soh[-window:], dtype=float)

    # Remove invalid values
    valid = np.isfinite(recent_cycle) & np.isfinite(recent_soh)

    recent_cycle = recent_cycle[valid]
    recent_soh = recent_soh[valid]

    if len(recent_cycle) < 3:
        return 0.0, float(current_cycle), 0.0

    # Fit SOH degradation trend
    model = LinearRegression()

    X = recent_cycle.reshape(-1, 1)
    y = recent_soh

    model.fit(X, y)

    slope = float(model.coef_[0])
    intercept = float(model.intercept_)

    # Already at or below EOL
    if predicted_soh <= eol_soh:
        return (
            slope,
            float(current_cycle),
            0.0
        )

    # Battery is not degrading according to recent data
    if slope >= 0:
        return (
            slope,
            float("inf"),
            float("inf")
        )

    # Solve:
    #
    # SOH = slope * cycle + intercept
    #
    # EOL cycle occurs when:
    #
    # SOH = 80
    estimated_eol_cycle = (
        (eol_soh - intercept) / slope
    )

    # EOL cannot be before current cycle
    estimated_eol_cycle = max(
        estimated_eol_cycle,
        float(current_cycle)
    )

    estimated_rul = (
        estimated_eol_cycle - float(current_cycle)
    )

    return (
        slope,
        estimated_eol_cycle,
        max(0.0, estimated_rul)
    )