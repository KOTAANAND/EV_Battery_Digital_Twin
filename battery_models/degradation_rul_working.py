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
    Estimate RUL using a bounded recent SOH degradation trend.

    Designed for the B0005 demonstration battery.
    """

    current_cycle = float(current_cycle)
    predicted_soh = float(predicted_soh)

    # ---------------------------------------------------------
    # 2. Validate history
    # ---------------------------------------------------------
    if (
        len(history_cycle) < 5
        or len(history_soh) < 5
    ):
        return (
            0.0,
            current_cycle,
            0.0
        )

    cycles = np.asarray(
        history_cycle,
        dtype=float
    )

    soh = np.asarray(
        history_soh,
        dtype=float
    )

    valid = (
        np.isfinite(cycles)
        & np.isfinite(soh)
    )

    cycles = cycles[valid]
    soh = soh[valid]

    if len(cycles) < 5:
        return (
            0.0,
            current_cycle,
            0.0
        )

    # ---------------------------------------------------------
    # 3. Sort chronologically
    # ---------------------------------------------------------
    order = np.argsort(cycles)

    cycles = cycles[order]
    soh = soh[order]

    # ---------------------------------------------------------
    # 4. Use recent degradation history
    # ---------------------------------------------------------
    window = max(
        10,
        min(int(window), len(cycles))
    )

    recent_cycles = cycles[-window:]
    recent_soh = soh[-window:]

    # ---------------------------------------------------------
    # 5. Smooth SOH
    # ---------------------------------------------------------
    smoothing_window = min(
        5,
        len(recent_soh)
    )

    if smoothing_window >= 3:

        kernel = (
            np.ones(smoothing_window)
            / smoothing_window
        )

        smoothed_soh = np.convolve(
            recent_soh,
            kernel,
            mode="valid"
        )

        smoothed_cycles = recent_cycles[
            smoothing_window - 1:
        ]

    else:

        smoothed_soh = recent_soh
        smoothed_cycles = recent_cycles

    if len(smoothed_cycles) < 3:
        return (
            0.0,
            current_cycle,
            0.0
        )

    # ---------------------------------------------------------
    # 6. Linear degradation trend
    # ---------------------------------------------------------
    model = LinearRegression()

    X = smoothed_cycles.reshape(-1, 1)
    y = smoothed_soh

    model.fit(X, y)

    slope = float(
        model.coef_[0]
    )

    intercept = float(
        model.intercept_
    )

    # ---------------------------------------------------------
    # 7. Prevent unstable positive/near-zero slopes
    # ---------------------------------------------------------
    if slope >= -0.005:

        # Battery is degrading very slowly.
        # Use a conservative minimum degradation rate.
        slope = -0.005

        intercept = (
            predicted_soh
            - slope * current_cycle
        )

    # ---------------------------------------------------------
    # 8. Calculate EOL cycle
    # ---------------------------------------------------------
    estimated_eol_cycle = (
        eol_soh - intercept
    ) / slope

    # ---------------------------------------------------------
    # 9. Safety bounds
    # ---------------------------------------------------------

    # EOL must be after the current cycle.
    minimum_eol = current_cycle

    # Do not allow absurdly distant EOL predictions.
    maximum_eol = current_cycle + 250

    estimated_eol_cycle = max(
        estimated_eol_cycle,
        minimum_eol
    )

    estimated_eol_cycle = min(
        estimated_eol_cycle,
        maximum_eol
    )

    # ---------------------------------------------------------
    # 10. Calculate RUL
    # ---------------------------------------------------------
    estimated_rul = (
        estimated_eol_cycle
        - current_cycle
    )

    estimated_rul = max(
        0.0,
        estimated_rul
    )

    # ---------------------------------------------------------
    # 11. Final EOL consistency check
    # ---------------------------------------------------------
    if predicted_soh <= eol_soh + 0.05:

        estimated_eol_cycle = current_cycle
        estimated_rul = 0.0

    return (
        float(slope),
        float(estimated_eol_cycle),
        float(estimated_rul)
    )