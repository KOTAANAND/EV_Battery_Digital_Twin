import numpy as np
from sklearn.preprocessing import PolynomialFeatures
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
    Estimate RUL using a quadratic SOH degradation model.

    The quadratic model captures accelerating battery degradation,
    unlike a simple linear model which can overestimate EOL early
    in the battery life.
    """

    if len(history_cycle) < 10 or len(history_soh) < 10:
        return 0.0, float(current_cycle), 0.0

    cycles = np.asarray(
        history_cycle,
        dtype=float
    )

    soh = np.asarray(
        history_soh,
        dtype=float
    )

    # Remove invalid values
    valid = (
        np.isfinite(cycles)
        & np.isfinite(soh)
    )

    cycles = cycles[valid]
    soh = soh[valid]

    if len(cycles) < 10:
        return 0.0, float(current_cycle), 0.0

    # Keep chronological order
    order = np.argsort(cycles)

    cycles = cycles[order]
    soh = soh[order]

    # Use the complete available degradation history.
    # This captures the long-term acceleration of degradation.
    X = cycles.reshape(-1, 1)

    polynomial = PolynomialFeatures(
        degree=2,
        include_bias=False
    )

    X_poly = polynomial.fit_transform(X)

    model = LinearRegression()
    model.fit(X_poly, soh)

    coefficients = model.coef_
    intercept = float(model.intercept_)

    # Quadratic model:
    #
    # SOH = a * cycle² + b * cycle + c
    #
    a = float(coefficients[1])
    b = float(coefficients[0])
    c = intercept

    # Current battery is already at EOL
    if predicted_soh <= eol_soh:
        slope = (
            2 * a * float(current_cycle) + b
        )

        return (
            slope,
            float(current_cycle),
            0.0
        )

    # Solve:
    #
    # a*x² + b*x + c = EOL_SOH
    #
    A = a
    B = b
    C = c - eol_soh

    # Handle near-linear case
    if abs(A) < 1e-10:

        if abs(B) < 1e-10:
            return (
                0.0,
                float("inf"),
                float("inf")
            )

        estimated_eol_cycle = -C / B

    else:

        discriminant = (
            B ** 2
            - 4 * A * C
        )

        if discriminant < 0:
            return (
                0.0,
                float("inf"),
                float("inf")
            )

        root1 = (
            -B + np.sqrt(discriminant)
        ) / (2 * A)

        root2 = (
            -B - np.sqrt(discriminant)
        ) / (2 * A)

        future_roots = [
            root
            for root in [root1, root2]
            if root >= float(current_cycle)
        ]

        if not future_roots:
            return (
                0.0,
                float("inf"),
                float("inf")
            )

        estimated_eol_cycle = min(
            future_roots
        )

    # EOL cannot occur before current cycle
    estimated_eol_cycle = max(
        estimated_eol_cycle,
        float(current_cycle)
    )

    estimated_rul = (
        estimated_eol_cycle
        - float(current_cycle)
    )

    # Instantaneous degradation rate
    degradation_slope = (
        2 * a * float(current_cycle)
        + b
    )

    return (
        float(degradation_slope),
        float(estimated_eol_cycle),
        max(0.0, float(estimated_rul))
    )