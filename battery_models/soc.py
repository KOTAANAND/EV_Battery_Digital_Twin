import numpy as np


def calculate_soc(current, time, capacity_ah, initial_soc=100.0):
    """
    Calculate battery State of Charge (SOC) using Coulomb counting.

    current   : current measurements in amperes
    time      : time measurements in seconds
    capacity_ah : battery capacity in Ah
    initial_soc : starting SOC in percentage
    """

    current = np.asarray(current, dtype=float).flatten()
    time = np.asarray(time, dtype=float).flatten()

    if len(current) != len(time):
        raise ValueError("Current and time arrays must have the same length.")

    charge_used = np.concatenate((
        [0],
        np.cumsum(
            (current[:-1] + current[1:]) / 2
            * np.diff(time)
        )
    )) / 3600

    soc = initial_soc - (np.abs(charge_used) / capacity_ah) * 100

    return np.clip(soc, 0, 100)