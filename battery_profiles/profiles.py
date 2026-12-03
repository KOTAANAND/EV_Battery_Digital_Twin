BATTERY_PROFILES = {

    "B0005_NMC": {
        "manufacturer": "NASA Test Dataset",
        "model": "B0005",
        "chemistry": "NMC",
        "rated_capacity_ah": 2.0,
        "nominal_voltage": 3.7,
        "max_voltage": 4.2,
        "min_voltage": 2.7
    },

    "GENERIC_NMC": {
        "manufacturer": "User Provided",
        "model": "Generic NMC",
        "chemistry": "NMC",
        "rated_capacity_ah": None,
        "nominal_voltage": None,
        "max_voltage": None,
        "min_voltage": None
    },

    "GENERIC_LFP": {
        "manufacturer": "User Provided",
        "model": "Generic LFP",
        "chemistry": "LFP",
        "rated_capacity_ah": None,
        "nominal_voltage": None,
        "max_voltage": None,
        "min_voltage": None
    }
}


def get_profile(battery_id):

    if battery_id not in BATTERY_PROFILES:
        raise ValueError(
            f"Battery profile not found: {battery_id}"
        )

    return BATTERY_PROFILES[battery_id]