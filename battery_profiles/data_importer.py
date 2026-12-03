import pandas as pd


COLUMN_ALIASES = {

    "cycle": [
        "cycle",
        "Cycle",
        "cycles",
        "Cycle_Index"
    ],

    "voltage": [
        "voltage",
        "Voltage",
        "Voltage_measured",
        "voltage_measured",
        "V"
    ],

    "current": [
        "current",
        "Current",
        "Current_measured",
        "current_measured",
        "I"
    ],

    "temperature": [
        "temperature",
        "Temperature",
        "Temperature_measured",
        "temperature_measured",
        "temp",
        "Temp"
    ],

    "capacity": [
        "capacity",
        "Capacity",
        "capacity_Ah",
        "Capacity_Ah"
    ],

    "SOH": [
        "SOH",
        "soh",
        "State_of_Health"
    ],

    "RUL": [
        "RUL",
        "rul",
        "Remaining_Useful_Life"
    ]
}


def find_column(df, aliases):

    for column in aliases:

        if column in df.columns:
            return column

    return None


def standardize_columns(df):

    df = df.copy()

    rename_map = {}

    for standard_name, aliases in COLUMN_ALIASES.items():

        found = find_column(
            df,
            aliases
        )

        if found is not None:
            rename_map[found] = standard_name

    df = df.rename(
        columns=rename_map
    )

    return df


def validate_data(df):

    required = [
        "cycle",
        "voltage",
        "current",
        "temperature"
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
        )

    return True


def load_battery_csv(csv_path):

    df = pd.read_csv(csv_path)

    df = standardize_columns(df)

    validate_data(df)

    df = df.sort_values(
        "cycle"
    ).reset_index(drop=True)

    return df