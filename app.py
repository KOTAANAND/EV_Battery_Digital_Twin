import streamlit as st

from vehicle_battery_profiles.profiles import VEHICLE_PROFILES


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EV Battery Digital Twin",
    page_icon="🔋",
    layout="wide"
)


# ============================================================
# TITLE
# ============================================================

st.title("EV Battery Digital Twin")

st.write(
    "Configure the vehicle and battery before starting the "
    "real-time battery health and remaining useful life simulation."
)


st.divider()


# ============================================================
# VEHICLE AND BATTERY CONFIGURATION
# ============================================================

st.header("Vehicle and Battery Configuration")


# ------------------------------------------------------------
# AUTOMOBILE COMPANY
# ------------------------------------------------------------

company = st.selectbox(
    "Automobile Company *",
    options=list(VEHICLE_PROFILES.keys()),
    index=None,
    placeholder="Select automobile company"
)

if company is None:
    st.error("Mandatory: Select an automobile company.")


# ------------------------------------------------------------
# VEHICLE MODEL
# ------------------------------------------------------------

if company is not None:

    vehicle_options = list(
        VEHICLE_PROFILES[company].keys()
    )

else:

    vehicle_options = []


vehicle_model = st.selectbox(
    "Vehicle Model *",
    options=vehicle_options,
    index=None,
    placeholder="Select vehicle model"
)

if vehicle_model is None:
    st.error("Mandatory: Select a vehicle model.")


# ------------------------------------------------------------
# BATTERY OPTION
# ------------------------------------------------------------

if (
    company is not None
    and vehicle_model is not None
):

    battery_options = list(
        VEHICLE_PROFILES[
            company
        ][
            vehicle_model
        ][
            "battery_options"
        ].keys()
    )

else:

    battery_options = []


battery_option = st.selectbox(
    "Battery Option *",
    options=battery_options,
    index=None,
    placeholder="Select battery option"
)

if battery_option is None:
    st.error("Mandatory: Select a battery option.")


# ============================================================
# BATTERY DETAILS
# ============================================================

st.header("Battery Details")


if (
    company is not None
    and vehicle_model is not None
    and battery_option is not None
):

    battery = VEHICLE_PROFILES[
        company
    ][
        vehicle_model
    ][
        "battery_options"
    ][
        battery_option
    ]

    # --------------------------------------------------------
    # DISPLAY SELECTED BATTERY INFORMATION
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.info(
            f"**Battery Model**\n\n"
            f"{battery['battery_model']}"
        )

    with col2:
        st.info(
            f"**Chemistry**\n\n"
            f"{battery['chemistry']}"
        )

    with col3:
        st.info(
            f"**Capacity**\n\n"
            f"{battery['capacity_kwh']} kWh"
        )

    with col4:
        st.info(
            f"**Nominal Voltage**\n\n"
            f"{battery['nominal_voltage']} V"
        )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info(
            f"**Rated Capacity**\n\n"
            f"{battery['rated_capacity_ah']} Ah"
        )

    with col2:
        st.info(
            f"**Recommended Battery Life**\n\n"
            f"{battery['recommended_life_years']} years"
        )

    with col3:
        st.info(
            f"**EOL SOH Threshold**\n\n"
            f"{battery['eol_soh']}%"
        )


st.divider()


# ============================================================
# BATTERY USAGE INFORMATION
# ============================================================

st.header("Battery Usage Information")


usage_duration = st.number_input(
    "Battery Usage Duration (Years) *",
    min_value=1,
    max_value=30,
    value=None,
    placeholder="Enter battery usage duration",
    step=1
)

if usage_duration is None:
    st.error(
        "Mandatory: Enter the battery usage duration."
    )


# ============================================================
# VALIDATION
# ============================================================

configuration_complete = (
    company is not None
    and vehicle_model is not None
    and battery_option is not None
    and usage_duration is not None
)


st.divider()


# ============================================================
# START SIMULATION
# ============================================================

st.header("Start Digital Twin")


if configuration_complete:

    if st.button(
        "▶ Start Simulation",
        type="primary",
        use_container_width=True
    ):

        battery = VEHICLE_PROFILES[
            company
        ][
            vehicle_model
        ][
            "battery_options"
        ][
            battery_option
        ]

        # ----------------------------------------------------
        # SAVE CONFIGURATION
        # ----------------------------------------------------

        st.session_state[
            "simulation_config"
        ] = {

            "company": company,

            "vehicle_model": vehicle_model,

            "battery_option": battery_option,

            "usage_duration": usage_duration,

            "battery": battery
        }

        # ----------------------------------------------------
        # OPEN SIMULATION PAGE
        # ----------------------------------------------------

        st.switch_page(
            "pages/simulation.py"
        )

else:

    st.button(
        "▶ Start Simulation",
        disabled=True,
        use_container_width=True
    )

    st.warning(
        "Complete all mandatory fields before starting "
        "the simulation."
    )