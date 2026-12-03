import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
import plotly.graph_objects as go

from battery_models.degradation_rul import estimate_rul
from vehicle_battery_profiles.profiles import VEHICLE_PROFILES


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EV Battery Digital Twin",
    layout="wide"
)


# ============================================================
# LOAD DATA AND MODEL
# ============================================================

df = pd.read_csv(
    "data/battery_features.csv"
)

soh_model = joblib.load(
    "data/soh_model.pkl"
)


# ============================================================
# TITLE
# ============================================================

st.title("EV Battery Digital Twin")

st.write(
    "Real-Time Battery Health and Remaining Useful Life Prediction"
)


# ============================================================
# VEHICLE AND BATTERY SELECTION
# ============================================================

st.subheader("Vehicle and Battery Configuration")

col1, col2, col3 = st.columns(3)


# ------------------------------------------------------------
# COMPANY
# ------------------------------------------------------------

with col1:

    company = st.selectbox(
        "Automobile Company *",
        list(VEHICLE_PROFILES.keys())
    )


# ------------------------------------------------------------
# VEHICLE MODEL
# ------------------------------------------------------------

vehicle_models = list(
    VEHICLE_PROFILES[company].keys()
)

with col2:

    vehicle_model = st.selectbox(
        "Vehicle Model *",
        vehicle_models
    )


# ------------------------------------------------------------
# BATTERY
# ------------------------------------------------------------

battery_options = list(
    VEHICLE_PROFILES[company][vehicle_model]["battery_options"].keys()
)

with col3:

    battery_option = st.selectbox(
        "Battery Option *",
        battery_options
    )


# ============================================================
# SELECTED BATTERY PROFILE
# ============================================================

selected_battery = VEHICLE_PROFILES[
    company
][
    vehicle_model
][
    "battery_options"
][
    battery_option
]


chemistry = selected_battery["chemistry"]
battery_model = selected_battery["battery_model"]
capacity_kwh = selected_battery["capacity_kwh"]
nominal_voltage = selected_battery["nominal_voltage"]
rated_capacity = selected_battery["rated_capacity_ah"]
recommended_life_years = selected_battery["recommended_life_years"]
eol_soh = selected_battery["eol_soh"]


# ============================================================
# ESTIMATION PERIOD
# ============================================================

st.subheader("Battery Usage Information")

col1, col2 = st.columns(2)

with col1:

    usage_years = st.number_input(
        "Battery Usage Duration (Years) *",
        min_value=1,
        max_value=20,
        value=recommended_life_years,
        step=1
    )

with col2:

    st.metric(
        "Recommended Battery Life",
        f"{recommended_life_years} years"
    )


# ============================================================
# BATTERY INFORMATION
# ============================================================

st.divider()

st.subheader("Selected Battery Information")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Company",
    company
)

col2.metric(
    "Vehicle Model",
    vehicle_model
)

col3.metric(
    "Battery Model",
    battery_model
)

col4.metric(
    "Chemistry",
    chemistry
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Battery Capacity",
    f"{capacity_kwh:.1f} kWh"
)

col2.metric(
    "Nominal Voltage",
    f"{nominal_voltage:.0f} V"
)

col3.metric(
    "Rated Capacity",
    f"{rated_capacity:.1f} Ah"
)

col4.metric(
    "EOL SOH Threshold",
    f"{eol_soh:.0f}%"
)


# ============================================================
# SIMULATION CONTROLS
# ============================================================

st.divider()

st.subheader("Real-Time Battery Simulation")

start = st.button(
    "Start Simulation"
)

if not start:

    st.info(
        "Select the vehicle and battery configuration, "
        "then click 'Start Simulation'."
    )


# ============================================================
# REAL-TIME SIMULATION
# ============================================================

if start:

    measurement_placeholder = st.empty()
    prediction_placeholder = st.empty()
    chart_placeholder = st.empty()

    history_soh = []
    history_cycle = []

    for _, row in df.iterrows():

        # ----------------------------------------------------
        # CURRENT BATTERY MEASUREMENTS
        # ----------------------------------------------------

        cycle = float(
            row["cycle"]
        )

        voltage = float(
            row["voltage"]
        )

        current = float(
            row["current"]
        )

        temperature = float(
            row["temperature"]
        )


        # ----------------------------------------------------
        # SOH PREDICTION
        # ----------------------------------------------------

        X_soh = pd.DataFrame([
            {
                "cycle": cycle,
                "voltage": voltage,
                "current": current,
                "temperature": temperature
            }
        ])

        predicted_soh = float(
            soh_model.predict(X_soh)[0]
        )

        predicted_soh = np.clip(
            predicted_soh,
            0,
            100
        )


        # ----------------------------------------------------
        # STORE PREDICTION HISTORY
        # ----------------------------------------------------

        history_cycle.append(
            cycle
        )

        history_soh.append(
            predicted_soh
        )


        # ----------------------------------------------------
        # RUL ESTIMATION
        # ----------------------------------------------------

        if len(history_soh) >= 10:

            (
                degradation_slope,
                estimated_eol_cycle,
                predicted_rul
            ) = estimate_rul(

                history_cycle,

                history_soh,

                cycle,

                predicted_soh,

                window=min(
                    45,
                    len(history_soh)
                ),

                eol_soh=eol_soh
            )

        else:

            predicted_rul = None

            estimated_eol_cycle = None

            degradation_slope = None


        # ----------------------------------------------------
        # BATTERY STATUS
        # ----------------------------------------------------

        if predicted_soh >= 90:

            battery_status = "Healthy"

        elif predicted_soh >= eol_soh:

            battery_status = "Warning"

        else:

            battery_status = "Degraded"


        # ====================================================
        # BATTERY MEASUREMENTS
        # ====================================================

        with measurement_placeholder.container():

            st.subheader(
                "Battery Measurements"
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Cycle",
                int(cycle)
            )

            col2.metric(
                "Voltage",
                f"{voltage:.2f} V"
            )

            col3.metric(
                "Current",
                f"{current:.2f} A"
            )

            col4.metric(
                "Temperature",
                f"{temperature:.2f} °C"
            )


        # ====================================================
        # DIGITAL TWIN PREDICTION
        # ====================================================

        with prediction_placeholder.container():

            st.subheader(
                "Digital Twin Prediction"
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Predicted SOH",
                f"{predicted_soh:.2f}%"
            )

            if predicted_rul is not None:

                col2.metric(
                    "Estimated RUL",
                    f"{predicted_rul:.1f} cycles"
                )

            else:

                col2.metric(
                    "Estimated RUL",
                    "Calculating..."
                )

            col3.metric(
                "Battery Status",
                battery_status
            )


            # ------------------------------------------------
            # BATTERY LIFE INFORMATION
            # ------------------------------------------------

            st.subheader(
                "Battery Life Information"
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "EOL SOH Threshold",
                f"{eol_soh:.0f}%"
            )

            if estimated_eol_cycle is not None:

                col2.metric(
                    "Estimated EOL Cycle",
                    f"{estimated_eol_cycle:.1f}"
                )

            else:

                col2.metric(
                    "Estimated EOL Cycle",
                    "Calculating..."
                )

            if degradation_slope is not None:

                col3.metric(
                    "Degradation Rate",
                    f"{abs(degradation_slope):.4f}% SOH/cycle"
                )

            else:

                col3.metric(
                    "Degradation Rate",
                    "Calculating..."
                )


        # ====================================================
        # SOH GRAPH
        # ====================================================

        with chart_placeholder.container():

            st.subheader(
                "Battery SOH Degradation"
            )

            fig = go.Figure()


            # ------------------------------------------------
            # MEASURED SOH
            # ------------------------------------------------

            history = df[
                df["cycle"] <= cycle
            ]

            fig.add_trace(
                go.Scatter(
                    x=history["cycle"],
                    y=history["SOH"],
                    mode="lines",
                    name="Measured SOH"
                )
            )


            # ------------------------------------------------
            # PREDICTED SOH
            # ------------------------------------------------

            fig.add_trace(
                go.Scatter(
                    x=history_cycle,
                    y=history_soh,
                    mode="lines",
                    name="Predicted SOH"
                )
            )


            # ------------------------------------------------
            # EOL THRESHOLD
            # ------------------------------------------------

            fig.add_hline(
                y=eol_soh,
                line_dash="dash",
                annotation_text=f"EOL Threshold ({eol_soh:.0f}%)"
            )


            # ------------------------------------------------
            # ESTIMATED EOL
            # ------------------------------------------------

            if estimated_eol_cycle is not None:

                fig.add_vline(
                    x=estimated_eol_cycle,
                    line_dash="dot",
                    annotation_text="Estimated EOL"
                )


            # ------------------------------------------------
            # GRAPH LAYOUT
            # ------------------------------------------------

            fig.update_layout(

                xaxis_title="Battery Cycle",

                yaxis_title="SOH (%)",

                yaxis=dict(
                    range=[60, 105]
                ),

                height=450,

                margin=dict(
                    l=40,
                    r=40,
                    t=40,
                    b=40
                )
            )


            st.plotly_chart(
                fig,
                use_container_width=True
            )


        # ====================================================
        # SIMULATION SPEED
        # ====================================================

        time.sleep(0.15)


        # ====================================================
        # EOL DETECTION
        # ====================================================

        if predicted_soh <= eol_soh:

            st.warning(
                f"Battery reached EOL at cycle {cycle:.0f}. "
                f"Predicted SOH: {predicted_soh:.2f}%"
            )

            break