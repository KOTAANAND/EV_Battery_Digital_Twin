import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
import plotly.graph_objects as go

from battery_models.soc import calculate_soc
from battery_models.degradation_rul import estimate_rul
from battery_profiles.profile_loader import get_profile


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EV Battery Digital Twin",
    layout="wide"
)


# ============================================================
# LOAD DATA AND MODELS
# ============================================================

df = pd.read_csv("data/battery_features.csv")

soh_model = joblib.load(
    "data/soh_model.pkl"
)


# ============================================================
# BATTERY PROFILE
# ============================================================

profile = get_profile("B0005_NMC")

manufacturer = profile["manufacturer"]
model_name = profile["model"]
chemistry = profile["chemistry"]
rated_capacity = profile["rated_capacity_ah"]
nominal_voltage = profile["nominal_voltage"]


# ============================================================
# TITLE
# ============================================================

st.title("EV Battery Digital Twin")

st.write(
    "Real-Time Battery Health and Remaining Useful Life Prediction"
)


# ============================================================
# BATTERY INFORMATION
# ============================================================

st.subheader("Battery Information")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Manufacturer",
    manufacturer
)

col2.metric(
    "Battery Model",
    model_name
)

col3.metric(
    "Chemistry",
    chemistry
)

col4.metric(
    "Rated Capacity",
    f"{rated_capacity:.1f} Ah"
)


st.divider()


# ============================================================
# SIMULATION CONTROLS
# ============================================================

st.subheader("Real-Time Battery Simulation")

start = st.button("Start Simulation")

if not start:
    st.info("Click 'Start Simulation' to replay the battery data in real time.")

# ============================================================
# SIMULATION
# ============================================================

if start:

    measurement_placeholder = st.empty()

    prediction_placeholder = st.empty()

    chart_placeholder = st.empty()

    history_soh = []

    history_cycle = []

    for _, row in df.iterrows():

        cycle = float(row["cycle"])

        voltage = float(row["voltage"])

        current = float(row["current"])

        temperature = float(row["temperature"])

        capacity = float(row["capacity"])


        # ====================================================
        # SOH PREDICTION
        # ====================================================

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


        # ====================================================
        # STORE HISTORY
        # ====================================================

        history_cycle.append(
            cycle
        )

        history_soh.append(
            predicted_soh
        )


        # ====================================================
        # RUL ESTIMATION
        # ====================================================

        # ====================================================
        # RUL ESTIMATION
        # ====================================================

        if len(history_soh) >= 10:

            rul_result = estimate_rul(
                df,
                cycle,
                predicted_soh,
                window=min(30, len(history_soh)),
                eol_soh=80.0
            )

            degradation_slope, estimated_eol_cycle, predicted_rul = rul_result

        else:

            predicted_rul = None

            estimated_eol_cycle = None

            degradation_slope = None


        # ====================================================
        # BATTERY STATUS
        # ====================================================

        if predicted_soh >= 90:

            battery_status = "Healthy"

        elif predicted_soh >= 80:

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


            st.subheader(
                "Battery Life Information"
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "EOL SOH Threshold",
                "80%"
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
                    f"{degradation_slope:.4f}"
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


            # Actual dataset SOH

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


            # Predicted SOH

            fig.add_trace(
                go.Scatter(
                    x=history_cycle,
                    y=history_soh,
                    mode="lines",
                    name="Predicted SOH"
                )
            )


            # EOL threshold

            fig.add_hline(
                y=80,
                line_dash="dash",
                annotation_text="EOL Threshold (80%)"
            )


            # Estimated EOL

            if estimated_eol_cycle is not None:

                fig.add_vline(
                    x=estimated_eol_cycle,
                    line_dash="dot",
                    annotation_text="Estimated EOL"
                )


            fig.update_layout(
                xaxis_title="Battery Cycle",
                yaxis_title="SOH (%)",
                yaxis=dict(
                    range=[60, 105]
                ),
                height=450
            )


            st.plotly_chart(
                fig,
                use_container_width=True
            )


        # ====================================================
        # SIMULATION SPEED
        # ====================================================

        time.sleep(0.15)

        if predicted_soh <= 80:
            st.warning(
                f"Battery reached EOL at cycle {cycle:.0f}. "
                f"Predicted SOH: {predicted_soh:.2f}%"
            )
            break