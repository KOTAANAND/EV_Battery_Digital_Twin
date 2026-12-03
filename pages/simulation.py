import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
import plotly.graph_objects as go

from battery_models.degradation_rul import estimate_rul


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EV Battery Digital Twin - Simulation",
    page_icon="🔋",
    layout="wide"
)


# ============================================================
# GET CONFIGURATION FROM PAGE 1
# ============================================================

config = st.session_state.get("simulation_config")


if config is None:

    st.warning(
        "No vehicle and battery configuration was selected."
    )

    if st.button("Go to Configuration"):

        st.switch_page("app.py")

    st.stop()


# ============================================================
# CONFIGURATION VALUES
# ============================================================

battery = config["battery"]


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


st.divider()


# ============================================================
# BACK TO CONFIGURATION
# ============================================================

if st.button("← Back to Configuration"):

    st.session_state.pop(
        "simulation_config",
        None
    )

    st.switch_page("app.py")


# ============================================================
# SIMULATION
# ============================================================

st.subheader("Real-Time Battery Simulation")

st.info(
    "The digital twin is replaying battery measurements "
    "and calculating SOH and RUL in real time."
)


measurement_placeholder = st.empty()

prediction_placeholder = st.empty()

chart_placeholder = st.empty()

status_placeholder = st.empty()


# ============================================================
# HISTORY
# ============================================================

history_soh = []

history_cycle = []


# ============================================================
# SIMULATION LOOP
# ============================================================

for _, row in df.iterrows():

    # --------------------------------------------------------
    # MEASUREMENTS
    # --------------------------------------------------------

    cycle = float(row["cycle"])

    voltage = float(row["voltage"])

    current = float(row["current"])

    temperature = float(row["temperature"])


    # --------------------------------------------------------
    # SOH PREDICTION
    # --------------------------------------------------------

    X_soh = pd.DataFrame(
        [
            {
                "cycle": cycle,
                "voltage": voltage,
                "current": current,
                "temperature": temperature
            }
        ]
    )


    predicted_soh = float(
        soh_model.predict(X_soh)[0]
    )


    predicted_soh = np.clip(
        predicted_soh,
        0,
        100
    )


    # --------------------------------------------------------
    # HISTORY
    # --------------------------------------------------------

    history_cycle.append(cycle)

    history_soh.append(predicted_soh)


    # --------------------------------------------------------
    # RUL
    # --------------------------------------------------------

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

            eol_soh=battery["eol_soh"]
        )

    else:

        predicted_rul = None

        estimated_eol_cycle = None

        degradation_slope = None


    # --------------------------------------------------------
    # BATTERY STATUS
    # --------------------------------------------------------

    if predicted_soh >= 90:

        battery_status = "Healthy"

    elif predicted_soh >= battery["eol_soh"]:

        battery_status = "Warning"

    else:

        battery_status = "Degraded"


    # ========================================================
    # CURRENT MEASUREMENTS
    # ========================================================

    with measurement_placeholder.container():

        st.subheader("Current Battery Measurements")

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


    # ========================================================
    # DIGITAL TWIN RESULT
    # ========================================================

    with prediction_placeholder.container():

        st.subheader("Digital Twin Prediction")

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


        # ----------------------------------------------------
        # BATTERY LIFE INFORMATION
        # ----------------------------------------------------

        st.subheader("Battery Life Information")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "EOL SOH Threshold",
            f"{battery['eol_soh']:.0f}%"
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


    # ========================================================
    # SOH GRAPH
    # ========================================================

    with chart_placeholder.container():

        st.subheader("Battery SOH Degradation")

        fig = go.Figure()


        # ----------------------------------------------------
        # MEASURED SOH
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # PREDICTED SOH
        # ----------------------------------------------------

        fig.add_trace(
            go.Scatter(
                x=history_cycle,
                y=history_soh,
                mode="lines",
                name="Predicted SOH"
            )
        )


        # ----------------------------------------------------
        # EOL THRESHOLD
        # ----------------------------------------------------

        fig.add_hline(
            y=battery["eol_soh"],
            line_dash="dash",
            annotation_text=(
                f"EOL Threshold "
                f"({battery['eol_soh']:.0f}%)"
            )
        )


        # ----------------------------------------------------
        # ESTIMATED EOL
        # ----------------------------------------------------

        if estimated_eol_cycle is not None:

            fig.add_vline(
                x=estimated_eol_cycle,
                line_dash="dot",
                annotation_text="Estimated EOL"
            )


        # ----------------------------------------------------
        # GRAPH
        # ----------------------------------------------------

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


    # ========================================================
    # EOL DETECTION
    # ========================================================

    if predicted_soh <= battery["eol_soh"]:

        with status_placeholder.container():

            st.warning(
                f"Battery reached EOL at cycle "
                f"{cycle:.0f}. "
                f"Predicted SOH: "
                f"{predicted_soh:.2f}%"
            )

        break


    # ========================================================
    # SIMULATION SPEED
    # ========================================================

    time.sleep(0.15)


# ============================================================
# SIMULATION COMPLETE
# ============================================================

st.success(
    "Battery simulation completed successfully."
)