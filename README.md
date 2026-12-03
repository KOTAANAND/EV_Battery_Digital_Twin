# 🔋 EV Battery Digital Twin

An interactive **Electric Vehicle (EV) Battery Digital Twin** built with Python, Streamlit, Scikit-learn, and Plotly for real-time **State of Health (SOH)** monitoring, **Remaining Useful Life (RUL)** forecasting, and **End-of-Life (EOL)** detection.

The application combines vehicle/battery specification profiles with machine-learning-based telemetry replay (based on NASA's Li-ion `B0005` battery aging dataset) to visualize battery degradation and predict remaining service life cycle by cycle.

---

## 📌 What This Project Is About

Lithium-ion batteries in EVs degrade over repeated charge/discharge cycles due to capacity fade and internal resistance growth. This project builds a **Digital Twin** that mirrors physical battery behavior using operational telemetry (`cycle`, `voltage`, `current`, `temperature`) to:

1. **Predict State of Health (SOH %)** in real time using a pre-trained **Random Forest Regressor** (`data/soh_model.pkl`).
2. **Estimate Remaining Useful Life (RUL)** and **Estimated EOL Cycle** dynamically using a bounded **45-cycle sliding-window linear SOH degradation trend** (`battery_models/degradation_rul.py`).
3. **Classify Battery Health Status** live (`Healthy`, `Warning`, or `Degraded`) against each EV battery's configured EOL SOH threshold.
4. **Visualize Degradation Curves** interactively with Plotly, comparing measured SOH, predicted SOH, the EOL threshold line, and the projected EOL cycle.
5. **Benchmark & Validate Models**, including an experimental PyTorch **LSTM RUL model** (`battery_models/train_rul.py`), Coulomb-counting **State of Charge (SOC)** estimation (`battery_models/soc.py`), and validation scripts.

---

## ✨ Key Features

- **Vehicle & Battery Profile Selector (`app.py`)**: Supports popular EV models with pre-configured chemistry, kWh capacity, nominal voltage, rated capacity (Ah), recommended lifespan, and EOL SOH threshold:
  - **Tata**: Nexon EV (`30.2 kWh`, `40.5 kWh`), Tiago EV (`19.2 kWh`)
  - **Hyundai**: Kona Electric (`39.2 kWh`, `64 kWh`)
  - **MG**: ZS EV (`50.3 kWh`)
  - **Mahindra**: XUV400 EV (`34.5 kWh`, `39.4 kWh`)
- **Real-Time Simulation Dashboard (`pages/simulation.py`)**:
  - Live telemetry metrics: Cycle, Voltage (`V`), Current (`A`), and Temperature (`°C`)
  - Digital Twin outputs: Predicted SOH (`%`), Estimated RUL (`cycles`), Degradation Rate (`% SOH/cycle`), Estimated EOL Cycle, and Battery Status
  - Interactive Plotly SOH degradation chart with automatic EOL detection
- **Noise-Resilient RUL Estimator (`battery_models/degradation_rul.py`)**: Uses moving-average smoothing, recent 45-cycle linear regression, minimum degradation slope guarding, and bounded EOL safety limits.
- **Flexible Data Ingestion (`battery_profiles/data_importer.py`)**: Automatically normalizes common column aliases (`Cycle_Index`, `Voltage_measured`, `Current_measured`, `Temperature_measured`, etc.) when loading battery CSVs.

---

## 🚀 Steps to Use

### 1. Clone the Repository
```bash
git clone https://github.com/KOTAANAND/EV_Battery_Digital_Twin.git
cd EV_Battery_Digital_Twin
```

### 2. Create & Activate a Virtual Environment
**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install streamlit pandas numpy scikit-learn joblib plotly torch
```

### 4. Run the Digital Twin Application
```bash
streamlit run app.py
```

### 5. Configure and Start the Simulation
1. Open the local URL shown in your terminal (typically `http://localhost:8501`).
2. Under **Vehicle and Battery Configuration**, select:
   - **Automobile Company** (e.g., `Tata`, `Hyundai`, `MG`, `Mahindra`)
   - **Vehicle Model**
   - **Battery Option**
3. Review the auto-populated **Battery Details** (model, chemistry, capacity, nominal voltage, rated capacity, recommended life, and EOL SOH threshold).
4. Enter **Battery Usage Duration (Years)** (1–30).
5. Click **▶ Start Simulation** to launch the real-time Digital Twin view (`pages/simulation.py`).

---

## 🧪 Running Validation & Comparison Scripts

You can run the included model validation and comparison scripts from the project root:

```bash
# Validate SOH Random Forest predictions against data/battery_features.csv
python test_soh_model.py

# Validate the 45-cycle SOH degradation RUL estimator
python test_rul_validation.py

# Run the final validation summary on saved validation outputs
python final_validation/final_validation.py

# Print the model performance comparison table
python compare_models.py

# (Optional) Train and evaluate the experimental PyTorch RUL LSTM v2 model
python -m battery_models.train_rul
```

### Recorded Model Performance Summary (`compare_models.py`)
| Task | Method | MAE | RMSE | R² |
| :--- | :--- | :---: | :---: | :---: |
| **SOH Prediction** | Random Forest Regressor (168 samples) | `0.1084 %` | `0.1626 %` | `0.999747` |
| **RUL Estimation (Selected)** | SOH Degradation Trend (45-cycle window, 80% EOL) | `22.85 cycles` | `33.30 cycles` | — |
| **RUL Estimation (Experimental)** | PyTorch LSTM v2 | `71.25 cycles` | `73.66 cycles` | — |

---

## 🎯 Uses

- **EV Fleet Health Monitoring**: Track battery aging trends and flag packs approaching warning or End-of-Life thresholds.
- **Predictive Maintenance Scheduling**: Estimate remaining cycle life ahead of time to schedule servicing or battery replacement proactively.
- **Battery Research & Benchmarking**: Compare classical ML (Random Forest), trend-based degradation models, and deep learning (LSTM) on NASA's `B0005` cycling dataset.
- **Academic & Engineering Demonstrations**: Showcase an end-to-end Digital Twin workflow connecting telemetry data, ML inference, and interactive UI visualization.

---

## 💡 Benefits

- **Early Degradation Detection**: Clear status transitions (`Healthy` ≥ 90%, `Warning` ≥ EOL threshold, `Degraded` < EOL threshold) prevent unexpected range loss or downtime.
- **Stable, Interpretable RUL Forecasts**: Sliding-window trend fitting with smoothing and safety bounds avoids erratic jumps common in small-sample deep learning models.
- **Fast, Lightweight Execution**: Pre-trained Random Forest inference and linear trend estimation run smoothly in real time without GPU hardware.
- **Modular & Extensible**: Easily add new EV manufacturers/battery packs in `vehicle_battery_profiles/profiles.py` or plug in custom battery telemetry CSVs via `battery_profiles/data_importer.py`.

---

## 📁 Project Structure

```text
EV_Battery_Digital_Twin/
├── app.py                              # Main Streamlit configuration page
├── pages/
│   └── simulation.py                   # Real-time SOH/RUL simulation dashboard
├── battery_models/
│   ├── degradation_rul.py              # 45-cycle SOH trend RUL & EOL estimator
│   ├── soc.py                          # Coulomb-counting SOC calculation
│   ├── train_rul.py                    # PyTorch LSTM v2 training script
│   ├── rul_lstm.py / rul_data.py       # LSTM architecture & sequence preparation
│   └── prepare_data.py / metrics.py    # Data preprocessing & evaluation helpers
├── battery_profiles/
│   ├── data_importer.py                # CSV loader with column alias normalization
│   └── profiles.py / profile_loader.py # Battery profile definitions & loader
├── vehicle_battery_profiles/
│   └── profiles.py                     # EV manufacturer, model & battery specs
├── data/
│   ├── raw/B0005.mat                   # NASA Li-ion battery dataset
│   ├── battery_features.csv            # Processed cycle telemetry & SOH/RUL features
│   ├── soh_model.pkl                   # Trained Random Forest SOH model
│   ├── rul_lstm_v2.pth                 # Trained PyTorch LSTM v2 checkpoint
│   └── *_validation_results.csv        # Validation result outputs
├── final_validation/
│   └── final_validation.py             # End-to-end validation report script
├── compare_models.py                   # Model benchmark summary script
└── test_*.py                           # SOH & RUL test scripts
```
