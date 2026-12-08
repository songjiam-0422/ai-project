# IoT — Master Data Science

Repository of IoT projects: protocol simulation (HTTP/MQTT, Modbus/CoAP), intrusion detection for MQTT, and federated learning for remaining useful life prediction.

---

## Repository structure

| Assignment | Topic | Key technologies |
|------------|--------|------------------|
| **Assignment 1** | IoT protocol simulation (HTTP vs MQTT) | Flask, Paho-MQTT, Pandas |
| **Assignment 2** | IoT simulation (Modbus + CoAP) & gateway | asyncio, optional aiocoap/pymodbus |
| **Assignment 3** | MQTT intrusion detection (IDS) | scikit-learn, RandomForest, Isolation Forest |
| **Assignment 4** | Federated learning for RUL prediction | TensorFlow, Flower, NASA C-MAPSS |

Each assignment is self-contained with its own dependencies and instructions. See the table below and each folder’s README for details.

---

## Assignment 1 — HTTP vs MQTT IoT simulation

**Goal:** Simulate a small-scale IoT system where devices send sensor data to collectors over **HTTP/REST** and **MQTT**, then compare latency and behaviour.

**Highlights:**
- Configurable number of devices (e.g. 10), split between HTTP and MQTT
- Devices read from `.dat` files in a `Dataset/` folder (one file per device)
- **HTTP collector:** Flask server receiving POSTs at `/ingest`
- **MQTT collector:** Subscribes to a topic and logs messages with timestamps
- Latency measurement and CSV storage; summary statistics and visualizations

**Run:**
```bash
cd "Assignment1 "   # or Assignment1, depending on your folder name
pip install -r requirements.txt
# Start MQTT broker (e.g. mosquitto) if using MQTT
python run_simulation.py
python visualize.py
```

**Output:** `iot_data.csv`, `summary.csv`, and plots (e.g. `plots.png`).

**Config:** `config.json` (dataset path, number of devices, message interval, duration, HTTP/MQTT ports, etc.).

---

## Assignment 2 — Modbus + CoAP IoT simulation

**Goal:** Simulate industrial-style IoT with **Modbus** and **CoAP** device simulators feeding a central **gateway** that records readings and supports **fault injection** (packet loss, latency, device failure).

**Highlights:**
- **Modbus:** server wrapper + device simulator (register-based); optional `pymodbus`
- **CoAP:** server + device simulator; optional `aiocoap` (TCP JSON-line fallback if not installed)
- **Gateway:** receives sensor data, computes latency, appends to CSV
- **Fault injector:** configurable loss rate, latency range, failure probability/duration
- **Visualisation:** 2×2 dashboard (time-series, latency histograms, PDR vs fault, jitter)

**Run:**
```bash
cd Assignment2
pip install -r requirements.txt
# Optional: pip install aiocoap pymodbus
# Place input CSV as industrial_fault_iot.csv (or set in run_simulation.py)
python run_simulation.py
python visualisation.py
```

**Output:** `gateway_output.csv`, `assignment_plots.png`.

**Input:** CSV with sensor columns (e.g. `vibration`, `temperature`) used by the simulators.

---

## Assignment 3 — MQTT intrusion detection system (IDS)

**Goal:** Build an **intrusion detection system** for MQTT IoT traffic using the **MQTTEEB-D** dataset: classify packets as benign or attack (DoS, SlowITE, Malformed, BruteForce, PublishFlood).

**Highlights:**
- **Preprocessing:** timestamp normalization, label mapping, missing values, categorical encoding, scaling, time-aware stratified split
- **Feature engineering:** 23+ features (e.g. MQTT header flags, frame length, TCP flags, message rates)
- **Models:** RandomForest (supervised) and Isolation Forest (unsupervised anomaly detection)
- **Evaluation:** Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrices
- **Fault injection:** robustness tests (e.g. random corruption, payload loss at 0%, 10%, 30%)
- **Real-time detection:** replay from CSV with saved models

**Run:**
```bash
cd Assignment3
pip install -r requirements.txt
# Ensure data in data/Preprocessed_Data/ and data/Raw_RealTime_Data/
python train_models.py
# Optional: real-time detection on a test CSV
python run_realtime_detection.py <input_csv> [RandomForest|IsolationForest]
```

**Output:** `models/*.pkl`, `output/test_results.json`, `output/feature_importance.json`, `output/fault_injection_results.json`, and plots in `plots/`.

---

## Assignment 4 — Federated learning for RUL prediction

**Goal:** Predict **Remaining Useful Life (RUL)** of turbofan engines using the **NASA C-MAPSS FD001** dataset, with **centralized baselines** and **federated learning** (each engine as a client).

**Highlights:**
- **Data:** NASA C-MAPSS FD001 (train/test/RUL); preprocessing with windowing and normalization
- **Centralized models:** LSTM, Temporal CNN, XGBoost
- **Federated learning:** Flower framework, FedAvg; non-IID analysis across clients
- **Analysis:** cost (communication overhead), personalization (per-client performance)
- **Evaluation:** MAE, RMSE, R², MAPE, NASA scoring

**Run:**
```bash
cd Assignment4
pip install -r requirements.txt
# Data in data/CMAPSSDatA/ (train_FD001.txt, test_FD001.txt, RUL_FD001.txt)
python train_all.py              # centralized + federated + comparison
# Or separately:
python train_centralized.py
python train_federated.py
```

**Output:** `models/*.h5` and `*.pkl`, `output/*.json` (metrics, cost, personalization), and plots in `plots/`.

---

## Quick reference

| Assignment | Main entry script(s) | Data / config |
|------------|----------------------|----------------|
| 1 | `run_simulation.py`, `visualize.py` | `Dataset/*.dat`, `config.json` |
| 2 | `run_simulation.py`, `visualisation.py` | `industrial_fault_iot.csv` |
| 3 | `train_models.py`, `run_realtime_detection.py` | `data/Preprocessed_Data/`, `data/Raw_RealTime_Data/` |
| 4 | `train_all.py`, `train_centralized.py`, `train_federated.py` | `data/CMAPSSDatA/`, `config.py` |

---

## General setup tips

- Prefer a **virtual environment** per assignment to avoid dependency conflicts:
  ```bash
  python3 -m venv venv
  source venv/bin/activate   # Windows: venv\Scripts\activate
  pip install -r requirements.txt
  ```
- **Assignment 1:** MQTT devices require a running broker (e.g. `mosquitto`).
- **Assignment 2:** Works without `aiocoap`/`pymodbus` using built-in fallbacks.
- **Assignment 4:** Flower uses Ray for simulation; on Apple Silicon, TensorFlow can use MPS for acceleration.

For more detail, run instructions, and troubleshooting, see each assignment’s **README** (and **QUICKSTART** where available).
