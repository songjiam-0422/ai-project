# IoT Intrusion Detection System (IDS) - Project Walkthrough

## Project Overview
This is an **Intrusion Detection System (IDS)** for MQTT IoT networks using machine learning. It analyzes network traffic patterns from the MQTTEEB-D dataset to classify network packets as either benign or one of 5 attack types.

---

## Dataset Information

### MQTTEEB-D Dataset
- **Total Records**: 2.5M+ (combined preprocessed datasets)
- **Attack Types** (6 classes):
  - `0` - Benign (normal traffic)
  - `1` - DoS (Denial of Service)
  - `2` - SlowITE (Slow attack)
  - `3` - Malformed (corrupted packets)
  - `4` - BruteForce (credential attacks)
  - `5` - PublishFlood (message flooding)

**Note**: Highly imbalanced dataset - attacks far outnumber benign traffic.

---

## Project Architecture

### Directory Structure
```
├── data/                          # Data storage
│   ├── Preprocessed_Data/        # Pre-processed datasets (6 files)
│   └── Raw_RealTime_Data/        # Raw sensor data
|   |___Test_Data/                 #!!! GENERATED Test Data
├── output/                        # Training results
│   ├── test_results.json         # Model evaluation metrics
│   ├── feature_importance.json   # Feature contribution analysis
│   ├── feature_list.json         # Extracted features metadata
│   └── fault_injection_results.json  # Robustness testing
├── models/                        # Saved trained models
│   ├── random_forest.pkl         # RandomForest classifier
│   ├── isolation_forest.pkl      # IsolationForest anomaly detector
│   ├── preprocessor.pkl          # Data preprocessing pipeline
│   └── feature_extractor.pkl     # Feature engineering pipeline
├── plots/                         # Visualizations
├── venv/                          # Python virtual environment
└── *.py                           # Core modules
```

---

## Core Modules Explained

### 1. **data_loader.py** - Data Loading
**Purpose**: Load and manage datasets from files

**Key Classes**:
- `MQTTDataLoader`: Handles loading raw and preprocessed data

**Functions**:
- `load_preprocessed_data()` - Load all CSV files from Preprocessed_Data directory
- `load_raw_data()` - Load raw sensor measurements
- `get_available_files()` - List all available data files

**Why It Matters**: Abstracts data I/O, makes it easy to switch between datasets

---

### 2. **preprocessor.py** - Data Preprocessing
**Purpose**: Clean, normalize, and prepare data for modeling

**Key Classes**:
- `MQTTPreprocessor`: Main preprocessing pipeline

**Key Methods**:
1. **`normalize_timestamps()`** - Convert timestamps to datetime, sort chronologically
2. **`map_labels()`** - Convert Target column (0-5) to binary (benign/attack) and multiclass labels
3. **`handle_missing_values()`** - Fill NaN values using forward fill, mean, or median
4. **`encode_categorical()`** - Convert categorical features to numeric (one-hot, label encoding)
5. **`normalize_features()`** - Standardize numeric features (StandardScaler)
6. **`time_aware_split()`** - **Stratified split** to maintain class balance across train/val/test
7. **`preprocess()`** - Complete pipeline orchestration

**Why It Matters**: 
- Raw data has missing values and mixed types
- Models need normalized inputs
- Proper train/test split prevents overfitting to data distribution artifacts

---

### 3. **feature_extractor.py** - Feature Engineering
**Purpose**: Create meaningful features from raw MQTT/TCP data

---

### 4. **base_model.py** - Base Model Interface
**Purpose**: Abstract base class for all models

**Key Methods**:
- `train()` - Fit model to data
- `predict()` - Make predictions
- `predict_proba()` - Get probability estimates
- `save()` / `load()` - Persist models to disk

**Why It Matters**: Ensures all models have consistent interface, enables easy comparison

---

### 5. **classical_models.py** - RandomForest Classifier
**Purpose**: Traditional ML classifier for IDS

**Key Class**:
- `RandomForestIDS`: Wrapper around scikit-learn's RandomForest

**Architecture**:
- 100 decision trees
- Max depth: 20 layers
- Random state: 42 (reproducible)

**Current Performance**:
- **Accuracy**: 98.63%
- **Precision**: 98.63% (few false positives)
- **Recall**: 100% (catches all attacks)
- **ROC-AUC**: 0.9527 (excellent discrimination)

**Top Features**:
1. `feature_mqtt_hdrflags` (29.4%)
2. `feature_frame_len` (14.8%)
3. `feature_tcp_flags` (14.2%)
4. `feature_msg_rate_10s` (12.7%)
5. `feature_msg_rate_60s` (10.9%)

**Why It Works**:
- MQTT header flags are strong attack indicators
- Benign clients follow consistent messaging patterns
- Attacks show abnormal packet sizes and rates

---

### 6. **anomaly_models.py** - IsolationForest Anomaly Detector
**Purpose**: Unsupervised anomaly detection

**Key Class**:
- `IsolationForestIDS`: Isolation Forest for detecting statistical outliers

**Why It Underperforms**:
- 98% of data are attacks → "normal" is actually mixed

**When It's Useful**: Detecting novel/zero-day attacks not in training data

---

### 7. **evaluator.py** - Model Evaluation
**Purpose**: Calculate performance metrics

**Key Classes**:
- `IDSEvaluator`: Computes metrics for binary and multiclass problems

**Metrics Calculated**:
- **Accuracy**: Overall correctness
- **Precision**: Of predicted attacks, % that are true attacks
- **Recall**: Of real attacks, % that are caught
- **F1 Score**: Harmonic mean of precision/recall
- **Confusion Matrix**: TP/TN/FP/FN breakdown
- **ROC-AUC**: Receiver Operating Characteristic curve
- **PR-AUC**: Precision-Recall curve
- **False Positive/Negative Rates**: Error analysis


---

### 8. **fault_injector.py** - Robustness Testing
**Purpose**: Simulate real-world data corruption and test model resilience

**Key Classes**:
- `FaultInjector`: Corrupts test data with various faults

**Fault Types**:
1. **RANDOM_CORRUPTION** (20%): Randomly flip feature values
2. **PAYLOAD_LOSS** (30%): Zero out payload fields

**Fault Levels Tested**:
- 0% (baseline)
- 10% (light corruption)
- 30% (heavy corruption)

**Results**: 
- RandomForest maintains 100% accuracy even with 30% corruption
- IsolationForest degrades gracefully

**Why It Matters**: Real IoT networks have packet loss, bit errors, malformed packets

---

### 9. **visualization.py** - Plotting & Analysis
**Purpose**: Create visualizations for results interpretation

**Key Classes**:
- `IDSVisualizer`: Generates publication-quality plots

**Plot Types**:
1. **Feature Distributions** - Histograms of features by class
2. **Confusion Matrices** - Model prediction breakdown
3. **Model Comparison** - Side-by-side metric comparison
4. **Feature Importance** - Bar charts of feature contributions
5. **Summary Dashboard** - Combined results overview


---

### 10. **train_models.py** - Main Training Pipeline
**Purpose**: Orchestrate entire workflow

**Execution Flow**:
```
1. Load Data
   ↓
2. Preprocess (normalize, encode, split)
   ↓
3. Extract Features (23 engineered features)
   ↓
4. Train Models
   ├─ RandomForest (supervised)
   └─ IsolationForest (unsupervised)
   ↓
5. Evaluate on Test Set
   ├─ Compute metrics
   └─ Generate confusion matrices
   ↓
6. Fault Injection Experiments
   ├─ 0% corruption (baseline)
   ├─ 10% corruption
   └─ 30% corruption
   ↓
7. Feature Importance Analysis
   └─ Show which features matter most
   ↓
8. Visualizations
   ├─ Distribution plots
   ├─ Confusion matrices
   ├─ Model comparison
   ├─ Feature importance
   └─ Summary dashboard
   ↓
9. Save Results
   ├─ output/test_results.json
   ├─ output/feature_importance.json
   ├─ output/fault_injection_results.json
   ├─ models/*.pkl (trained models)
   └─ plots/*.png (visualizations)
```

**Key Functions**:
- `load_and_preprocess_data()` - Steps 1-2
- `extract_features()` - Step 3
- `train_classical_models()` - RandomForest training
- `train_anomaly_models()` - IsolationForest training
- `evaluate_models()` - Metric computation
- `fault_injection_experiments()` - Robustness testing
- `analyze_feature_importance()` - Feature analysis

---

## Key Findings from Latest Run

1. 
### Model Performance Summary

**RandomForest**: Great
**IsolationForest**: Not great at all

2.
### Realtime detection
It does something, it detects something but being trained on 80% attack data SHOWS.-> fails to detect real legitimate labels
Further improvements: SMOTE?


### Feature Importance (Top 5)
1. **MQTT Header Flags** (29.4%) - Strongest attack indicator
2. **Frame Length** (14.8%) - Packet size patterns
3. **TCP Flags** (14.2%) - Network control patterns
4. **Message Rate (10s)** (12.7%) - Behavior patterns
5. **Message Rate (60s)** (10.9%) - Long-term patterns

---


