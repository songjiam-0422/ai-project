# Assignment 4: Federated Learning for Remaining Useful Life (RUL) Prediction

This project implements a federated learning system for predicting the Remaining Useful Life (RUL) of turbofan engines using the NASA C-MAPSS FD001 dataset.

## Project Overview

The system trains LSTM-based models in a federated setting where each engine acts as a federated client. The implementation includes:

- **Data preprocessing** with time series windowing
- **Centralized training baseline** (LSTM, Temporal CNN, XGBoost)
- **Federated learning** using Flower framework (FedAvg algorithm)
- **Non-IID analysis** across clients
- **Evaluation and visualization** of results
- **Cost analysis** for communication overhead
- **Personalization analysis** per client

## Dataset

**NASA C-MAPSS FD001 Dataset**
- The dataset is already included in `data/CMAPSSDatA/` directory
- Files used:
  - `train_FD001.txt`
  - `test_FD001.txt`
  - `RUL_FD001.txt`
- Data format: Space-separated values with 26 columns (unit, cycle, 3 operational settings, 21 sensors)

## Project Structure

```
Assignment4/
├── data/
│   ├── raw/              # Raw NASA C-MAPSS data files
│   └── processed/        # Processed data (generated)
├── models/               # Saved trained models
├── plots/                # Visualization plots
├── output/               # Evaluation results (JSON)
├── config.py            # Configuration parameters
├── data_loader.py        # Data loading utilities
├── preprocessor.py      # Data preprocessing and windowing
├── models.py            # Model definitions (LSTM, TCNN, XGBoost)
├── federated_client.py  # Federated client simulation
├── federated_learning.py # Custom federated averaging (backup)
├── federated_learning_flower.py # Flower framework implementation
├── evaluator.py         # Evaluation metrics
├── analysis.py          # Cost and personalization analysis
├── visualization.py     # Plotting utilities
├── train_centralized.py # Centralized training script
├── train_federated.py   # Federated training script
├── train_all.py         # Run both and compare
└── requirements.txt     # Python dependencies
```

## Installation

1. **Create virtual environment** (recommended):
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Download dataset**:
   - Download NASA C-MAPSS FD001 from the link above
   - Extract and place files in `data/raw/`:
     - `train_FD001.txt`
     - `test_FD001.txt`
     - `RUL_FD001.txt`

## Usage

### Quick Start

Run both centralized and federated training with comparison:

```bash
python train_all.py
```

### Individual Training

**Centralized Training (Baseline)**:
```bash
python train_centralized.py
```

This will:
- Load and preprocess data
- Train LSTM, Temporal CNN, and XGBoost models
- Evaluate on test set
- Generate visualizations
- Save models and results

**Federated Learning**:
```bash
python train_federated.py
```

This will:
- Create federated clients (engines)
- Analyze non-IID distribution
- Run federated learning simulation
- Evaluate federated model
- Perform cost and personalization analysis
- Generate visualizations

## Configuration

Edit `config.py` to adjust parameters:

- `WINDOW_SIZE`: Time series window size (default: 30 cycles)
- `NUM_CLIENTS`: Number of federated clients (default: 10)
- `COMMUNICATION_ROUNDS`: Federated rounds (default: 20)
- `LOCAL_EPOCHS`: Local training epochs per round (default: 2)
- `EPOCHS`: Centralized training epochs (default: 50)
- `BATCH_SIZE`: Batch size (default: 32)
- `LEARNING_RATE`: Learning rate (default: 0.001)

## Output

### Models
- `models/lstm_centralized.h5` - Centralized LSTM model
- `models/tcnn_centralized.h5` - Centralized Temporal CNN model
- `models/xgb_centralized.pkl` - Centralized XGBoost model
- `models/lstm_federated.h5` - Federated LSTM model

### Results (JSON)
- `output/centralized_results.json` - Centralized model metrics
- `output/federated_results.json` - Federated model metrics and analysis
- `output/cost_analysis.json` - Communication cost analysis
- `output/personalization_analysis.json` - Per-client performance
- `output/comparison.json` - Centralized vs Federated comparison

### Visualizations
- `plots/sensor_trends.png` - Sensor trends per engine
- `plots/rul_vs_cycles.png` - RUL vs cycles visualization
- `plots/rul_distribution.png` - RUL distribution
- `plots/non_iid_analysis.png` - Non-IID distribution analysis
- `plots/training_history.png` - Training loss/MAE curves
- `plots/federated_convergence.png` - Federated learning convergence
- `plots/*_predictions.png` - Prediction comparisons
- `plots/model_comparison.png` - Model performance comparison
- `plots/centralized_vs_federated.png` - Centralized vs Federated comparison

## Features

### 1. Data Preprocessing
- Normalization of sensor values
- Time series windowing (30 cycles default)
- RUL label generation

### 2. Models
- **LSTM**: Multi-layer LSTM with dropout
- **Temporal CNN**: 1D convolutional layers with global pooling
- **XGBoost**: Gradient boosting regressor

### 3. Federated Learning (Flower Framework)
- **Flower framework** for federated learning
- **FedAvg (Federated Averaging)** algorithm
- Non-IID data distribution across clients
- Configurable participation rates
- Per-round metrics tracking
- Global model evaluation on test set

### 4. Evaluation Metrics
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² (Coefficient of Determination)
- MAPE (Mean Absolute Percentage Error)
- NASA C-MAPSS scoring function

### 5. Analysis
- **Non-IID Analysis**: RUL distributions, degradation lengths, variance per client
- **Cost Analysis**: Model size, communication overhead, partial participation impact
- **Personalization**: Per-client error distribution, worst-case vs average performance

## Results Interpretation

### Centralized vs Federated
- Compare performance metrics (MAE, RMSE, R²)
- Analyze convergence behavior
- Evaluate communication efficiency

### Non-IID Characteristics
- Different engines have different degradation patterns
- RUL distributions vary across clients
- Sensor variance differs per client


## Troubleshooting

**Dataset not found**:
- Ensure NASA C-MAPSS files are in `data/raw/`
- Check file names match exactly: `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`

**Memory issues**:
- Reduce `BATCH_SIZE` in `config.py`
- Reduce `NUM_CLIENTS` or `WINDOW_SIZE`
- Process data in chunks


## Federated Learning Framework

This project uses **Flower (flwr)** framework for federated learning:

