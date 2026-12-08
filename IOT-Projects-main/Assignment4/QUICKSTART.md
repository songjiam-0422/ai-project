# Quick Start Guide

## Installation

```bash
# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Note: Flower simulation requires Ray, which is included in requirements.txt
# If you encounter issues, you can install separately:
# pip install flwr[simulation] ray
```

## Dataset Setup

The dataset is already included in the project at `data/CMAPSSDatA/`:
   ```
   data/CMAPSSDatA/
   ├── train_FD001.txt
   ├── test_FD001.txt
   └── RUL_FD001.txt
   ```

The data files are space-separated with 26 columns:
- Column 1: Unit number (engine ID)
- Column 2: Time in cycles
- Columns 3-5: Operational settings (3)
- Columns 6-26: Sensor measurements (21)

## Running the Pipeline

### Option 1: Run Everything (Recommended)

```bash
python train_all.py
```

This will:
- Train centralized models (LSTM, Temporal CNN, XGBoost)
- Train federated learning model
- Compare results
- Generate all visualizations
- Save models and results

### Option 2: Run Separately

**Centralized Training Only:**
```bash
python train_centralized.py
```

**Federated Learning Only:**
```bash
python train_federated.py
```

## Output Locations

- **Models**: `models/` directory
- **Plots**: `plots/` directory
- **Results**: `output/` directory (JSON files)

## Configuration

Edit `config.py` to adjust:
- `WINDOW_SIZE`: Time series window size (default: 30)
- `NUM_CLIENTS`: Number of federated clients (default: 10)
- `COMMUNICATION_ROUNDS`: Federated rounds (default: 20)
- `EPOCHS`: Training epochs (default: 50)

## Expected Runtime

- Centralized training: ~5-15 minutes (depending on hardware)
- Federated learning: ~10-30 minutes (depending on rounds and clients)

**Note**: On Apple Silicon Macs, training will automatically use MPS (Metal Performance Shaders) for GPU acceleration, which significantly speeds up training.

## Troubleshooting
