# Quick Start Guide

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

## Dataset Setup

1. Download the MQTTEEB-D dataset from: https://data.mendeley.com/datasets/jfttfin6tr/1
2. Extract and place in `data/` directory:
   ```
   data/
   ├── Raw_RealTime_Data/
   │   └── *.csv
   ├── Preprocessed_Data/
   │   └── *.csv
   └── metadata.json (optional)
   ```

3. Update `DATA_DIR` in `train_models.py` if needed (default: "data")

## Running the Pipeline

### Step 1: Train Models

```bash
python train_models.py
```

This will:
- Load and preprocess data
- Extract features
- Train all 6 models
- Evaluate on test set
- Run fault injection experiments
- Generate visualizations

**Output:**
- `models/` - Trained models
- `output/` - JSON results
- `plots/` - Visualization plots

### Step 2: Real-Time Detection

```bash
python run_realtime_detection.py test_data.csv RandomForest
```

**Output:**
- `realtime_predictions.csv` - Predictions with timestamps and confidence



