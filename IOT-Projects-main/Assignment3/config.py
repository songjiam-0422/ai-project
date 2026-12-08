from pathlib import Path

# Data paths
DATA_DIR = "data"
RAW_DATA_DIR = Path(DATA_DIR) / "Raw_RealTime_Data"
PREPROCESSED_DATA_DIR = Path(DATA_DIR) / "Preprocessed_Data"
METADATA_PATH = Path(DATA_DIR) / "metadata.json"

# Output paths
OUTPUT_DIR = "output"
MODELS_DIR = "models"
PLOTS_DIR = "plots"

# Training parameters
TRAIN_RATIO = 0.6
VAL_RATIO = 0.2
TEST_RATIO = 0.2

# Feature engineering
WINDOW_SIZES = [1, 10, 60]  # seconds for message rate calculation
ROLLING_WINDOWS = [10, 60]  # for rolling statistics

# Model parameters
RANDOM_STATE = 42

# Fault injection
FAULT_LEVELS = [0.0, 0.1, 0.3]  # 0%, 10%, 30%

# Real-time detection
REALTIME_OUTPUT_CSV = "realtime_predictions.csv"
CHUNK_SIZE = 1000

