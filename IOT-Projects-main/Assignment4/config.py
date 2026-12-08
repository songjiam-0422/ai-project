"""
Configuration file for Federated Learning RUL Prediction Assignment
"""
import os

# Data paths
DATA_DIR = "data"
RAW_DATA_DIR = os.path.join(DATA_DIR, "CMAPSSDatA")  # Note: capital A at the end
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

# NASA C-MAPSS FD001 dataset files
TRAIN_FILE = "train_FD001.txt"
TEST_FILE = "test_FD001.txt"
RUL_FILE = "RUL_FD001.txt"

# Preprocessing parameters
WINDOW_SIZE = 30  # Time series window size (cycles)
NORMALIZE = True  # Whether to normalize sensor values

# Model parameters
LSTM_UNITS = [64, 32]  # LSTM layer units
DROPOUT_RATE = 0.2
LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 50  ## TOO MUCH BUT AT LEAST IT DID SOMETHING

# Federated Learning parameters
NUM_CLIENTS = 10  # Number of federated clients (engines)
LOCAL_EPOCHS = 2  # Local training epochs per round
COMMUNICATION_ROUNDS = 20  # Number of federated rounds
PARTICIPATION_RATE = 1.0  # Fraction of clients participating each round  ## THIS WAS NOT GOOD 

# Evaluation
TEST_SIZE = 0.2
VAL_SIZE = 0.1
RANDOM_STATE = 42

# Output paths
MODELS_DIR = "models"
PLOTS_DIR = "plots"
OUTPUT_DIR = "output"

# Sensor column names (NASA C-MAPSS has 21 sensors)
SENSOR_COLUMNS = [f"sensor_{i:02d}" for i in range(1, 22)]
OPERATIONAL_COLUMNS = ["op_setting_1", "op_setting_2", "op_setting_3"]
CYCLE_COLUMN = "cycle"
UNIT_COLUMN = "unit"
