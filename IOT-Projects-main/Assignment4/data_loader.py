"""
Data loader for NASA C-MAPSS dataset
"""
import numpy as np
import pandas as pd
import os
from config import RAW_DATA_DIR, TRAIN_FILE, TEST_FILE, RUL_FILE, SENSOR_COLUMNS, OPERATIONAL_COLUMNS, CYCLE_COLUMN, UNIT_COLUMN


class CMAPSSDataLoader:
    """Loader for NASA C-MAPSS turbofan engine degradation dataset"""
    
    def __init__(self, data_dir=RAW_DATA_DIR):
        self.data_dir = data_dir
        self.column_names = [
            UNIT_COLUMN, CYCLE_COLUMN,
            *OPERATIONAL_COLUMNS,
            *SENSOR_COLUMNS
        ]
    
    def load_train_data(self):
        """Load training data from train_FD001.txt"""
        file_path = os.path.join(self.data_dir, TRAIN_FILE)
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Training file not found: {file_path}")
        
        # NASA C-MAPSS data is space-separated with no header
        # Format: unit, cycle, op_setting_1, op_setting_2, op_setting_3, sensor_1...sensor_21
        # Using regex separator to handle multiple spaces
        try:
            data = pd.read_csv(file_path, sep=r'\s+', header=None, names=self.column_names)
        except Exception:
            # Fallback for older pandas versions
            data = pd.read_csv(file_path, sep='\s+', header=None, names=self.column_names, engine='python')
        
        # Verify column count
        expected_cols = len(self.column_names)
        if len(data.columns) != expected_cols:
            raise ValueError(f"Expected {expected_cols} columns, got {len(data.columns)}. "
                           f"Check data format in {file_path}")
        
        return data
    
    def load_test_data(self):
        """Load test data from test_FD001.txt"""
        file_path = os.path.join(self.data_dir, TEST_FILE)
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Test file not found: {file_path}")
        
        # NASA C-MAPSS data is space-separated with no header
        # Format: unit, cycle, op_setting_1, op_setting_2, op_setting_3, sensor_1...sensor_21
        # Using regex separator to handle multiple spaces
        try:
            data = pd.read_csv(file_path, sep=r'\s+', header=None, names=self.column_names)
        except Exception:
            # Fallback for older pandas versions
            data = pd.read_csv(file_path, sep='\s+', header=None, names=self.column_names, engine='python')
        
        # Verify column count
        expected_cols = len(self.column_names)
        if len(data.columns) != expected_cols:
            raise ValueError(f"Expected {expected_cols} columns, got {len(data.columns)}. "
                           f"Check data format in {file_path}")
        
        return data
    
    def load_rul_labels(self):
        """Load RUL labels for test data"""
        file_path = os.path.join(self.data_dir, RUL_FILE)
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"RUL file not found: {file_path}")
        
        # RUL file has one value per line (one per test engine)
        try:
            rul = pd.read_csv(file_path, sep=r'\s+', header=None, names=["RUL"])
        except Exception:
            # Fallback for older pandas versions
            rul = pd.read_csv(file_path, sep='\s+', header=None, names=["RUL"], engine='python')
        return rul
    
    def get_engine_data(self, data, engine_id):
        """Extract data for a specific engine"""
        return data[data[UNIT_COLUMN] == engine_id].copy()
    
    def get_all_engine_ids(self, data):
        """Get list of all unique engine IDs"""
        return sorted(data[UNIT_COLUMN].unique())
