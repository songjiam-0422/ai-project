"""
Data preprocessing for RUL prediction
Includes normalization, windowing, and label generation
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from config import (
    WINDOW_SIZE, NORMALIZE, SENSOR_COLUMNS, OPERATIONAL_COLUMNS,
    CYCLE_COLUMN, UNIT_COLUMN
)


class RULPreprocessor:
    """Preprocessor for RUL prediction with time series windowing"""
    
    def __init__(self, window_size=WINDOW_SIZE, normalize=NORMALIZE):
        self.window_size = window_size
        self.normalize = normalize
        self.scaler = StandardScaler() if normalize else None
        self.feature_columns = OPERATIONAL_COLUMNS + SENSOR_COLUMNS
        
    def calculate_rul(self, data):
        """
        Calculate RUL for each cycle in the data
        RUL = max_cycle - current_cycle for each engine
        """
        data = data.copy()
        data['RUL'] = 0
        
        for unit_id in data[UNIT_COLUMN].unique():
            unit_data = data[data[UNIT_COLUMN] == unit_id]
            max_cycle = unit_data[CYCLE_COLUMN].max()
            unit_indices = data[data[UNIT_COLUMN] == unit_id].index
            data.loc[unit_indices, 'RUL'] = max_cycle - unit_data[CYCLE_COLUMN]
        
        return data
    
    def normalize_data(self, data, fit=False):
        """Normalize sensor and operational setting values"""
        if not self.normalize:
            return data
        
        data = data.copy()
        
        if fit:
            self.scaler.fit(data[self.feature_columns])
        
        data[self.feature_columns] = self.scaler.transform(data[self.feature_columns])
        return data
    
    def create_windows(self, data):
        """
        Create time series windows from engine data
        Each window has window_size cycles, label is RUL at the end of window
        """
        windows = []
        labels = []
        engine_ids = []
        
        for unit_id in data[UNIT_COLUMN].unique():
            unit_data = data[data[UNIT_COLUMN] == unit_id].sort_values(CYCLE_COLUMN)
            
            # Skip engines with fewer cycles than window size
            if len(unit_data) < self.window_size:
                continue
            
            # Create windows
            for i in range(len(unit_data) - self.window_size + 1):
                window = unit_data.iloc[i:i + self.window_size]
                window_features = window[self.feature_columns].values
                
                # Label is RUL at the end of the window
                label = window.iloc[-1]['RUL']
                
                windows.append(window_features)
                labels.append(label)
                engine_ids.append(unit_id)
        
        return np.array(windows), np.array(labels), np.array(engine_ids)
    
    def preprocess_train(self, data):
        """Complete preprocessing pipeline for training data"""
        # Calculate RUL
        data = self.calculate_rul(data)
        
        # Normalize
        data = self.normalize_data(data, fit=True)
        
        # Create windows
        X, y, engine_ids = self.create_windows(data)
        
        return X, y, engine_ids
    
    def preprocess_test(self, data):
        """Preprocessing for test data (use fitted scaler)"""
        # Calculate RUL
        data = self.calculate_rul(data)
        
        # Normalize using fitted scaler
        data = self.normalize_data(data, fit=False)
        
        # Create windows
        X, y, engine_ids = self.create_windows(data)
        
        return X, y, engine_ids
    
    def get_feature_names(self):
        """Get list of feature names"""
        return self.feature_columns
