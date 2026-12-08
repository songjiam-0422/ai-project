"""
Model definitions for RUL prediction
Includes LSTM, Temporal CNN, and XGBoost
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from xgboost import XGBRegressor
from config import LSTM_UNITS, DROPOUT_RATE, LEARNING_RATE

# Configure TensorFlow to use MPS if available (Apple Silicon)
# This is done at module import to ensure MPS is available for all models
try:
    import os
    if hasattr(os, 'uname') and os.uname().sysname == 'Darwin':
        # macOS detected - try to use MPS
        # On TensorFlow 2.5+, MPS devices appear as 'GPU' devices
        gpu_devices = tf.config.list_physical_devices('GPU')
        if gpu_devices:
            try:
                # Enable memory growth for MPS devices
                for device in gpu_devices:
                    tf.config.experimental.set_memory_growth(device, True)
            except:
                pass  # Some TensorFlow versions handle this differently
except:
    pass  # Continue if MPS configuration fails


class LSTMRULModel:
    """LSTM-based RUL prediction model"""
    
    def __init__(self, input_shape, units=LSTM_UNITS, dropout_rate=DROPOUT_RATE, learning_rate=LEARNING_RATE):
        self.input_shape = input_shape
        self.units = units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.model = None
        self._build_model()
    
    def _build_model(self):
        """Build LSTM model architecture"""
        inputs = keras.Input(shape=self.input_shape)
        
        x = inputs
        # Multiple LSTM layers
        for i, units in enumerate(self.units):
            return_sequences = (i < len(self.units) - 1)  # Last layer doesn't return sequences
            x = layers.LSTM(units, return_sequences=return_sequences)(x)
            x = layers.Dropout(self.dropout_rate)(x)
        
        # Dense output layer for RUL prediction
        outputs = layers.Dense(1, activation='linear')(x)
        
        self.model = keras.Model(inputs=inputs, outputs=outputs)
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae', 'mse']
        )
    
    def get_model(self):
        """Get the compiled model"""
        return self.model
    
    def get_weights(self):
        """Get model weights for federated learning"""
        return self.model.get_weights()
    
    def set_weights(self, weights):
        """Set model weights for federated learning"""
        self.model.set_weights(weights)


class TemporalCNNModel:
    """Temporal Convolutional Neural Network for RUL prediction"""
    
    def __init__(self, input_shape, filters=[64, 32], kernel_size=3, dropout_rate=DROPOUT_RATE, learning_rate=LEARNING_RATE):
        self.input_shape = input_shape
        self.filters = filters
        self.kernel_size = kernel_size
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.model = None
        self._build_model()
    
    def _build_model(self):
        """Build Temporal CNN model architecture"""
        inputs = keras.Input(shape=self.input_shape)
        
        x = inputs
        # Temporal convolution layers
        for filters in self.filters:
            x = layers.Conv1D(filters, self.kernel_size, padding='same', activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(self.dropout_rate)(x)
        
        # Global pooling
        x = layers.GlobalAveragePooling1D()(x)
        
        # Dense layers
        x = layers.Dense(32, activation='relu')(x)
        x = layers.Dropout(self.dropout_rate)(x)
        
        # Output layer
        outputs = layers.Dense(1, activation='linear')(x)
        
        self.model = keras.Model(inputs=inputs, outputs=outputs)
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae', 'mse']
        )
    
    def get_model(self):
        """Get the compiled model"""
        return self.model
    
    def get_weights(self):
        """Get model weights for federated learning"""
        return self.model.get_weights()
    
    def set_weights(self, weights):
        """Set model weights for federated learning"""
        self.model.set_weights(weights)


class XGBoostRULModel:
    """XGBoost regressor for RUL prediction"""
    
    def __init__(self, n_estimators=100, max_depth=6, learning_rate=0.1):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.model = None
        self._build_model()
    
    def _build_model(self):
        """Build XGBoost model"""
        self.model = XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=42,
            n_jobs=-1
        )
    
    def reshape_for_xgboost(self, X):
        """Reshape 3D time series data to 2D for XGBoost"""
        # Flatten time series windows: (samples, timesteps, features) -> (samples, timesteps*features)
        n_samples, timesteps, n_features = X.shape
        return X.reshape(n_samples, timesteps * n_features)
    
    def fit(self, X, y):
        """Train the model"""
        X_reshaped = self.reshape_for_xgboost(X)
        self.model.fit(X_reshaped, y)
    
    def predict(self, X):
        """Make predictions"""
        X_reshaped = self.reshape_for_xgboost(X)
        return self.model.predict(X_reshaped)
    
    def get_model(self):
        """Get the model"""
        return self.model
