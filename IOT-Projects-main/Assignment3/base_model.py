import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Tuple, Optional
import pickle
import os


class BaseIDSModel(ABC):
    
    def __init__(self, name: str):
        self.name = name
        self.model = None
        self.is_fitted = False
        
    @abstractmethod
    def train(self, X_train, y_train, X_val=None, y_val=None, **kwargs):
        pass
    
    @abstractmethod
    def predict(self, X):
        pass
    
    @abstractmethod
    def predict_proba(self, X):
        pass
    
    def save(self, filepath: str):
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'name': self.name,
                'is_fitted': self.is_fitted
            }, f)
    
    def load(self, filepath: str):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.name = data['name']
            self.is_fitted = data['is_fitted']

