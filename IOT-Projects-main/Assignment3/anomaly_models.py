import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from typing import Dict, Tuple, Optional
from base_model import BaseIDSModel


class IsolationForestIDS(BaseIDSModel):
    
    def __init__(self, contamination: float = 0.1, n_estimators: int = 100, 
                 random_state: int = 42, **kwargs):
        super().__init__("IsolationForest")
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
            **kwargs
        )
        self.scaler = StandardScaler()
    
    def train(self, X_train, y_train=None, X_val=None, y_val=None, **kwargs):
        X_train_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_train_scaled)
        self.is_fitted = True
    
    def predict(self, X):
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        return (predictions == -1).astype(int)
    
    def predict_proba(self, X):
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")
        X_scaled = self.scaler.transform(X)
        scores = self.model.score_samples(X_scaled)
        scores_normalized = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
        anomaly_proba = 1 - scores_normalized
        return np.column_stack([1 - anomaly_proba, anomaly_proba])
