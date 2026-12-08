import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Iterator
import pickle
import os
from pathlib import Path


class RealTimeIDSDetector:
    """Real-time intrusion detection system."""
    
    def __init__(self, model_path: str, preprocessor_path: str, 
                 feature_extractor_path: str):
        """
        Initialize real-time detector.
        
        Args:
            model_path: Path to saved model
            preprocessor_path: Path to saved preprocessor
            feature_extractor_path: Path to saved feature extractor
        """
        self.model = self._load_model(model_path)
        self.preprocessor = self._load_preprocessor(preprocessor_path)
        self.feature_extractor = self._load_feature_extractor(feature_extractor_path)
        self.feature_cols = None
        self.buffer = []
        self.timestamp_col = None
    
    def _load_model(self, model_path: str):
        """Load trained model."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
            if isinstance(model_data, dict):
                return model_data.get('model') or model_data
            return model_data
    
    def _load_preprocessor(self, preprocessor_path: str):
        """Load preprocessor."""
        if not os.path.exists(preprocessor_path):
            print(f"Warning: Preprocessor not found: {preprocessor_path}")
            return None
        
        with open(preprocessor_path, 'rb') as f:
            return pickle.load(f)
    
    def _load_feature_extractor(self, feature_extractor_path: str):
        """Load feature extractor."""
        if not os.path.exists(feature_extractor_path):
            print(f"Warning: Feature extractor not found: {feature_extractor_path}")
            return None
        
        with open(feature_extractor_path, 'rb') as f:
            return pickle.load(f)
    
    def process_record(self, record: Dict) -> Dict:
        """
        Process a single record and return prediction.
        
        Args:
            record: Dictionary containing record data
            
        Returns:
            Dictionary with timestamp, features, predicted_label, confidence
        """
        # Convert to DataFrame for processing
        df = pd.DataFrame([record])
        
        # Extract timestamp
        timestamp = record.get('timestamp', pd.Timestamp.now())
        
        # Preprocess
        if self.preprocessor:
            df = self.preprocessor.preprocess(df, fit=False)
        
        # Extract features
        if self.feature_extractor:
            df = self.feature_extractor.extract_all_features(df)
            feature_cols = [c for c in df.columns if c.startswith('feature_')]
        else:
            # Use all numeric columns as features
            feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            feature_cols = [c for c in feature_cols if 'label' not in c.lower()]
        
        if not feature_cols:
            return {
                'timestamp': timestamp,
                'features': {},
                'predicted_label': 0,
                'confidence': 0.0
            }
        
        # Store feature columns for consistency
        if self.feature_cols is None:
            self.feature_cols = feature_cols
        
        # Ensure all feature columns exist
        for col in self.feature_cols:
            if col not in df.columns:
                df[col] = 0
        
        # Extract feature vector
        X = df[self.feature_cols].values
        
        # Predict
        try:
            if hasattr(self.model, 'predict'):
                prediction = self.model.predict(X)[0]
            else:
                prediction = 0
            
            # Get confidence/probability
            if hasattr(self.model, 'predict_proba'):
                proba = self.model.predict_proba(X)[0]
                confidence = float(max(proba))
            else:
                confidence = 1.0 if prediction == 1 else 0.0
        except Exception as e:
            print(f"Prediction error: {e}")
            prediction = 0
            confidence = 0.0
        
        # Create feature dictionary
        features_dict = {col: float(df[col].iloc[0]) for col in self.feature_cols}
        
        return {
            'timestamp': timestamp,
            'features': features_dict,
            'predicted_label': int(prediction),
            'confidence': float(confidence)
        }
    
    def stream_predict(self, records: Iterator[Dict]) -> Iterator[Dict]:
        """
        Stream predictions for a sequence of records.
        
        Args:
            records: Iterator of record dictionaries
            
        Yields:
            Prediction dictionaries
        """
        for record in records:
            yield self.process_record(record)
    
    def process_batch(self, records: List[Dict]) -> List[Dict]:
        """
        Process a batch of records.
        
        Args:
            records: List of record dictionaries
            
        Returns:
            List of prediction dictionaries
        """
        return list(self.stream_predict(records))
    
    def replay_from_csv(self, csv_path: str, timestamp_col: str = 'timestamp',
                       chunk_size: int = 1000) -> Iterator[Dict]:
        """
        Replay records from CSV in timestamp order.
        
        Args:
            csv_path: Path to CSV file
            timestamp_col: Name of timestamp column
            chunk_size: Number of records to process at a time
            
        Yields:
            Prediction dictionaries
        """
        df = pd.read_csv(csv_path)
        
        # Sort by timestamp
        if timestamp_col in df.columns:
            df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors='coerce')
            df = df.sort_values(by=timestamp_col)
        
        # Process in chunks
        for i in range(0, len(df), chunk_size):
            chunk = df.iloc[i:i + chunk_size]
            for _, row in chunk.iterrows():
                record = row.to_dict()
                yield self.process_record(record)

