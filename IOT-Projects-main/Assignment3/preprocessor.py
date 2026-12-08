import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
from sklearn.preprocessing import StandardScaler, LabelEncoder
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class MQTTPreprocessor:
    
    ATTACK_TYPES = {
        'benign': 0,
        'DoS': 1,
        'SlowITe': 2,
        'Malformed': 3,
        'BruteForce': 4,
        'PublishFlood': 5
    }
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.timestamp_col = None
        self.numeric_cols = None
        self.categorical_cols = None
        
    def normalize_timestamps(self, df: pd.DataFrame, timestamp_col: str = 'timestamp') -> pd.DataFrame:
        """
        Normalize timestamps to datetime and sort.
        
        Args:
            df: Input DataFrame
            timestamp_col: Name of timestamp column
            
        Returns:
            DataFrame with normalized timestamps
        """
        df = df.copy()
        
        # Try to find timestamp column if not specified
        if timestamp_col not in df.columns:
            possible_cols = [col for col in df.columns if 'time' in col.lower() or 'ts' in col.lower()]
            if possible_cols:
                timestamp_col = possible_cols[0]
                print(f"Using timestamp column: {timestamp_col}")
            else:
                # Create dummy timestamp if none exists
                df[timestamp_col] = pd.date_range(start='2024-01-01', periods=len(df), freq='1S')
                return df
        
        self.timestamp_col = timestamp_col
        
        # Convert to datetime
        try:
            df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors='coerce')
        except:
            # If conversion fails, try Unix timestamp
            try:
                df[timestamp_col] = pd.to_datetime(df[timestamp_col], unit='s', errors='coerce')
            except:
                df[timestamp_col] = pd.date_range(start='2024-01-01', periods=len(df), freq='1S')
        
        # Sort by timestamp
        df = df.sort_values(by=timestamp_col).reset_index(drop=True)
        
        return df
    
    def map_labels(self, df: pd.DataFrame, label_col: str = 'label') -> pd.DataFrame:
        """
        Map labels to binary and multiclass formats.
        
        Args:
            df: Input DataFrame
            label_col: Name of label column
            
        Returns:
            DataFrame with binary_label and multiclass_label columns
        """
        df = df.copy()
        
        # Try to find label column
        if label_col not in df.columns:
            possible_cols = [col for col in df.columns if 'label' in col.lower() or 'attack' in col.lower() or 'type' in col.lower() or col.lower() == 'target']
            if possible_cols:
                label_col = possible_cols[0]
            else:
                # Create dummy benign labels if none exists
                df['label'] = 'benign'
                df['binary_label'] = 0
                df['multiclass_label'] = 0
                return df
        
        # Handle numeric target labels (0-5 encoding)
        if pd.api.types.is_numeric_dtype(df[label_col]):
            # If numeric, assume it's already encoded (0=benign, 1-5=attacks)
            df['binary_label'] = (df[label_col] != 0).astype(int)
            df['multiclass_label'] = df[label_col].astype(int)
            return df
        
        # Normalize label values
        df[label_col] = df[label_col].astype(str).str.strip().str.lower()
        
        # Map to binary (0=legitimate/benign, 1=attack)
        def map_binary(label):
            label_str = str(label).lower().strip()
            benign_keywords = ['legitimate', 'benign', 'normal', '0']
            return 0 if any(kw in label_str for kw in benign_keywords) or label_str == '0' else 1
        
        df['binary_label'] = df[label_col].apply(map_binary)
        
        # Map to multiclass: legitimate=0, dos=1, slowite=2, malformed=3, bruteforce=4, flood=5
        def map_multiclass(label):
            label_str = str(label).lower().strip()
            if 'legitimate' in label_str or 'benign' in label_str or 'normal' in label_str or label_str == '0':
                return 0
            elif 'dos' in label_str and 'slow' not in label_str:
                return 1
            elif 'slowite' in label_str or 'slow' in label_str:
                return 2
            elif 'malformed' in label_str or 'malform' in label_str:
                return 3
            elif 'bruteforce' in label_str or 'brute' in label_str:
                return 4
            elif 'flood' in label_str or 'publish' in label_str:
                return 5
            else:
                return 1
        
        df['multiclass_label'] = df[label_col].apply(map_multiclass)
        
        return df
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: str = 'forward_fill') -> pd.DataFrame:
        """
        Handle missing and invalid values.
        
        Args:
            df: Input DataFrame
            strategy: 'forward_fill', 'backward_fill', 'mean', 'median', 'drop'
            
        Returns:
            Cleaned DataFrame
        """
        df = df.copy()
        
        # Identify numeric and categorical columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        # Remove label columns from processing
        numeric_cols = [c for c in numeric_cols if 'label' not in c.lower()]
        categorical_cols = [c for c in categorical_cols if 'label' not in c.lower() and 'timestamp' not in c.lower()]
        
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        
        # Handle numeric columns
        for col in numeric_cols:
            if strategy == 'forward_fill':
                df[col] = df[col].ffill().bfill().fillna(0)
            elif strategy == 'backward_fill':
                df[col] = df[col].bfill().ffill().fillna(0)
            elif strategy == 'mean':
                df[col] = df[col].fillna(df[col].mean()).fillna(0)
            elif strategy == 'median':
                df[col] = df[col].fillna(df[col].median()).fillna(0)
            elif strategy == 'drop':
                df = df.dropna(subset=[col])
            else:
                df[col] = df[col].fillna(0)
        
        # Handle categorical columns
        for col in categorical_cols:
            df[col] = df[col].fillna('unknown')
        
        return df
    
    def encode_categorical(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Encode categorical variables.
        
        Args:
            df: Input DataFrame
            fit: Whether to fit encoders (True for training, False for inference)
            
        Returns:
            DataFrame with encoded categorical columns
        """
        df = df.copy()
        
        if self.categorical_cols is None:
            self.categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
            self.categorical_cols = [c for c in self.categorical_cols if 'label' not in c.lower() and 'timestamp' not in c.lower()]
        
        for col in self.categorical_cols:
            if col not in df.columns:
                continue
                
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                if col in self.label_encoders:
                    le = self.label_encoders[col]
                    # Handle unseen values
                    known_values = set(le.classes_)
                    df[col] = df[col].astype(str).apply(
                        lambda x: le.transform([x])[0] if x in known_values else -1
                    )
                else:
                    # If encoder not fitted, use simple hash
                    df[col] = df[col].astype(str).apply(hash) % 1000
        
        return df
    
    def normalize_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Normalize/standardize numeric features.
        
        Args:
            df: Input DataFrame
            fit: Whether to fit scaler (True for training, False for inference)
            
        Returns:
            DataFrame with normalized features
        """
        df = df.copy()
        
        if self.numeric_cols is None:
            self.numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            self.numeric_cols = [c for c in self.numeric_cols if 'label' not in c.lower() and 'target' not in c.lower()]
        
        if not self.numeric_cols:
            return df
        
        if fit:
            numeric_data = df[self.numeric_cols]
            scaled_data = self.scaler.fit_transform(numeric_data)
            df[self.numeric_cols] = scaled_data
        else:
            # For inference, ensure we have exact same columns as training
            # Handle missing columns by adding them with 0
            missing_cols = [col for col in self.numeric_cols if col not in df.columns]
            
            # Add missing columns with default value 0
            for col in missing_cols:
                df[col] = 0
            
            # Verify we have the expected number of columns from training
            expected_features = getattr(self.scaler, 'n_features_in_', len(self.numeric_cols))
            
            # Select only the columns that were used during training, in the same order
            # Use .loc to ensure we get exactly the columns we want
            numeric_data = df.loc[:, self.numeric_cols].values
            
            # Double-check we have the right number of features
            if numeric_data.shape[1] != expected_features:
                # If mismatch, try to align columns exactly
                if len(self.numeric_cols) != expected_features:
                    # Scaler was trained on different columns - use only first N
                    numeric_data = numeric_data[:, :expected_features]
                else:
                    # We have the right number of column names, but shape is wrong
                    # This shouldn't happen, but handle it
                    numeric_data = numeric_data.reshape(-1, expected_features)
            
            try:
                scaled_data = self.scaler.transform(numeric_data)
            except ValueError as e:
                if "feature" in str(e).lower() and ("expected" in str(e).lower() or "has" in str(e).lower()):
                    # Feature count mismatch - provide detailed error
                    raise ValueError(
                        f"Feature mismatch: Scaler expects {expected_features} features, "
                        f"but got {numeric_data.shape[1]}. Training columns ({len(self.numeric_cols)}): {self.numeric_cols}, "
                        f"Available columns in df: {list(df.columns)}"
                    ) from e
                else:
                    raise
            
            # Update the dataframe with scaled values
            for i, col in enumerate(self.numeric_cols[:scaled_data.shape[1]]):
                df[col] = scaled_data[:, i]
        
        return df
    
    def time_aware_split(self, df: pd.DataFrame, train_ratio: float = 0.6, 
                        val_ratio: float = 0.2, test_ratio: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data with stratification to maintain label distribution.
        
        Args:
            df: Input DataFrame
            train_ratio: Proportion for training
            val_ratio: Proportion for validation
            test_ratio: Proportion for testing
            
        Returns:
            (train_df, val_df, test_df)
        """
        from sklearn.model_selection import train_test_split
        
        # Use stratified split to maintain class balance
        # First split into train (60%) and temp (40%)
        if 'binary_label' in df.columns:
            stratify_col = df['binary_label']
        elif 'multiclass_label' in df.columns:
            stratify_col = df['multiclass_label']
        else:
            stratify_col = None
        
        train_df, temp_df = train_test_split(
            df, 
            test_size=(val_ratio + test_ratio),
            train_size=train_ratio,
            random_state=42,
            stratify=stratify_col
        )
        
        # Then split temp into val (20%) and test (20%)
        if stratify_col is not None:
            stratify_col = temp_df['binary_label'] if 'binary_label' in temp_df.columns else temp_df['multiclass_label']
        
        val_df, test_df = train_test_split(
            temp_df,
            test_size=test_ratio / (val_ratio + test_ratio),
            random_state=42,
            stratify=stratify_col
        )
        
        return train_df, val_df, test_df
    
    def preprocess(self, df: pd.DataFrame, fit: bool = True, 
                   timestamp_col: str = 'timestamp', label_col: str = 'label') -> pd.DataFrame:
        """
        Complete preprocessing pipeline.
        
        Args:
            df: Input DataFrame
            fit: Whether to fit transformers
            timestamp_col: Name of timestamp column
            label_col: Name of label column
            
        Returns:
            Preprocessed DataFrame
        """
        # Normalize timestamps
        df = self.normalize_timestamps(df, timestamp_col)
        
        # Map labels
        df = self.map_labels(df, label_col)
        
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Encode categorical
        df = self.encode_categorical(df, fit=fit)
        
        # Normalize features
        df = self.normalize_features(df, fit=fit)
        
        return df

