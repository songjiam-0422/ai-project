import numpy as np
import pandas as pd
from typing import Dict, Tuple
from enum import Enum


class FaultType(Enum):
    RANDOM_CORRUPTION = "random_corruption"
    PAYLOAD_LOSS = "payload_loss"
    TIMESTAMP_JITTER = "timestamp_jitter"
    OOD_BENIGN = "ood_benign"


class FaultInjector:
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        np.random.seed(random_state)
    
    def inject_random_corruption(self, df: pd.DataFrame, fault_rate: float = 0.1, 
                                 feature_cols: list = None) -> pd.DataFrame:
        """
        Add Gaussian noise to numeric features.
        
        Args:
            df: Input DataFrame
            fault_rate: Proportion of samples to corrupt (0.0 to 1.0)
            feature_cols: List of feature columns to corrupt (None = all numeric)
            
        Returns:
            DataFrame with corrupted features
        """
        df = df.copy()
        
        if feature_cols is None:
            feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            # Exclude label columns
            feature_cols = [c for c in feature_cols if 'label' not in c.lower()]
        
        n_corrupt = int(len(df) * fault_rate)
        corrupt_indices = np.random.choice(len(df), size=n_corrupt, replace=False)
        
        for col in feature_cols:
            if col not in df.columns:
                continue
            
            # Get statistics for noise scaling
            mean_val = df[col].mean()
            std_val = df[col].std()
            
            if std_val > 0:
                # Add Gaussian noise proportional to feature std
                noise = np.random.normal(0, std_val * 0.5, size=n_corrupt)
                df.loc[corrupt_indices, col] = df.loc[corrupt_indices, col] + noise
        
        return df
    
    def inject_payload_loss(self, df: pd.DataFrame, fault_rate: float = 0.1) -> pd.DataFrame:
        """
        Zero-out payload_len or drop selected features.
        
        Args:
            df: Input DataFrame
            fault_rate: Proportion of samples to corrupt
            
        Returns:
            DataFrame with payload loss
        """
        df = df.copy()
        
        # Find payload-related columns
        payload_cols = [c for c in df.columns if 'payload' in c.lower() or 'len' in c.lower()]
        
        if not payload_cols:
            # If no payload columns, corrupt frame length
            payload_cols = [c for c in df.columns if 'frame' in c.lower() or 'length' in c.lower()]
        
        if not payload_cols:
            # Fallback: corrupt first numeric column
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            payload_cols = [numeric_cols[0]] if numeric_cols else []
        
        n_corrupt = int(len(df) * fault_rate)
        corrupt_indices = np.random.choice(len(df), size=n_corrupt, replace=False)
        
        for col in payload_cols:
            if col in df.columns:
                df.loc[corrupt_indices, col] = 0
        
        return df
    
    def inject_timestamp_jitter(self, df: pd.DataFrame, fault_rate: float = 0.1, 
                               timestamp_col: str = 'timestamp',
                               jitter_range: Tuple[float, float] = (-5.0, 5.0)) -> pd.DataFrame:
        """
        Add random delays to timestamps.
        
        Args:
            df: Input DataFrame
            fault_rate: Proportion of samples to corrupt
            timestamp_col: Name of timestamp column
            jitter_range: (min, max) jitter in seconds
            
        Returns:
            DataFrame with timestamp jitter
        """
        df = df.copy()
        
        if timestamp_col not in df.columns:
            return df
        
        n_corrupt = int(len(df) * fault_rate)
        corrupt_indices = np.random.choice(len(df), size=n_corrupt, replace=False)
        
        # Convert to numeric if datetime
        if pd.api.types.is_datetime64_any_dtype(df[timestamp_col]):
            df['_timestamp_numeric'] = (df[timestamp_col] - df[timestamp_col].min()).dt.total_seconds()
        else:
            df['_timestamp_numeric'] = pd.to_numeric(df[timestamp_col], errors='coerce')
            df['_timestamp_numeric'] = df['_timestamp_numeric'] - df['_timestamp_numeric'].min()
        
        # Add jitter
        jitter = np.random.uniform(jitter_range[0], jitter_range[1], size=n_corrupt)
        df.loc[corrupt_indices, '_timestamp_numeric'] += jitter
        
        # Convert back to original format
        if pd.api.types.is_datetime64_any_dtype(df[timestamp_col]):
            base_time = df[timestamp_col].min()
            df.loc[corrupt_indices, timestamp_col] = base_time + pd.to_timedelta(
                df.loc[corrupt_indices, '_timestamp_numeric'], unit='s'
            )
        else:
            base_time = pd.to_numeric(df[timestamp_col], errors='coerce').min()
            df.loc[corrupt_indices, timestamp_col] = base_time + df.loc[corrupt_indices, '_timestamp_numeric']
        
        df = df.drop(columns=['_timestamp_numeric'])
        
        return df
    
    def inject_ood_benign(self, df: pd.DataFrame, fault_rate: float = 0.1) -> pd.DataFrame:
        """
        Generate synthetic benign samples to simulate new device behavior.
        
        Args:
            df: Input DataFrame
            fault_rate: Proportion of samples to replace with OOD benign
            
        Returns:
            DataFrame with OOD benign samples
        """
        df = df.copy()
        
        # Find benign samples
        label_cols = [c for c in df.columns if 'label' in c.lower()]
        if not label_cols:
            return df
        
        binary_label_col = next((c for c in label_cols if 'binary' in c.lower()), label_cols[0])
        
        benign_mask = df[binary_label_col] == 0
        benign_df = df[benign_mask].copy()
        
        if len(benign_df) == 0:
            return df
        
        # Get numeric feature columns
        numeric_cols = benign_df.select_dtypes(include=[np.number]).columns.tolist()
        numeric_cols = [c for c in numeric_cols if 'label' not in c.lower()]
        
        n_ood = int(len(df) * fault_rate)
        ood_indices = np.random.choice(len(df), size=n_ood, replace=False)
        
        # Generate synthetic benign samples by sampling from benign distribution
        # and adding slight variations
        for idx in ood_indices:
            # Sample a random benign sample
            sample_idx = np.random.choice(len(benign_df))
            sample = benign_df.iloc[sample_idx].copy()
            
            # Add small random variations to numeric features
            for col in numeric_cols:
                if col in sample.index:
                    mean_val = benign_df[col].mean()
                    std_val = benign_df[col].std()
                    if std_val > 0:
                        # Add variation within 2 standard deviations
                        variation = np.random.normal(0, std_val * 0.3)
                        sample[col] = mean_val + variation
            
            # Update the row
            for col in df.columns:
                if col in sample.index:
                    df.loc[idx, col] = sample[col]
        
        return df
    
    def inject_faults(self, df: pd.DataFrame, fault_type: FaultType, 
                     fault_rate: float = 0.1, **kwargs) -> pd.DataFrame:
        """
        Inject faults of specified type.
        
        Args:
            df: Input DataFrame
            fault_type: Type of fault to inject
            fault_rate: Proportion of samples to corrupt
            **kwargs: Additional arguments for specific fault types
            
        Returns:
            DataFrame with injected faults
        """
        if fault_type == FaultType.RANDOM_CORRUPTION:
            return self.inject_random_corruption(df, fault_rate, **kwargs)
        elif fault_type == FaultType.PAYLOAD_LOSS:
            return self.inject_payload_loss(df, fault_rate)
        elif fault_type == FaultType.TIMESTAMP_JITTER:
            return self.inject_timestamp_jitter(df, fault_rate, **kwargs)
        elif fault_type == FaultType.OOD_BENIGN:
            return self.inject_ood_benign(df, fault_rate)
        else:
            raise ValueError(f"Unknown fault type: {fault_type}")

