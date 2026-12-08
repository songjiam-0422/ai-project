import pandas as pd
import json
import os
from typing import Dict, Tuple, Optional
from pathlib import Path


class MQTTDataLoader:
    
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "Raw_RealTime_Data"
        self.preprocessed_dir = self.data_dir / "Preprocessed_Data"
        self.metadata_path = self.data_dir / "metadata.json"
        self.metadata = None
        
    def load_metadata(self) -> Dict:
        if self.metadata_path.exists():
            with open(self.metadata_path, 'r') as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {}
        return self.metadata
    
    def load_raw_data(self, file_pattern: str = "*.csv") -> pd.DataFrame:
        if not self.raw_dir.exists():
            raise FileNotFoundError(f"Raw data directory not found: {self.raw_dir}")
        
        csv_files = list(self.raw_dir.glob(file_pattern))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {self.raw_dir}")
        
        dfs = []
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file, low_memory=False)
                df['source_file'] = csv_file.name
                dfs.append(df)
            except Exception as e:
                print(f"Warning: Could not load {csv_file}: {e}")
        
        if not dfs:
            raise ValueError("No valid CSV files could be loaded")
        
        combined_df = pd.concat(dfs, ignore_index=True)
        return combined_df
    
    def load_preprocessed_data(self, file_pattern: str = "*.csv") -> pd.DataFrame:
        if not self.preprocessed_dir.exists():
            raise FileNotFoundError(f"Preprocessed data directory not found: {self.preprocessed_dir}")
        
        csv_files = list(self.preprocessed_dir.glob(file_pattern))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {self.preprocessed_dir}")
        
        dfs = []
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file, low_memory=False)
                df['source_file'] = csv_file.name
                dfs.append(df)
            except Exception as e:
                print(f"Warning: Could not load {csv_file}: {e}")
        
        if not dfs:
            raise ValueError("No valid CSV files could be loaded")
        
        combined_df = pd.concat(dfs, ignore_index=True)
        return combined_df
    
    def get_available_files(self) -> Dict[str, list]:
        raw_files = list(self.raw_dir.glob("*.csv")) if self.raw_dir.exists() else []
        preprocessed_files = list(self.preprocessed_dir.glob("*.csv")) if self.preprocessed_dir.exists() else []
        
        return {
            'raw': [f.name for f in raw_files],
            'preprocessed': [f.name for f in preprocessed_files]
        }

