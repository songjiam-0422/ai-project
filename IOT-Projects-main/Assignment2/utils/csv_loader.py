# utils/csv_loader.py
import pandas as pd
from typing import Optional, Dict

NORMAL_MAP = {
    'Timestamp': 'timestamp',
    'Vibration (mm/s)': 'vibration',
    'Temperature (°C)': 'temperature',
    'Pressure (bar)': 'pressure',
    'RMS Vibration': 'rms_vibration',
    'Mean Temp': 'mean_temp',
    'Fault Label': 'fault_label'
}

class CSVSensorLoader:
    def __init__(self, path: str):
        self.df_raw = pd.read_csv(path)
        # rename columns to normalized keys if present
        cols = {c: NORMAL_MAP[c] for c in self.df_raw.columns if c in NORMAL_MAP}
        self.df = self.df_raw.rename(columns=cols)
        # ensure the normalized columns exist (may be missing some)
        self.index = 0
        # fill NaNs with empty or 0 as sensible defaults
        self.df = self.df.fillna('')
        # reset index for predictable iteration
        self.df = self.df.reset_index(drop=True)

    def next_row(self) -> Optional[Dict]:
        if self.index >= len(self.df):
            return None
        row = self.df.iloc[self.index].to_dict()
        self.index += 1
        # ensure keys exist
        normalized = {
            'timestamp': row.get('timestamp', ''),
            'vibration': row.get('vibration', ''),
            'temperature': row.get('temperature', ''),
            'pressure': row.get('pressure', ''),
            'rms_vibration': row.get('rms_vibration', ''),
            'mean_temp': row.get('mean_temp', ''),
            'fault_label': row.get('fault_label', '')
        }
        return normalized

    def reset(self):
        self.index = 0
