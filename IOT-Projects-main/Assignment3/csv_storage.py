import pandas as pd
import csv
import os
from typing import Dict, List
from threading import Lock


class CSVStorage:
    
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.lock = Lock()
        self.headers_written = False
    
    def save(self, record: Dict):
        with self.lock:
            file_exists = os.path.exists(self.filepath)
            
            with open(self.filepath, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=record.keys())
                
                if not file_exists or not self.headers_written:
                    writer.writeheader()
                    self.headers_written = True
                
                writer.writerow(record)
    
    def save_batch(self, records: List[Dict]):
        if not records:
            return
        
        with self.lock:
            file_exists = os.path.exists(self.filepath)
            
            with open(self.filepath, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=records[0].keys())
                
                if not file_exists or not self.headers_written:
                    writer.writeheader()
                    self.headers_written = True
                
                writer.writerows(records)

