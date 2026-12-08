import csv
import threading
from typing import Dict

CSV_FIELDS = ['device_id', 'timestamp', 'protocol', 'sensor', 'value', 'latency_ms', 'fault_label']

class CSVStorage:
    def __init__(self, path: str):
        self.path = path
        self.lock = threading.Lock()
        try:
            with open(self.path, 'x', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                writer.writeheader()
        except FileExistsError:
            pass

    def save(self, record: Dict):
        out = {k: record.get(k, '') for k in CSV_FIELDS}
        with self.lock:
            with open(self.path, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                writer.writerow(out)
