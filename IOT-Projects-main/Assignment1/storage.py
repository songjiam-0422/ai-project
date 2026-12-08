# storage.py
import csv
import sqlite3
import threading

CSV_FIELDS = ['device_id', 'timestamp', 'protocol', 'sensor', 'value', 'latency_ms']

class CSVStorage:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        try:
            with open(self.path, 'x', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                writer.writeheader()
        except FileExistsError:
            pass

    def save(self, record: dict):
        with self.lock:
            with open(self.path, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                writer.writerow(record)

