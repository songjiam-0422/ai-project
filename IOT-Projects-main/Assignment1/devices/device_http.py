# device_http.py
import requests
import time
import threading
import os

class HTTPDevice(threading.Thread):
    def __init__(self, device_id, sensor_type, interval, endpoint, dataset_path):
        super().__init__()
        self.device_id = device_id
        self.sensor_type = sensor_type
        self.interval = interval
        self.endpoint = endpoint
        self.dataset_path = dataset_path
        self.running = True
        self.values = self.load_dataset()
        self.index = 0

    def load_dataset(self):
        if not os.path.exists(self.dataset_path):
            print(f"[HTTPDevice] Dataset file not found: {self.dataset_path}")
            return []
        values = []
        with open(self.dataset_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                # format: label index:value index:value ...
                # extract the first feature value after the label
                parts = line.split()
                if len(parts) > 1:
                    # skip label (first part the feature/number?), get first feature:value pair
                    first_feature = parts[1].split(':')
                    if len(first_feature) == 2:
                        try:
                            values.append(float(first_feature[1]))
                        except ValueError:
                            continue
        return values

    def get_next_value(self):
        if not self.values:
            return None
        val = self.values[self.index % len(self.values)]
        self.index += 1
        return val

    def run(self):
        while self.running:
            value = self.get_next_value()
            if value is None:
                time.sleep(self.interval)
                continue
            payload = {
                'device_id': self.device_id,
                'timestamp': time.time(),
                'sensor': self.sensor_type,
                'value': value,
                'send_time': time.time()
            }
            try:
                requests.post(self.endpoint, json=payload, timeout=2)
            except Exception as e:
                print(f'HTTP device {self.device_id} error: {e}')
            time.sleep(self.interval)

    def stop(self):
        self.running = False
