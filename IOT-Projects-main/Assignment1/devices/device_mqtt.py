# device_mqtt.py
import paho.mqtt.client as mqtt
import json
import time
import threading
import os

class MQTTDevice(threading.Thread):
    def __init__(self, device_id, sensor_type, interval, broker='localhost', port=1883, dataset_path=None):
        super().__init__()
        self.device_id = device_id
        self.sensor_type = sensor_type
        self.interval = interval
        self.broker = broker
        self.port = port
        self.client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION1)
        self.running = True
        self.dataset_path = dataset_path
        self.values = self.load_dataset()
        self.index = 0

    def load_dataset(self):
        if not self.dataset_path or not os.path.exists(self.dataset_path):
            print(f"[MQTTDevice] Dataset file not found: {self.dataset_path}")
            return []
        values = []
        with open(self.dataset_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                # Parse libsvm sparse format: label index:value index:value ...
                # Extract the first feature value after the label
                parts = line.split()
                if len(parts) > 1:
                    # Skip label (first part), get first feature:value pair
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
        # Retry connection with exponential backoff
        max_retries = 10
        retry_delay = 1
        connected = False
        
        for attempt in range(max_retries):
            try:
                self.client.connect(self.broker, self.port, 60)
                self.client.loop_start()
                connected = True
                break
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"[MQTTDevice {self.device_id}] Connection attempt {attempt + 1} failed: {e}. Retrying in {retry_delay}s...")
                    time.sleep(retry_delay)
                    retry_delay = min(retry_delay * 2, 10)  # Exponential backoff, max 10s
                else:
                    print(f"[MQTTDevice {self.device_id}] Failed to connect after {max_retries} attempts. Exiting.")
                    return
        
        if not connected:
            return
            
        topic = f"sensors/{self.device_id}/{self.sensor_type}"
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
                self.client.publish(topic, json.dumps(payload))
            except Exception as e:
                print(f"[MQTTDevice {self.device_id}] Publish error: {e}")
            time.sleep(self.interval)

    def stop(self):
        self.running = False
        self.client.loop_stop()
