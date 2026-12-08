# collector_mqtt.py
import argparse
import paho.mqtt.client as mqtt
import json
import time
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from storage import CSVStorage
from config import config

TOPIC = 'sensors/#'

class MQTTCollector:
    def __init__(self, broker, port, csv_path):
        self.client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION1)
        self.broker = broker
        self.port = port
        self.csv = CSVStorage(csv_path)
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message
        self.connected = False

    def start(self):
        # Retry connection with exponential backoff
        max_retries = 10
        retry_delay = 1
        
        for attempt in range(max_retries):
            try:
                self.client.connect(self.broker, self.port, 60)
                self.client.loop_start()
                self.connected = True
                break
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"[MQTTCollector] Connection attempt {attempt + 1} failed: {e}. Retrying in {retry_delay}s...")
                    time.sleep(retry_delay)
                    retry_delay = min(retry_delay * 2, 10)  # Exponential backoff, max 10s
                else:
                    print(f"[MQTTCollector] Failed to connect to broker {self.broker}:{self.port} after {max_retries} attempts.")
                    self.connected = False
                    return False
        return True

    def on_connect(self, client, userdata, flags, rc):
        print('MQTT connected rc=', rc)
        client.subscribe(TOPIC)

    def on_message(self, client, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode())
            recv_time = time.time()
            send_time = float(payload.get('send_time', recv_time))
            latency_ms = (recv_time - send_time) * 1000.0
            record = {
                'device_id': payload.get('device_id'),
                'timestamp': payload.get('timestamp'),
                'protocol': 'MQTT',
                'sensor': payload.get('sensor'),
                'value': payload.get('value'),
                'latency_ms': latency_ms
            }
            self.csv.save(record)
        except Exception as e:
            print('MQTT on_message error:', e)

if __name__ == '__main__':
    # Allow command-line override for subprocess calls
    default_broker = config['collectors']['mqtt']['broker']
    default_port = config['collectors']['mqtt']['port']
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--broker', default=default_broker)
    parser.add_argument('--port', type=int, default=default_port)
    parser.add_argument('--csv', default='iot_data.csv')
    args = parser.parse_args()

    collector = MQTTCollector(args.broker, args.port, args.csv)
    if collector.start():
        print(f'MQTT collector started -> broker {args.broker}:{args.port}, CSV: {args.csv}')
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print('MQTT collector stopping')
    else:
        print(f'MQTT collector failed to start. Continuing without MQTT...')
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print('MQTT collector stopping')
