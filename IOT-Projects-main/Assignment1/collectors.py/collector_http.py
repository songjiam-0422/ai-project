# collector_http.py
from flask import Flask, request, jsonify
import time
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from storage import CSVStorage
from config import config

class HTTPCollector:
    def __init__(self, port, csv_path):
        self.port = port
        self.csv_path = csv_path
        self.app = Flask(__name__)
        self.csv_store = CSVStorage(csv_path)
        self.setup_routes()

    def setup_routes(self):
        @self.app.route('/ingest', methods=['POST'])
        def ingest():
            recv_time = time.time()
            payload = request.get_json(force=True)
            send_time = float(payload.get('send_time', recv_time))
            latency_ms = (recv_time - send_time) * 1000.0

            record = {
                'device_id': payload.get('device_id'),
                'timestamp': payload.get('timestamp'),
                'protocol': 'HTTP',
                'sensor': payload.get('sensor'),
                'value': payload.get('value'),
                'latency_ms': latency_ms
            }

            self.csv_store.save(record)
            return jsonify({'status': 'ok', 'latency_ms': latency_ms}), 200

        @self.app.route('/', methods=['GET'])
        def index():
            return jsonify({'status': 'running', 'endpoint': '/ingest'})

    def start(self):
        print(f'Flask HTTP collector running on port {self.port}... (saving to {self.csv_path})')
        self.app.run(host='0.0.0.0', port=self.port, debug=False, threaded=True)

if __name__ == '__main__':
    import argparse
    # Allow command-line override for subprocess calls
    default_port = config['collectors']['http']['port']
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=default_port)
    parser.add_argument('--csv', default='iot_data.csv')
    args = parser.parse_args()

    collector = HTTPCollector(args.port, args.csv)
    collector.start()
