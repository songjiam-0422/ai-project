import json
import os

# Default configuration
DEFAULT_CONFIG = {
    "simulation": {
        "dataset_folder": "Dataset",
        "num_devices": 10,
        "message_interval": 2.0,
        "duration": 30,
        "mqtt_fraction": 0.5,
        "csv": "iot_data.csv",
        "summary_csv": "summary.csv",
        "clear_csv_on_start": True
    },
    "collectors": {
        "http": {
            "port": 8080,
            "host": "0.0.0.0"
        },
        "mqtt": {
            "broker": "localhost",
            "port": 1883
        }
    },
    "visualization": {
        "csv": "iot_data.csv",
        "output": "plots.png"
    },
    "devices": {
        "sensor_type": "temperature",
        "http_endpoint": "http://localhost:8080/ingest"
    }
}

# Load config.json if exists, otherwise use defaults
config_path = 'config.json'
if os.path.exists(config_path):
    with open(config_path, 'r') as f:
        config = json.load(f)
else:
    config = DEFAULT_CONFIG
    with open(config_path, 'w') as f:
        json.dump(DEFAULT_CONFIG, f, indent=4)
    print(f"Created default configuration file: {config_path}")
