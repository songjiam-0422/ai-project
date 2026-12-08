# run_simulation.py
import subprocess
import sys
import time
import os
import socket
from devices.device_http import HTTPDevice
from devices.device_mqtt import MQTTDevice
import pandas as pd
from config import config

def check_mqtt_broker(broker='localhost', port=1883):
    """Check if MQTT broker is available"""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(2)
        result = sock.connect_ex((broker, port))
        sock.close()
        return result == 0
    except:
        return False

def start_collectors(csv_path, http_port=8080, mqtt_broker='localhost', mqtt_port=1883):
    python = sys.executable
    # Import config in collector scripts and read from there
    http_cmd = [python, 'collectors.py/collector_http.py', '--port', str(http_port), '--csv', csv_path]
    mqtt_cmd = [python, 'collectors.py/collector_mqtt.py', '--broker', mqtt_broker, '--port', str(mqtt_port), '--csv', csv_path]
    p_http = subprocess.Popen(http_cmd)
    p_mqtt = subprocess.Popen(mqtt_cmd)
    return p_http, p_mqtt

def summarize(csv_path, out_path):
    df = pd.read_csv(csv_path)
    summary = df.groupby('protocol')['latency_ms'].agg(['count', 'mean']).reset_index()
    summary.columns = ['protocol', 'message_count', 'avg_latency_ms']
    summary.to_csv(out_path, index=False)
    print('\n=== Latency Summary ===\n', summary)

if __name__ == '__main__':
    # extract config.json
    dataset_folder = config['simulation']['dataset_folder']
    num_devices = config['simulation'].get('num_devices', None)
    message_interval = config['simulation']['message_interval']
    duration = config['simulation']['duration']
    mqtt_fraction = config['simulation']['mqtt_fraction']
    csv_path = config['simulation']['csv']
    summary_csv = config['simulation']['summary_csv']
    clear_csv = config['simulation'].get('clear_csv_on_start', True)
    
    http_port = config['collectors']['http']['port']
    mqtt_broker = config['collectors']['mqtt']['broker']
    mqtt_port = config['collectors']['mqtt']['port']
    
    sensor_type = config['devices']['sensor_type']
    http_endpoint = config['devices']['http_endpoint']

    # 10 .dat files
    all_files = sorted([f for f in os.listdir(dataset_folder) if f.endswith('.dat')])
    
    # limit to num devices 1 device-1 file
    if num_devices is not None and num_devices > 0:
        files = all_files[:num_devices]
        if len(all_files) < num_devices:
            print(f"⚠️  Warning: Only {len(all_files)} dataset files available, but {num_devices} devices requested.")
            print(f"   Using {len(all_files)} devices instead.")
    else:
        files = all_files
    
    if clear_csv and os.path.exists(csv_path):
        os.remove(csv_path)
        print(f"Cleared existing CSV file: {csv_path}")
    
    num_mqtt = int(len(files) * mqtt_fraction)
    num_http = len(files) - num_mqtt

    p_http, p_mqtt = start_collectors(csv_path, http_port=http_port, mqtt_broker=mqtt_broker, mqtt_port=mqtt_port)
    
    print("Waiting for collectors to start...")
    time.sleep(5)
    
    # check if MQTT broker is available
    mqtt_available = check_mqtt_broker(mqtt_broker, mqtt_port)
    if not mqtt_available:
        print(f" WARNING: MQTT broker not available on {mqtt_broker}:{mqtt_port}")
        # Convert MQTT devices to HTTP devices if broker is not available
        num_http = num_devices
        num_mqtt = 0
    else:
        print(f"✓ MQTT broker is available on {mqtt_broker}:{mqtt_port}\n")

    devices = []
    # first half HTTP
    for i, f in enumerate(files[:num_http]):
        d = HTTPDevice(f"http_dev_{i}", sensor_type, message_interval,
                       http_endpoint, os.path.join(dataset_folder, f))
        d.start()
        devices.append(d)
    # Remaining MQTT (only if broker is available)
    if mqtt_available:
        for j, f in enumerate(files[num_http:num_http + num_mqtt]):
            d = MQTTDevice(f"mqtt_dev_{j}", sensor_type, message_interval,
                           broker=mqtt_broker, port=mqtt_port,
                           dataset_path=os.path.join(dataset_folder, f))
            d.start()
            devices.append(d)

    print(f"Running simulation with {len(devices)} devices ({num_http} HTTP, {num_mqtt} MQTT)...")
    time.sleep(duration)

    for d in devices: d.stop()
    for d in devices: d.join()

    p_http.terminate()
    p_mqtt.terminate()
    summarize(csv_path, summary_csv)
    print("\nSimulation complete. Data saved to:", csv_path)
