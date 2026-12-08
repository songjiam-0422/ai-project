#!/usr/bin/env python3
"""
Generate test dataset for real-time detection.
Creates synthetic MQTT IoT traffic with both benign and attack patterns.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import hashlib
import os

class TestDatasetGenerator:
    """Generate realistic test datasets for IDS evaluation."""
    
    def __init__(self, random_seed=42):
        np.random.seed(random_seed)
        self.start_time = 1725851873.0  # Match the actual dataset
    
    def generate_benign_traffic(self, n_packets=500, duration_sec=50):
        """Generate legitimate MQTT traffic."""
        records = []
        current_time = self.start_time
        
        for i in range(n_packets):
            # Benign traffic: regular intervals ~10 seconds, QoS=2
            current_time += np.random.uniform(10, 10.2)
            
            record = {
                'timestamp': current_time,
                'tcp_flags': '0x0018',  # Standard TCP ACK+SYN
                'tcp_time_delta': current_time,
                'tcp_len': 615,  # Standard MQTT QoS=2 message
                'mqtt_conack_flags': 0,
                'mqtt_conflag_cleansess': 0,  # Session persists
                'mqtt_conflags': 0,
                'mqtt_dupflag': 0,  # No duplicates
                'mqtt_hdrflags': '0x35',  # Standard PUBLISH flag
                'mqtt_kalive': 0,  # No keep-alive in PUBLISH
                'mqtt_msg': 37372 + i,  # Incrementing message counter
                'mqtt_qos': 2,  # Reliable delivery
                'Target': 'legitimate'
            }
            records.append(record)
        
        return pd.DataFrame(records)
    
    def generate_dos_attack(self, n_packets=500):
        """Generate DoS attack traffic - high rate, small packets, CONNECT flags."""
        records = []
        current_time = self.start_time + 100
        
        for i in range(n_packets):
            # DoS: rapid fire, tiny packets, unusual flags
            current_time += np.random.uniform(0.01, 0.05)  # 20-100 packets/sec
            
            record = {
                'timestamp': current_time,
                'tcp_flags': '0x0018',
                'tcp_time_delta': current_time,
                'tcp_len': 39 if i % 2 == 0 else 40,  # Minimal packets
                'mqtt_conack_flags': 0,
                'mqtt_conflag_cleansess': 1,  # Aggressive reconnection
                'mqtt_conflags': 0x82,  # Unusual flag combination
                'mqtt_dupflag': 0,
                'mqtt_hdrflags': '0x10',  # CONNECT flag (unusual!)
                'mqtt_kalive': 60,  # Trying to maintain connection
                'mqtt_msg': i,
                'mqtt_qos': 0,  # No QoS requirement
                'Target': 'dos'
            }
            records.append(record)
        
        return pd.DataFrame(records)
    
    def generate_slowite_attack(self, n_packets=100):
        """Generate SlowITE attack - very low rate, stays under radar."""
        records = []
        current_time = self.start_time + 200
        
        for i in range(n_packets):
            # SlowITE: very slow, retransmissions, suspicious timing
            current_time += np.random.uniform(8, 25)  # 0.04-0.125 packets/sec
            
            record = {
                'timestamp': current_time,
                'tcp_flags': '0x0018',
                'tcp_time_delta': current_time,
                'tcp_len': np.random.randint(100, 200),  # Irregular sizes
                'mqtt_conack_flags': 0,
                'mqtt_conflag_cleansess': 1,
                'mqtt_conflags': 0,
                'mqtt_dupflag': 1 if i % 3 == 0 else 0,  # Some duplicates
                'mqtt_hdrflags': '0x10',  # CONNECT flag
                'mqtt_kalive': 0,
                'mqtt_msg': 100 + i,
                'mqtt_qos': 1,
                'Target': 'slowite'
            }
            records.append(record)
        
        return pd.DataFrame(records)
    
    def generate_bruteforce_attack(self, n_packets=300):
        """Generate BruteForce attack - rapid connection attempts."""
        records = []
        current_time = self.start_time + 300
        
        for i in range(n_packets):
            # BruteForce: rapid connections with varying credentials
            current_time += np.random.uniform(0.05, 0.15)  # 7-20 attempts/sec
            
            record = {
                'timestamp': current_time,
                'tcp_flags': '0x0018',
                'tcp_time_delta': current_time,
                'tcp_len': np.random.randint(50, 150),
                'mqtt_conack_flags': 0,
                'mqtt_conflag_cleansess': 1,  # New connection each time
                'mqtt_conflags': np.random.randint(0, 256),  # Varying flags
                'mqtt_dupflag': 0,
                'mqtt_hdrflags': '0x10',  # CONNECT attempts
                'mqtt_kalive': np.random.choice([0, 60, 120]),
                'mqtt_msg': 200 + i,
                'mqtt_qos': np.random.randint(0, 3),
                'Target': 'bruteforce'
            }
            records.append(record)
        
        return pd.DataFrame(records)
    
    def generate_malformed_attack(self, n_packets=150):
        """Generate Malformed Data Injection - corrupted packets."""
        records = []
        current_time = self.start_time + 400
        
        for i in range(n_packets):
            # Malformed: invalid flag combinations, random values
            current_time += np.random.uniform(0.1, 0.5)
            
            record = {
                'timestamp': current_time,
                'tcp_flags': hex(np.random.randint(0, 256)),  # Random flags
                'tcp_time_delta': current_time,
                'tcp_len': np.random.randint(0, 1500),  # Extreme variation
                'mqtt_conack_flags': np.random.randint(0, 256),
                'mqtt_conflag_cleansess': np.random.randint(0, 2),
                'mqtt_conflags': hex(np.random.randint(0, 256)),
                'mqtt_dupflag': np.random.randint(0, 2),
                'mqtt_hdrflags': hex(np.random.randint(0, 256)),  # Invalid flags
                'mqtt_kalive': np.random.randint(0, 1000),
                'mqtt_msg': 300 + i,
                'mqtt_qos': np.random.randint(0, 4),  # Invalid QoS (>2)
                'Target': 'malformed'
            }
            records.append(record)
        
        return pd.DataFrame(records)
    
    def generate_publishflood_attack(self, n_packets=400):
        """Generate Publish Flood - high rate of PUBLISH messages."""
        records = []
        current_time = self.start_time + 500
        
        for i in range(n_packets):
            # PublishFlood: rapid PUBLISHes, medium rate
            current_time += np.random.uniform(0.02, 0.1)  # 10-50 packets/sec
            
            record = {
                'timestamp': current_time,
                'tcp_flags': '0x0018',
                'tcp_time_delta': current_time,
                'tcp_len': np.random.randint(100, 200),  # Mid-size packets
                'mqtt_conack_flags': 0,
                'mqtt_conflag_cleansess': 0,
                'mqtt_conflags': 0,
                'mqtt_dupflag': 0,
                'mqtt_hdrflags': '0x30',  # Rapid PUBLISH flag
                'mqtt_kalive': 0,
                'mqtt_msg': 400 + i,  # Rapidly incrementing
                'mqtt_qos': 1,
                'Target': 'flood'
            }
            records.append(record)
        
        return pd.DataFrame(records)
    
    def generate_mixed_dataset(self, benign=500, dos=300, slowite=100, 
                              bruteforce=250, malformed=150, flood=300):
        """Generate mixed dataset with all attack types."""
        dfs = [
            self.generate_benign_traffic(benign),
            self.generate_dos_attack(dos),
            self.generate_slowite_attack(slowite),
            self.generate_bruteforce_attack(bruteforce),
            self.generate_malformed_attack(malformed),
            self.generate_publishflood_attack(flood)
        ]
        
        # Combine and sort by timestamp
        combined = pd.concat(dfs, ignore_index=True)
        combined = combined.sort_values('timestamp').reset_index(drop=True)
        
        return combined


def create_test_datasets():
    """Create test datasets in the data directory."""
    generator = TestDatasetGenerator()
    
    # Create output directory if needed
    test_dir = 'data/Test_Data'
    os.makedirs(test_dir, exist_ok=True)
    
    print("=" * 70)
    print("Generating Test Datasets")
    print("=" * 70)
    
    # 1. Small mixed dataset (good for quick testing)
    print("\n1. Generating SMALL mixed dataset (1600 packets)...")
    small_df = generator.generate_mixed_dataset(
        benign=500, dos=200, slowite=100, 
        bruteforce=250, malformed=100, flood=300
    )
    small_path = f'{test_dir}/test_small_mixed.csv'
    small_df.to_csv(small_path, index=False)
    print(f"   ✓ Saved to {small_path}")
    print(f"   Composition: {small_df['Target'].value_counts().to_dict()}")
    
    # 2. Benign-only dataset (baseline)
    print("\n2. Generating benign-only dataset (500 packets)...")
    benign_df = generator.generate_benign_traffic(n_packets=500)
    benign_path = f'{test_dir}/test_benign_only.csv'
    benign_df.to_csv(benign_path, index=False)
    print(f"   ✓ Saved to {benign_path}")
    
    # 3. DoS-only dataset
    print("\n3. Generating DoS-only dataset (500 packets)...")
    dos_df = generator.generate_dos_attack(n_packets=500)
    dos_path = f'{test_dir}/test_dos_only.csv'
    dos_df.to_csv(dos_path, index=False)
    print(f"   ✓ Saved to {dos_path}")
    
    # 4. BruteForce-only dataset
    print("\n4. Generating BruteForce-only dataset (300 packets)...")
    bf_df = generator.generate_bruteforce_attack(n_packets=300)
    bf_path = f'{test_dir}/test_bruteforce_only.csv'
    bf_df.to_csv(bf_path, index=False)
    print(f"   ✓ Saved to {bf_path}")
    
    # 5. Large mixed dataset (comprehensive testing)
    print("\n5. Generating LARGE mixed dataset (5000 packets)...")
    large_df = generator.generate_mixed_dataset(
        benign=1500, dos=1000, slowite=500, 
        bruteforce=800, malformed=500, flood=700
    )
    large_path = f'{test_dir}/test_large_mixed.csv'
    large_df.to_csv(large_path, index=False)
    print(f"   ✓ Saved to {large_path}")
    print(f"   Composition: {large_df['Target'].value_counts().to_dict()}")
    
    print("\n" + "=" * 70)
    print("Test Datasets Created Successfully!")
    print("=" * 70)
    print("\nUsage:")
    print("  python run_realtime_detection.py data/Test_Data/test_small_mixed.csv")
    print("  python run_realtime_detection.py data/Test_Data/test_large_mixed.csv")
    print("\nDatasets available:")
    print(f"  - {small_path} (1600 packets, mixed)")
    print(f"  - {benign_path} (500 packets, benign)")
    print(f"  - {dos_path} (500 packets, DoS)")
    print(f"  - {bf_path} (300 packets, BruteForce)")
    print(f"  - {large_path} (5000 packets, mixed)")
    
    return {
        'small': small_path,
        'benign': benign_path,
        'dos': dos_path,
        'bruteforce': bf_path,
        'large': large_path
    }


if __name__ == "__main__":
    datasets = create_test_datasets()
