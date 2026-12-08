"""
MQTT-aware feature engineering module.
Extracts packet-level, MQTT-level, and temporal features.
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Optional
import hashlib


class MQTTFeatureExtractor:
    """Extracts meaningful features from MQTT traffic data."""
    
    def __init__(self):
        self.feature_names = []
        self.window_sizes = [1, 10, 60]  # seconds
        
    def extract_packet_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract packet-level features from raw MQTT data.
        
        Features extracted from actual columns:
        - tcp_len: TCP packet length
        - tcp_flags: TCP control flags (convert from hex)
        - tcp_time_delta: Time delta between packets
        """
        df = df.copy()
        
        # TCP packet length (tcp_len in raw data)
        if 'tcp_len' in df.columns:
            df['feature_frame_len'] = pd.to_numeric(df['tcp_len'], errors='coerce').fillna(0)
        elif 'frame_len' in df.columns:
            df['feature_frame_len'] = pd.to_numeric(df['frame_len'], errors='coerce').fillna(0)
        else:
            df['feature_frame_len'] = 0
        
        # TCP flags (convert from hex string like '0x0018' to integer)
        if 'tcp_flags' in df.columns:
            df['feature_tcp_flags'] = df['tcp_flags'].apply(
                lambda x: int(x, 16) if isinstance(x, str) and x.startswith('0x') else (int(x) if pd.notna(x) else 0)
            )
        else:
            df['feature_tcp_flags'] = 0
        
        # TCP time delta
        if 'tcp_time_delta' in df.columns:
            df['feature_tcp_time_delta'] = pd.to_numeric(df['tcp_time_delta'], errors='coerce').fillna(0)
        else:
            df['feature_tcp_time_delta'] = 0
        
        # Note: src_port and dst_port don't exist in the raw data
        # They're implicitly the MQTT port (1883) for all packets
        df['feature_src_port'] = 1883  # Standard MQTT port
        df['feature_dst_port'] = 1883  # Standard MQTT port
        
        return df
    
    def extract_mqtt_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract MQTT-level features from actual data columns.
        
        Raw data columns available:
        - mqtt_conack_flags: MQTT CONACK flags
        - mqtt_conflag_cleansess: MQTT CONNECT clean session flag
        - mqtt_conflags: MQTT CONNECT flags
        - mqtt_dupflag: MQTT duplicate flag
        - mqtt_hdrflags: MQTT header flags
        - mqtt_kalive: MQTT keep-alive timer
        - mqtt_msg: MQTT message counter/id
        - mqtt_qos: MQTT Quality of Service level
        """
        df = df.copy()
        
        # MQTT CONACK flags (convert from hex if needed)
        if 'mqtt_conack_flags' in df.columns:
            df['feature_mqtt_conack_flags'] = df['mqtt_conack_flags'].apply(
                lambda x: int(x, 16) if isinstance(x, str) and x.startswith('0x') else (int(x) if pd.notna(x) else 0)
            )
        else:
            df['feature_mqtt_conack_flags'] = 0
        
        # MQTT CONNECT clean session flag
        if 'mqtt_conflag_cleansess' in df.columns:
            df['feature_mqtt_conflag_cleansess'] = pd.to_numeric(df['mqtt_conflag_cleansess'], errors='coerce').fillna(0)
        else:
            df['feature_mqtt_conflag_cleansess'] = 0
        
        # MQTT CONNECT flags (convert from hex if needed)
        if 'mqtt_conflags' in df.columns:
            df['feature_mqtt_conflags'] = df['mqtt_conflags'].apply(
                lambda x: int(x, 16) if isinstance(x, str) and x.startswith('0x') else (int(x) if pd.notna(x) else 0)
            )
        else:
            df['feature_mqtt_conflags'] = 0
        
        # MQTT duplicate flag
        if 'mqtt_dupflag' in df.columns:
            df['feature_mqtt_dupflag'] = pd.to_numeric(df['mqtt_dupflag'], errors='coerce').fillna(0)
        else:
            df['feature_mqtt_dupflag'] = 0
        
        # MQTT header flags (convert from hex if needed)
        if 'mqtt_hdrflags' in df.columns:
            df['feature_mqtt_hdrflags'] = df['mqtt_hdrflags'].apply(
                lambda x: int(x, 16) if isinstance(x, str) and x.startswith('0x') else (int(x) if pd.notna(x) else 0)
            )
        else:
            df['feature_mqtt_hdrflags'] = 0
        
        # MQTT keep-alive timer
        if 'mqtt_kalive' in df.columns:
            df['feature_mqtt_kalive'] = pd.to_numeric(df['mqtt_kalive'], errors='coerce').fillna(0)
        else:
            df['feature_mqtt_kalive'] = 0
        
        # MQTT message counter
        if 'mqtt_msg' in df.columns:
            df['feature_mqtt_msg'] = pd.to_numeric(df['mqtt_msg'], errors='coerce').fillna(0)
        else:
            df['feature_mqtt_msg'] = 0
        
        # MQTT QoS (Quality of Service)
        if 'mqtt_qos' in df.columns:
            df['feature_mqtt_qos'] = pd.to_numeric(df['mqtt_qos'], errors='coerce').fillna(0)
        else:
            df['feature_mqtt_qos'] = 0
        
        # Note: mqtt_msgtype, mqtt_topic, mqtt_payload_len, mqtt_retain, mqtt_client_id 
        # are not present in the raw data columns. These would need to be extracted from 
        # deeper packet inspection if available.
        df['feature_mqtt_msgtype'] = 0
        df['feature_mqtt_topic_hash'] = 0
        df['feature_mqtt_payload_len'] = 0
        df['feature_mqtt_retain'] = 0
        df['feature_mqtt_client_id'] = 0
        
        return df
    
    def extract_temporal_features(self, df: pd.DataFrame, timestamp_col: str = 'timestamp') -> pd.DataFrame:
        """
        Extract temporal features.
        
        Features:
        - inter-arrival time (IAT)
        - message rate (1s, 10s, 60s windows)
        - rolling mean/std of payload_len
        """
        df = df.copy()
        
        # Ensure sorted by timestamp
        if timestamp_col in df.columns:
            df = df.sort_values(by=timestamp_col).reset_index(drop=True)
            
            # Convert timestamp to numeric (seconds since start)
            if df[timestamp_col].dtype == 'object' or 'datetime' in str(df[timestamp_col].dtype):
                df['_timestamp_numeric'] = (pd.to_datetime(df[timestamp_col]) - pd.to_datetime(df[timestamp_col]).min()).dt.total_seconds()
            else:
                df['_timestamp_numeric'] = df[timestamp_col] - df[timestamp_col].min()
            
            # Inter-arrival time (IAT)
            df['feature_iat'] = df['_timestamp_numeric'].diff().fillna(0)
            
            # Message rate in different windows
            for window_size in self.window_sizes:
                df[f'feature_msg_rate_{window_size}s'] = df.groupby(
                    (df['_timestamp_numeric'] // window_size).astype(int)
                ).size().reindex(range(int(df['_timestamp_numeric'].max() // window_size) + 1), fill_value=0).values[
                    (df['_timestamp_numeric'] // window_size).astype(int)
                ]
            
            # Rolling statistics of payload length
            payload_col = 'feature_mqtt_payload_len' if 'feature_mqtt_payload_len' in df.columns else 'feature_frame_len'
            if payload_col in df.columns:
                for window in [10, 60]:
                    df[f'feature_payload_mean_{window}'] = df[payload_col].rolling(window=window, min_periods=1).mean()
                    df[f'feature_payload_std_{window}'] = df[payload_col].rolling(window=window, min_periods=1).std().fillna(0)
        else:
            # No timestamp available, create dummy features
            df['feature_iat'] = 0
            for window_size in self.window_sizes:
                df[f'feature_msg_rate_{window_size}s'] = 0
            for window in [10, 60]:
                df[f'feature_payload_mean_{window}'] = 0
                df[f'feature_payload_std_{window}'] = 0
        
        # Clean up temporary column
        if '_timestamp_numeric' in df.columns:
            df = df.drop(columns=['_timestamp_numeric'])
        
        return df
    
    def extract_all_features(self, df: pd.DataFrame, timestamp_col: str = 'timestamp') -> pd.DataFrame:
        """
        Extract all features.
        
        Args:
            df: Input DataFrame
            timestamp_col: Name of timestamp column
            
        Returns:
            DataFrame with all extracted features
        """
        df = self.extract_packet_features(df)
        df = self.extract_mqtt_features(df)
        df = self.extract_temporal_features(df, timestamp_col)
        
        # Collect feature names
        self.feature_names = [col for col in df.columns if col.startswith('feature_')]
        
        return df
    
    def get_feature_list(self) -> List[str]:
        """Get list of extracted feature names."""
        return self.feature_names
    
    def get_feature_summary(self) -> Dict:
        """Get summary of features by category."""
        features = self.feature_names
        
        summary = {
            'packet_level': [f for f in features if any(x in f for x in ['frame_len', 'flag', 'port'])],
            'mqtt_level': [f for f in features if 'mqtt' in f],
            'temporal': [f for f in features if any(x in f for x in ['iat', 'rate', 'mean', 'std'])],
            'total': len(features)
        }
        
        return summary

