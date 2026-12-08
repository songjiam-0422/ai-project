"""
Federated Learning client simulation for RUL prediction
Each engine is treated as a federated client
"""
import numpy as np
import tensorflow as tf
from typing import Dict, Tuple, List
from data_loader import CMAPSSDataLoader
from preprocessor import RULPreprocessor
from config import NUM_CLIENTS, LOCAL_EPOCHS, UNIT_COLUMN


class FederatedClient:
    """Represents a single federated learning client (engine)"""
    
    def __init__(self, client_id: int, X: np.ndarray, y: np.ndarray, engine_ids: np.ndarray):
        self.client_id = client_id
        self.X = X
        self.y = y
        self.engine_ids = engine_ids
        self.n_samples = len(X)
    
    def get_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get client's local data"""
        return self.X, self.y
    
    def get_size(self) -> int:
        """Get number of samples for this client"""
        return self.n_samples


class FederatedClientManager:
    """Manages federated clients and data distribution"""
    
    def __init__(self, data, preprocessor: RULPreprocessor, num_clients=NUM_CLIENTS):
        self.data = data
        self.preprocessor = preprocessor
        self.num_clients = num_clients
        self.clients = {}
        self._distribute_data()
    
    def _distribute_data(self):
        """
        Distribute data across clients (engines)
        Each client gets data from one or more engines (non-IID distribution)
        """
        # Get all unique engine IDs
        all_engine_ids = sorted(self.data[UNIT_COLUMN].unique())
        
        # Distribute engines to clients (non-IID: different engines have different patterns)
        engines_per_client = len(all_engine_ids) // self.num_clients
        remainder = len(all_engine_ids) % self.num_clients
        
        client_engines = {}
        start_idx = 0
        
        for client_id in range(self.num_clients):
            # Assign engines to clients (some clients get more engines)
            n_engines = engines_per_client + (1 if client_id < remainder else 0)
            end_idx = start_idx + n_engines
            client_engines[client_id] = all_engine_ids[start_idx:end_idx]
            start_idx = end_idx
        
        # Create clients with their engine data
        for client_id, engine_ids in client_engines.items():
            # Get data for this client's engines
            client_data = self.data[self.data[UNIT_COLUMN].isin(engine_ids)].copy()
            
            # Calculate RUL first
            client_data = self.preprocessor.calculate_rul(client_data)
            
            # Preprocess
            X, y, engine_ids_array = self.preprocessor.create_windows(client_data)
            
            if len(X) > 0:
                self.clients[client_id] = FederatedClient(client_id, X, y, engine_ids_array)
    
    def get_client(self, client_id: int) -> FederatedClient:
        """Get a specific client"""
        return self.clients.get(client_id)
    
    def get_all_clients(self) -> Dict[int, FederatedClient]:
        """Get all clients"""
        return self.clients
    
    def get_client_data(self, client_id: int) -> Tuple[np.ndarray, np.ndarray]:
        """Get data for a specific client"""
        client = self.get_client(client_id)
        if client:
            return client.get_data()
        return None, None
    
    def get_client_sizes(self) -> Dict[int, int]:
        """Get sizes of all clients"""
        return {cid: client.get_size() for cid, client in self.clients.items()}
    
    def analyze_non_iid(self) -> Dict:
        """
        Analyze non-IID characteristics of client data
        Returns statistics about RUL distributions, degradation lengths, etc.
        """
        analysis = {}
        
        for client_id, client in self.clients.items():
            _, y = client.get_data()  # get_data() returns (X, y), not (X, y, engine_ids)
            analysis[client_id] = {
                'mean_rul': float(np.mean(y)),
                'std_rul': float(np.std(y)),
                'min_rul': float(np.min(y)),
                'max_rul': float(np.max(y)),
                'n_samples': client.get_size(),
                'degradation_length': client.get_size()
            }
        
        return analysis
