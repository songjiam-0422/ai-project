"""
Federated Learning implementation using simplified federated averaging
"""
import numpy as np
import tensorflow as tf
from typing import Dict, List, Tuple, Optional
from models import LSTMRULModel
from federated_client import FederatedClientManager, FederatedClient
from config import LOCAL_EPOCHS, BATCH_SIZE, LEARNING_RATE, PARTICIPATION_RATE


def run_federated_learning_simulation(client_manager: FederatedClientManager, 
                                     input_shape: Tuple, X_test: np.ndarray, 
                                     y_test: np.ndarray, num_rounds: int = 20,
                                     local_epochs: int = LOCAL_EPOCHS) -> Dict:
    """
    Simplified federated learning simulation (without actual Flower server/client setup)
    This simulates the federated averaging algorithm
    """
    # Initialize global model
    global_model = LSTMRULModel(input_shape)
    global_weights = global_model.get_weights()
    
    round_metrics = []
    client_sizes = client_manager.get_client_sizes()
    total_samples = sum(client_sizes.values())
    
    for round_num in range(1, num_rounds + 1):
        # Select participating clients
        all_client_ids = list(client_manager.get_all_clients().keys())
        n_participants = max(2, int(len(all_client_ids) * PARTICIPATION_RATE))
        participating_clients = np.random.choice(
            all_client_ids, size=min(n_participants, len(all_client_ids)), replace=False
        )
        
        # Local training on each client
        client_weights = []
        client_sizes_round = []
        client_metrics = []
        
        for client_id in participating_clients:
            client = client_manager.get_client(client_id)
            if client is None:
                continue
            
            # Create local model
            local_model = LSTMRULModel(input_shape)
            local_model.set_weights(global_weights)
            
            # Get client data
            X_client, y_client = client.get_data()
            
            # Train locally
            history = local_model.get_model().fit(
                X_client, y_client,
                epochs=local_epochs,
                batch_size=BATCH_SIZE,
                verbose=0
            )
            
            # Collect weights and metrics
            client_weights.append(local_model.get_weights())
            client_sizes_round.append(len(X_client))
            client_metrics.append({
                "loss": float(history.history['loss'][-1]),
                "mae": float(history.history['mae'][-1])
            })
        
        # Federated Averaging
        if client_weights:
            # Weighted average of model parameters
            # Keras weights are a flat list of numpy arrays (one per layer parameter)
            aggregated_weights = []
            
            # Get the structure from the first client's weights
            num_layers = len(client_weights[0])
            
            for layer_idx in range(num_layers):
                # Get the shape of this layer's weights
                layer_shape = client_weights[0][layer_idx].shape
                
                # Initialize weighted sum
                weighted_sum = np.zeros(layer_shape, dtype=client_weights[0][layer_idx].dtype)
                total_weight = 0
                
                # Aggregate across all clients
                for k, weights in enumerate(client_weights):
                    client_weight = client_sizes_round[k]
                    # Get this layer's weights (should already be numpy array from Keras)
                    layer_weights = weights[layer_idx]
                    # Ensure it's a numpy array (in case it's not)
                    if not isinstance(layer_weights, np.ndarray):
                        layer_weights = np.array(layer_weights)
                    weighted_sum += layer_weights * client_weight
                    total_weight += client_weight
                
                # Calculate weighted average
                if total_weight > 0:
                    averaged = weighted_sum / total_weight
                else:
                    averaged = weighted_sum
                
                # Append as numpy array (Keras expects numpy arrays, not lists)
                aggregated_weights.append(averaged)
            
            global_weights = aggregated_weights
            global_model.set_weights(global_weights)
        
        # Evaluate global model on test set
        test_loss, test_mae, test_mse = global_model.get_model().evaluate(
            X_test, y_test, verbose=0
        )
        
        round_metrics.append({
            "round": round_num,
            "loss": float(test_loss),
            "mae": float(test_mae),
            "mse": float(test_mse),
            "n_participants": len(participating_clients)
        })
        
        print(f"Round {round_num}/{num_rounds} - Loss: {test_loss:.4f}, MAE: {test_mae:.4f}, "
              f"Participants: {len(participating_clients)}")
    
    return {
        "final_model": global_model,
        "round_metrics": round_metrics,
        "final_weights": global_weights
    }
