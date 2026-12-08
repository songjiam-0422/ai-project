"""
Federated Learning implementation using Flower framework
"""
import numpy as np
import tensorflow as tf
from typing import Dict, List, Tuple, Optional
import flwr as fl
from flwr.common import Metrics
try:
    from flwr.common import parameters_to_ndarrays
except ImportError:
    try:
        from flwr.common.parameter import parameters_to_ndarrays
    except ImportError:
        # If still not available, define a fallback
        def parameters_to_ndarrays(parameters):
            """Fallback conversion if Flower's function is not available"""
            if hasattr(parameters, 'tensors'):
                # Convert bytes tensors to numpy arrays
                return [np.frombuffer(t, dtype=np.float32) for t in parameters.tensors]
            elif isinstance(parameters, list):
                return [np.array(p) if not isinstance(p, np.ndarray) else p for p in parameters]
            else:
                raise ValueError(f"Cannot convert parameters of type {type(parameters)}")
from models import LSTMRULModel
from federated_client import FederatedClientManager, FederatedClient
from config import LOCAL_EPOCHS, BATCH_SIZE, LEARNING_RATE, PARTICIPATION_RATE


class FlowerClient(fl.client.NumPyClient):
    """Flower client for federated learning"""
    
    def __init__(self, client: FederatedClient, model: LSTMRULModel):
        self.client = client
        self.model = model
        self.X, self.y = client.get_data()
    
    def get_parameters(self, config):
        """Return current model parameters"""
        return self.model.get_weights()
    
    def fit(self, parameters, config):
        """Train model on local data"""
        # Set model weights from server
        self.model.set_weights(parameters)
        
        # Get training config
        local_epochs = config.get("local_epochs", LOCAL_EPOCHS)
        batch_size = config.get("batch_size", BATCH_SIZE)
        
        # Train locally
        history = self.model.get_model().fit(
            self.X, self.y,
            epochs=local_epochs,
            batch_size=batch_size,
            verbose=0
        )
        
        # Return updated parameters and metrics
        return (
            self.model.get_weights(),
            len(self.X),
            {
                "loss": float(history.history['loss'][-1]),
                "mae": float(history.history['mae'][-1])
            }
        )
    
    def evaluate(self, parameters, config):
        """Evaluate model on local data"""
        # Set model weights from server
        self.model.set_weights(parameters)
        
        # Evaluate
        loss, mae, mse = self.model.get_model().evaluate(self.X, self.y, verbose=0)
        
        return (
            float(loss),
            len(self.X),
            {
                "mae": float(mae),
                "mse": float(mse)
            }
        )


def create_client_fn(client_manager: FederatedClientManager, input_shape: Tuple):
    """Create a function that returns a Flower client"""
    def client_fn(cid: str) -> FlowerClient:
        client_id = int(cid)
        client = client_manager.get_client(client_id)
        if client is None:
            raise ValueError(f"Client {client_id} not found")
        
        model = LSTMRULModel(input_shape)
        return FlowerClient(client, model)
    
    return client_fn


def weighted_average_metrics(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Aggregate metrics weighted by number of samples"""
    # Extract metrics and sample counts
    metric_dicts = [m[1] for m in metrics]
    sample_counts = [m[0] for m in metrics]
    
    # Calculate weighted average for each metric
    aggregated = {}
    for metric_name in metric_dicts[0].keys():
        weighted_sum = sum(
            metric_dict[metric_name] * num_samples
            for metric_dict, num_samples in zip(metric_dicts, sample_counts)
        )
        total_samples = sum(sample_counts)
        aggregated[metric_name] = weighted_sum / total_samples if total_samples > 0 else 0.0
    
    return aggregated


def run_federated_learning_flower(client_manager: FederatedClientManager,
                                 input_shape: Tuple,
                                 X_test: np.ndarray,
                                 y_test: np.ndarray,
                                 num_rounds: int = 20,
                                 participation_rate: float = PARTICIPATION_RATE) -> Dict:
    """
    Run federated learning using Flower framework
    """
    # Get all client IDs
    all_client_ids = list(client_manager.get_all_clients().keys())
    n_participants = max(1, int(len(all_client_ids) * participation_rate))
    
    # Create client function
    client_fn = create_client_fn(client_manager, input_shape)
    
    # Define evaluation function for global model
    def evaluate_global_model(server_round: int, parameters: fl.common.NDArrays, config: Dict[str, fl.common.Scalar]):
        """Evaluate global model on test set"""
        model = LSTMRULModel(input_shape)
        model.set_weights(parameters)
        
        loss, mae, mse = model.get_model().evaluate(X_test, y_test, verbose=0)
        
        return {
            "loss": float(loss),
            "mae": float(mae),
            "mse": float(mse)
        }, {}
    
    # Define fit configuration
    def fit_config(server_round: int) -> Dict[str, fl.common.Scalar]:
        """Return training configuration for each round"""
        return {
            "local_epochs": LOCAL_EPOCHS,
            "batch_size": BATCH_SIZE
        }
    
    # Define evaluation configuration
    def eval_config(server_round: int) -> Dict[str, fl.common.Scalar]:
        """Return evaluation configuration for each round"""
        return {
            "batch_size": BATCH_SIZE
        }
    
    # Create strategy: Federated Averaging
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=participation_rate,
        fraction_evaluate=1.0,
        min_fit_clients=n_participants,
        min_evaluate_clients=1,
        min_available_clients=len(all_client_ids),
        evaluate_fn=evaluate_global_model,
        on_fit_config_fn=fit_config,
        on_evaluate_config_fn=eval_config,
        evaluate_metrics_aggregation_fn=weighted_average_metrics,
    )
    
    # Store final parameters in a list to capture from strategy
    final_parameters_container = [None]
    
    # Custom strategy to capture final parameters
    class ParameterCaptureStrategy(fl.server.strategy.FedAvg):
        def aggregate_fit(self, server_round, results, failures):
            aggregated = super().aggregate_fit(server_round, results, failures)
            if aggregated is not None:
                # aggregated is a tuple: (Parameters, dict)
                # Store the Parameters object
                if isinstance(aggregated, tuple) and len(aggregated) > 0:
                    final_parameters_container[0] = aggregated[0]
                elif aggregated is not None:
                    # Sometimes it's just the Parameters object
                    final_parameters_container[0] = aggregated
            return aggregated
    
    # Start Flower server
    print(f"\nStarting Flower server with {len(all_client_ids)} clients...")
    print(f"  Participation rate: {participation_rate} ({n_participants} clients per round)")
    print(f"  Communication rounds: {num_rounds}")
    print(f"  Local epochs per round: {LOCAL_EPOCHS}")
    
    # Create strategy with parameter capture
    strategy = ParameterCaptureStrategy(
        fraction_fit=participation_rate,
        fraction_evaluate=1.0,
        min_fit_clients=n_participants,
        min_evaluate_clients=1,
        min_available_clients=len(all_client_ids),
        evaluate_fn=evaluate_global_model,
        on_fit_config_fn=fit_config,
        on_evaluate_config_fn=eval_config,
        evaluate_metrics_aggregation_fn=weighted_average_metrics,
    )
    
    # Run federated learning
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=len(all_client_ids),
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0},
    )
    
    # Extract round metrics from history
    round_metrics = []
    # Flower history.metrics_distributed is a dict: {'loss': [(round, value), ...], 'mae': [...], 'mse': [...]}
    if hasattr(history, 'metrics_distributed') and history.metrics_distributed:
        metrics_dict = history.metrics_distributed
        # Get all rounds from any metric (they should all have the same rounds)
        rounds = set()
        for metric_name, metric_list in metrics_dict.items():
            if isinstance(metric_list, list):
                for entry in metric_list:
                    if isinstance(entry, (tuple, list)) and len(entry) >= 1:
                        rounds.add(entry[0])
        
        # Sort rounds
        sorted_rounds = sorted(rounds)
        
        for round_num in sorted_rounds:
            metrics = {}
            loss = 0.0
            
            # Extract each metric for this round
            for metric_name, metric_list in metrics_dict.items():
                if isinstance(metric_list, list):
                    for entry in metric_list:
                        if isinstance(entry, (tuple, list)) and len(entry) >= 2:
                            if entry[0] == round_num:
                                value = entry[1]
                                if metric_name == 'loss':
                                    loss = float(value)
                                else:
                                    metrics[metric_name] = float(value)
                                break
            
            round_metrics.append({
                "round": int(round_num),
                "loss": loss,
                "mae": metrics.get("mae", 0.0),
                "mse": metrics.get("mse", 0.0),
            })
            print(f"Round {int(round_num)}/{num_rounds} - Loss: {loss:.4f}, MAE: {metrics.get('mae', 0.0):.4f}")
    
    # Fallback: if metrics_distributed doesn't have the structure we expect, try losses_distributed
    elif hasattr(history, 'losses_distributed') and history.losses_distributed:
        for i, loss_entry in enumerate(history.losses_distributed, 1):
            if isinstance(loss_entry, tuple) and len(loss_entry) >= 2:
                round_num, loss = loss_entry[0], loss_entry[1]
            elif isinstance(loss_entry, tuple) and len(loss_entry) >= 1:
                round_num, loss = i, loss_entry[0]
            else:
                round_num, loss = i, loss_entry
            
            round_metrics.append({
                "round": int(round_num),
                "loss": float(loss),
                "mae": 0.0,
                "mse": 0.0,
            })
            print(f"Round {int(round_num)}/{num_rounds} - Loss: {float(loss):.4f}")
    
    # Get final model with final parameters
    final_model = LSTMRULModel(input_shape)
    if final_parameters_container[0] is not None:
        # Convert Flower Parameters object to list of numpy arrays
        try:
            # Try to convert Parameters to ndarrays using Flower's utility
            weights = parameters_to_ndarrays(final_parameters_container[0])
            if weights is not None:
                final_model.set_weights(weights)
                print(f"\n✓ Final model parameters loaded from Flower server")
            else:
                raise ValueError("parameters_to_ndarrays returned None")
        except (Exception, AttributeError, ImportError) as e:
            # If conversion fails, try alternative methods
            try:
                params = final_parameters_container[0]
                # Check if it's already a list of arrays
                if isinstance(params, list):
                    # Check if first element is a numpy array
                    if len(params) > 0 and isinstance(params[0], np.ndarray):
                        final_model.set_weights(params)
                        print(f"\n✓ Final model parameters loaded from Flower server (direct list)")
                    else:
                        # Try to convert each element
                        weights = [np.array(p) if not isinstance(p, np.ndarray) else p for p in params]
                        final_model.set_weights(weights)
                        print(f"\n✓ Final model parameters loaded from Flower server (converted list)")
                # Check if Parameters object has tensors attribute
                elif hasattr(params, 'tensors'):
                    # Parameters.tensors is a list of bytes that need to be converted
                    weights = []
                    for tensor_bytes in params.tensors:
                        # Convert bytes to numpy array
                        # We need to know the shape, but for now try to infer
                        arr = np.frombuffer(tensor_bytes, dtype=np.float32)
                        weights.append(arr)
                    final_model.set_weights(weights)
                    print(f"\n✓ Final model parameters loaded from Flower server (from tensors)")
                elif hasattr(params, 'get_tensors'):
                    # Alternative method to get tensors
                    tensors = params.get_tensors()
                    weights = [np.frombuffer(t, dtype=np.float32) if isinstance(t, bytes) else np.array(t) for t in tensors]
                    final_model.set_weights(weights)
                    print(f"\n✓ Final model parameters loaded from Flower server (from get_tensors)")
                else:
                    # Last resort: try to use parameters_to_ndarrays with different import
                    try:
                        from flwr.common.parameter import parameters_to_ndarrays as convert_params
                        weights = convert_params(params)
                        final_model.set_weights(weights)
                        print(f"\n✓ Final model parameters loaded from Flower server (alternative import)")
                    except:
                        raise ValueError(f"Unknown Parameters type: {type(params)}, cannot convert")
            except Exception as e2:
                print(f"Warning: Could not load final parameters from Flower: {e2}")
                print(f"  Error details: {type(e2).__name__}: {str(e2)}")
                print("  Using model initialization.")
    else:
        # Fallback: create a new model (shouldn't happen, but just in case)
        print("Warning: Could not retrieve final parameters from Flower. Using model initialization.")
    
    return {
        "final_model": final_model,
        "round_metrics": round_metrics,
        "history": history,
        "final_parameters": final_parameters_container[0]
    }
