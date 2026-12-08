"""
Analysis module for personalization and cost analysis
"""
import numpy as np
import json
import os
from config import OUTPUT_DIR, NUM_CLIENTS, COMMUNICATION_ROUNDS, LOCAL_EPOCHS


class CostAnalyzer:
    """Analyze communication costs and model size for federated learning"""
    
    def __init__(self, output_dir=OUTPUT_DIR):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def calculate_model_size(self, model_weights) -> dict:
        """
        Calculate model size in parameters and bytes
        """
        total_params = 0
        total_size_bytes = 0
        
        for layer_weights in model_weights:
            for weight_array in layer_weights:
                params = np.prod(weight_array.shape)
                size_bytes = params * 4  # Assuming float32 (4 bytes)
                total_params += params
                total_size_bytes += size_bytes
        
        return {
            "total_parameters": int(total_params),
            "size_bytes": int(total_size_bytes),
            "size_kb": round(total_size_bytes / 1024, 2),
            "size_mb": round(total_size_bytes / (1024 * 1024), 2)
        }
    
    def calculate_communication_cost(self, model_size_bytes: int, num_rounds: int, 
                                    num_clients: int, participation_rate: float = 1.0) -> dict:
        """
        Calculate total communication cost for federated learning
        """
        # Each round: clients upload weights, server downloads and distributes
        bytes_per_round = model_size_bytes * num_clients * participation_rate * 2  # Upload + download
        total_bytes = bytes_per_round * num_rounds
        
        return {
            "bytes_per_round": int(bytes_per_round),
            "total_bytes": int(total_bytes),
            "total_kb": round(total_bytes / 1024, 2),
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "total_gb": round(total_bytes / (1024 * 1024 * 1024), 2),
            "num_rounds": num_rounds,
            "num_clients": num_clients,
            "participation_rate": participation_rate
        }
    
    def analyze_partial_participation(self, model_size_bytes: int, num_rounds: int,
                                      participation_rates: list = [1.0, 0.5, 0.3, 0.2]) -> dict:
        """
        Analyze cost and performance impact of partial client participation
        """
        analysis = {}
        
        for rate in participation_rates:
            n_participants = max(1, int(NUM_CLIENTS * rate))
            cost = self.calculate_communication_cost(
                model_size_bytes, num_rounds, NUM_CLIENTS, rate
            )
            analysis[f"participation_{rate}"] = {
                "participation_rate": rate,
                "n_participants": n_participants,
                "cost": cost
            }
        
        return analysis
    
    def _convert_to_serializable(self, obj):
        """Recursively convert numpy arrays to JSON-serializable formats"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, dict):
            return {key: self._convert_to_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._convert_to_serializable(item) for item in obj]
        else:
            return obj
    
    def save_cost_analysis(self, analysis: dict, filename: str = "cost_analysis.json"):
        """Save cost analysis to JSON file"""
        filepath = os.path.join(self.output_dir, filename)
        serializable_analysis = self._convert_to_serializable(analysis)
        with open(filepath, 'w') as f:
            json.dump(serializable_analysis, f, indent=2)
        print(f"Saved cost analysis to {filepath}")


class PersonalizationAnalyzer:
    """Analyze personalization and per-client performance"""
    
    def __init__(self, output_dir=OUTPUT_DIR):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def analyze_per_client_performance(self, y_true: np.ndarray, y_pred: np.ndarray,
                                       client_ids: np.ndarray) -> dict:
        """
        Analyze prediction error per client
        """
        unique_clients = np.unique(client_ids)
        per_client_errors = {}
        
        for client_id in unique_clients:
            mask = client_ids == client_id
            client_y_true = y_true[mask]
            client_y_pred = y_pred[mask]
            
            if len(client_y_true) > 0:
                mae = np.mean(np.abs(client_y_true - client_y_pred))
                rmse = np.sqrt(np.mean((client_y_true - client_y_pred) ** 2))
                
                per_client_errors[int(client_id)] = {
                    "mae": float(mae),
                    "rmse": float(rmse),
                    "n_samples": int(len(client_y_true)),
                    "mean_true_rul": float(np.mean(client_y_true)),
                    "mean_pred_rul": float(np.mean(client_y_pred))
                }
        
        # Overall statistics
        all_maes = [e["mae"] for e in per_client_errors.values()]
        all_rmses = [e["rmse"] for e in per_client_errors.values()]
        
        analysis = {
            "per_client_errors": per_client_errors,
            "statistics": {
                "mean_mae": float(np.mean(all_maes)),
                "std_mae": float(np.std(all_maes)),
                "min_mae": float(np.min(all_maes)),
                "max_mae": float(np.max(all_maes)),
                "worst_case_mae": float(np.max(all_maes)),
                "mean_rmse": float(np.mean(all_rmses)),
                "worst_case_rmse": float(np.max(all_rmses)),
                "mae_variance": float(np.var(all_maes))
            }
        }
        
        return analysis
    
    def compare_worst_vs_average(self, per_client_errors: dict) -> dict:
        """
        Compare worst-case vs average client performance
        """
        all_maes = [e["mae"] for e in per_client_errors.values()]
        all_rmses = [e["rmse"] for e in per_client_errors.values()]
        
        worst_client_id = max(per_client_errors.keys(), 
                             key=lambda k: per_client_errors[k]["mae"])
        best_client_id = min(per_client_errors.keys(),
                            key=lambda k: per_client_errors[k]["mae"])
        
        comparison = {
            "average_mae": float(np.mean(all_maes)),
            "average_rmse": float(np.mean(all_rmses)),
            "worst_client": {
                "client_id": worst_client_id,
                "mae": per_client_errors[worst_client_id]["mae"],
                "rmse": per_client_errors[worst_client_id]["rmse"]
            },
            "best_client": {
                "client_id": best_client_id,
                "mae": per_client_errors[best_client_id]["mae"],
                "rmse": per_client_errors[best_client_id]["rmse"]
            },
            "performance_gap": {
                "mae_gap": float(np.max(all_maes) - np.mean(all_maes)),
                "rmse_gap": float(np.max(all_rmses) - np.mean(all_rmses)),
                "mae_ratio": float(np.max(all_maes) / np.mean(all_maes))
            }
        }
        
        return comparison
    
    def _convert_to_serializable(self, obj):
        """Recursively convert numpy arrays to JSON-serializable formats"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, dict):
            return {key: self._convert_to_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._convert_to_serializable(item) for item in obj]
        else:
            return obj
    
    def save_personalization_analysis(self, analysis: dict, filename: str = "personalization_analysis.json"):
        """Save personalization analysis to JSON file"""
        filepath = os.path.join(self.output_dir, filename)
        serializable_analysis = self._convert_to_serializable(analysis)
        with open(filepath, 'w') as f:
            json.dump(serializable_analysis, f, indent=2)
        print(f"Saved personalization analysis to {filepath}")
