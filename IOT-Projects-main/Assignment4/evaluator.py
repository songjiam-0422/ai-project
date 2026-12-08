"""
Evaluation module for RUL prediction models
"""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json
import os
from config import OUTPUT_DIR


class RULEvaluator:
    """Evaluator for RUL prediction models"""
    
    def __init__(self, output_dir=OUTPUT_DIR):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        """
        Calculate evaluation metrics for RUL prediction
        """
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        
        # Additional metrics
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100  # Mean Absolute Percentage Error
        
        # Score function (as used in NASA C-MAPSS competition)
        score = self._calculate_score(y_true, y_pred)
        
        return {
            "mae": float(mae),
            "mse": float(mse),
            "rmse": float(rmse),
            "r2": float(r2),
            "mape": float(mape),
            "score": float(score)
        }
    
    def _calculate_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate NASA C-MAPSS scoring function
        Score = sum(exp(-d/13) - 1) for d < 0, sum(exp(d/10) - 1) for d >= 0
        where d = y_true - y_pred
        """
        d = y_true - y_pred
        score = 0.0
        
        for diff in d:
            if diff < 0:
                score += np.exp(-diff / 13.0) - 1.0
            else:
                score += np.exp(diff / 10.0) - 1.0
        
        return score
    
    def evaluate_per_client(self, y_true: np.ndarray, y_pred: np.ndarray, 
                           client_ids: np.ndarray) -> dict:
        """
        Evaluate predictions per client (engine)
        Returns metrics for each client and overall statistics
        """
        unique_clients = np.unique(client_ids)
        client_metrics = {}
        
        for client_id in unique_clients:
            mask = client_ids == client_id
            client_y_true = y_true[mask]
            client_y_pred = y_pred[mask]
            
            if len(client_y_true) > 0:
                client_metrics[int(client_id)] = self.calculate_metrics(client_y_true, client_y_pred)
        
        # Overall metrics
        overall_metrics = self.calculate_metrics(y_true, y_pred)
        
        # Statistics across clients
        client_maes = [m["mae"] for m in client_metrics.values()]
        client_rmses = [m["rmse"] for m in client_metrics.values()]
        
        stats = {
            "overall": overall_metrics,
            "per_client": client_metrics,
            "client_statistics": {
                "mean_mae": float(np.mean(client_maes)),
                "std_mae": float(np.std(client_maes)),
                "min_mae": float(np.min(client_maes)),
                "max_mae": float(np.max(client_maes)),
                "worst_client_mae": float(np.max(client_maes)),
                "mean_rmse": float(np.mean(client_rmses)),
                "std_rmse": float(np.std(client_rmses)),
                "worst_client_rmse": float(np.max(client_rmses))
            }
        }
        
        return stats
    
    def _convert_to_serializable(self, obj):
        """
        Recursively convert numpy arrays and other non-serializable types to JSON-serializable formats
        """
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
    
    def save_results(self, results: dict, filename: str):
        """Save evaluation results to JSON file"""
        filepath = os.path.join(self.output_dir, filename)
        
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = self._convert_to_serializable(results)
        
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        print(f"Saved results to {filepath}")
    
    def compare_models(self, model_results: dict) -> dict:
        """
        Compare multiple models
        model_results: {model_name: {metrics_dict, predictions, true_values}}
        """
        comparison = {}
        
        for model_name, results in model_results.items():
            comparison[model_name] = results.get("metrics", {})
        
        return comparison
