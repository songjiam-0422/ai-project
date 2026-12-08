"""
Federated learning training for RUL prediction
"""
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from data_loader import CMAPSSDataLoader
from preprocessor import RULPreprocessor
from models import LSTMRULModel
from federated_client import FederatedClientManager
from federated_learning_flower import run_federated_learning_flower
from evaluator import RULEvaluator
from visualization import RULVisualizer
from analysis import CostAnalyzer, PersonalizationAnalyzer
from gpu_config import configure_gpu, print_device_info
import os
from config import (
    DATA_DIR, RAW_DATA_DIR, MODELS_DIR, PLOTS_DIR, OUTPUT_DIR,
    NUM_CLIENTS, COMMUNICATION_ROUNDS, LOCAL_EPOCHS, TEST_SIZE, RANDOM_STATE, PARTICIPATION_RATE
)


def train_federated():
    """Train federated learning model"""
    
    print("=" * 60)
    print("Federated Learning Training")
    print("=" * 60)
    
    # Configure GPU/MPS
    print_device_info()
    configure_gpu()
    
    # Create directories
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load data
    print("\n1. Loading data...")
    loader = CMAPSSDataLoader(data_dir=RAW_DATA_DIR)
    train_data = loader.load_train_data()
    test_data = loader.load_test_data()
    print(f"   Training data shape: {train_data.shape}")
    print(f"   Test data shape: {test_data.shape}")
    
    # Preprocess training data (for client distribution)
    print("\n2. Preprocessing training data...")
    preprocessor = RULPreprocessor()
    # Calculate RUL first, then normalize
    train_data_with_rul = preprocessor.calculate_rul(train_data)
    train_data_normalized = preprocessor.normalize_data(train_data_with_rul, fit=True)
    
    # Preprocess test data
    X_test, y_test, test_engine_ids = preprocessor.preprocess_test(test_data)
    print(f"   Test windows: {X_test.shape}")
    
    # Create federated clients
    print(f"\n3. Creating {NUM_CLIENTS} federated clients...")
    client_manager = FederatedClientManager(
        train_data_normalized, preprocessor, num_clients=NUM_CLIENTS
    )
    
    clients = client_manager.get_all_clients()
    print(f"   Created {len(clients)} clients")
    
    # Analyze non-IID distribution
    print("\n4. Analyzing non-IID distribution...")
    non_iid_analysis = client_manager.analyze_non_iid()
    
    # Get client data for visualization
    client_data_dict = {}
    for client_id, client in clients.items():
        X_client, y_client = client.get_data()
        engine_ids = client.engine_ids
        client_data_dict[client_id] = (X_client, y_client, engine_ids)
    
    # Visualize non-IID analysis
    visualizer = RULVisualizer()
    visualizer.plot_non_iid_analysis(client_data_dict)
    
    # Run federated learning
    print(f"\n5. Running federated learning ({COMMUNICATION_ROUNDS} rounds)...")
    input_shape = (X_test.shape[1], X_test.shape[2])
    
    fl_results = run_federated_learning_flower(
        client_manager, input_shape, X_test, y_test,
        num_rounds=COMMUNICATION_ROUNDS, participation_rate=PARTICIPATION_RATE
    )
    
    # Get final model
    final_model = fl_results["final_model"]
    round_metrics = fl_results["round_metrics"]
    
    # Visualize convergence
    visualizer.plot_federated_convergence(round_metrics)
    
    # Evaluate federated model
    print("\n6. Evaluating federated model...")
    evaluator = RULEvaluator()
    y_pred_fl = final_model.get_model().predict(X_test).flatten()
    metrics_fl = evaluator.calculate_metrics(y_test, y_pred_fl)
    
    # Per-client evaluation
    per_client_stats = evaluator.evaluate_per_client(y_test, y_pred_fl, test_engine_ids)
    
    print(f"   Federated - MAE: {metrics_fl['mae']:.4f}, RMSE: {metrics_fl['rmse']:.4f}, R²: {metrics_fl['r2']:.4f}")
    print(f"   Worst client MAE: {per_client_stats['client_statistics']['worst_client_mae']:.4f}")
    
    # Visualize federated predictions
    visualizer.plot_prediction_comparison(
        y_test, y_pred_fl, "Federated LSTM",
        save_path=os.path.join(PLOTS_DIR, "federated_predictions.png")
    )
    
    # Save federated model
    final_model.get_model().save(os.path.join(MODELS_DIR, "lstm_federated.h5"))
    
    # Cost analysis
    print("\n7. Cost analysis...")
    cost_analyzer = CostAnalyzer()
    model_size = cost_analyzer.calculate_model_size(final_model.get_weights())
    communication_cost = cost_analyzer.calculate_communication_cost(
        model_size["size_bytes"], COMMUNICATION_ROUNDS, NUM_CLIENTS
    )
    
    # Partial participation analysis
    partial_analysis = cost_analyzer.analyze_partial_participation(
        model_size["size_bytes"], COMMUNICATION_ROUNDS
    )
    
    cost_analysis = {
        "model_size": model_size,
        "communication_cost": communication_cost,
        "partial_participation": partial_analysis
    }
    
    cost_analyzer.save_cost_analysis(cost_analysis)
    
    print(f"   Model size: {model_size['size_mb']:.2f} MB ({model_size['total_parameters']:,} parameters)")
    print(f"   Total communication: {communication_cost['total_mb']:.2f} MB")
    
    # Personalization analysis
    print("\n8. Personalization analysis...")
    personalization_analyzer = PersonalizationAnalyzer()
    personalization = personalization_analyzer.analyze_per_client_performance(
        y_test, y_pred_fl, test_engine_ids
    )
    
    worst_vs_avg = personalization_analyzer.compare_worst_vs_average(
        personalization["per_client_errors"]
    )
    
    personalization_analysis = {
        "per_client_performance": personalization,
        "worst_vs_average": worst_vs_avg
    }
    
    personalization_analyzer.save_personalization_analysis(personalization_analysis)
    
    print(f"   Average MAE: {worst_vs_avg['average_mae']:.4f}")
    print(f"   Worst client MAE: {worst_vs_avg['worst_client']['mae']:.4f}")
    print(f"   Performance gap: {worst_vs_avg['performance_gap']['mae_gap']:.4f}")
    
    # Save federated results
    federated_results = {
        "metrics": metrics_fl,
        "round_metrics": round_metrics,
        "per_client_stats": per_client_stats,
        "cost_analysis": cost_analysis,
        "personalization_analysis": personalization_analysis
    }
    
    evaluator.save_results(federated_results, "federated_results.json")
    
    print("\n" + "=" * 60)
    print("Federated learning completed!")
    print("=" * 60)
    
    return federated_results


if __name__ == "__main__":
    train_federated()
