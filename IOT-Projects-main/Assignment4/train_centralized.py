"""
Centralized training baseline for RUL prediction
"""
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from data_loader import CMAPSSDataLoader
from preprocessor import RULPreprocessor
from models import LSTMRULModel, TemporalCNNModel, XGBoostRULModel
from evaluator import RULEvaluator
from visualization import RULVisualizer
from gpu_config import configure_gpu, print_device_info
import os
from config import (
    DATA_DIR, RAW_DATA_DIR, MODELS_DIR, PLOTS_DIR, OUTPUT_DIR,
    TEST_SIZE, VAL_SIZE, RANDOM_STATE, EPOCHS, BATCH_SIZE
)


def train_centralized_models():
    """Train centralized models (baseline)"""
    
    print("=" * 60)
    print("Centralized Training Baseline")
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
    
    # Preprocess
    print("\n2. Preprocessing data...")
    preprocessor = RULPreprocessor()
    X_train, y_train, train_engine_ids = preprocessor.preprocess_train(train_data)
    X_test, y_test, test_engine_ids = preprocessor.preprocess_test(test_data)
    
    print(f"   Training windows: {X_train.shape}")
    print(f"   Test windows: {X_test.shape}")
    
    # Split training data into train/val
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train, test_size=VAL_SIZE, random_state=RANDOM_STATE
    )
    
    print(f"   Train: {X_train_split.shape}, Val: {X_val.shape}")
    
    # Initialize evaluator and visualizer
    evaluator = RULEvaluator()
    visualizer = RULVisualizer()
    
    # Visualize data
    print("\n3. Creating data visualizations...")
    visualizer.plot_sensor_trends(train_data, n_engines=5)
    visualizer.plot_rul_vs_cycles(train_data, n_engines=10)
    visualizer.plot_rul_distribution(train_data)
    
    # Train models
    input_shape = (X_train.shape[1], X_train.shape[2])
    results = {}
    
    # 1. LSTM Model
    print("\n4. Training LSTM model...")
    lstm_model = LSTMRULModel(input_shape)
    model = lstm_model.get_model()
    
    history = model.fit(
        X_train_split, y_train_split,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1
    )
    
    # Evaluate LSTM
    y_pred_lstm = model.predict(X_test)
    y_pred_lstm_flat = y_pred_lstm.flatten()
    metrics_lstm = evaluator.calculate_metrics(y_test, y_pred_lstm_flat)
    results["LSTM"] = {
        "metrics": metrics_lstm,
        # Store only a sample of predictions to keep JSON file size manageable
        "predictions_sample": y_pred_lstm_flat[:100].tolist() if len(y_pred_lstm_flat) > 100 else y_pred_lstm_flat.tolist(),
        "true_values_sample": y_test[:100].tolist() if len(y_test) > 100 else y_test.tolist(),
        "n_samples": len(y_test)
    }
    
    print(f"   LSTM - MAE: {metrics_lstm['mae']:.4f}, RMSE: {metrics_lstm['rmse']:.4f}, R²: {metrics_lstm['r2']:.4f}")
    
    # Visualize LSTM results
    visualizer.plot_training_history(history, save_path=os.path.join(PLOTS_DIR, "lstm_training_history.png"))
    visualizer.plot_prediction_comparison(
        y_test, y_pred_lstm.flatten(), "LSTM",
        save_path=os.path.join(PLOTS_DIR, "lstm_predictions.png")
    )
    
    # Save LSTM model
    model.save(os.path.join(MODELS_DIR, "lstm_centralized.h5"))
    
    # 2. Temporal CNN Model
    print("\n5. Training Temporal CNN model...")
    tcnn_model = TemporalCNNModel(input_shape)
    model_tcnn = tcnn_model.get_model()
    
    history_tcnn = model_tcnn.fit(
        X_train_split, y_train_split,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1
    )
    
    # Evaluate Temporal CNN
    y_pred_tcnn = model_tcnn.predict(X_test)
    y_pred_tcnn_flat = y_pred_tcnn.flatten()
    metrics_tcnn = evaluator.calculate_metrics(y_test, y_pred_tcnn_flat)
    results["TemporalCNN"] = {
        "metrics": metrics_tcnn,
        # Store only a sample of predictions to keep JSON file size manageable
        "predictions_sample": y_pred_tcnn_flat[:100].tolist() if len(y_pred_tcnn_flat) > 100 else y_pred_tcnn_flat.tolist(),
        "true_values_sample": y_test[:100].tolist() if len(y_test) > 100 else y_test.tolist(),
        "n_samples": len(y_test)
    }
    
    print(f"   Temporal CNN - MAE: {metrics_tcnn['mae']:.4f}, RMSE: {metrics_tcnn['rmse']:.4f}, R²: {metrics_tcnn['r2']:.4f}")
    
    # Visualize Temporal CNN results
    visualizer.plot_prediction_comparison(
        y_test, y_pred_tcnn.flatten(), "Temporal CNN",
        save_path=os.path.join(PLOTS_DIR, "tcnn_predictions.png")
    )
    
    # Save Temporal CNN model
    model_tcnn.save(os.path.join(MODELS_DIR, "tcnn_centralized.h5"))
    
    # 3. XGBoost Model
    print("\n6. Training XGBoost model...")
    xgb_model = XGBoostRULModel()
    xgb_model.fit(X_train_split, y_train_split)
    
    # Evaluate XGBoost
    y_pred_xgb = xgb_model.predict(X_test)
    metrics_xgb = evaluator.calculate_metrics(y_test, y_pred_xgb)
    results["XGBoost"] = {
        "metrics": metrics_xgb,
        # Store only a sample of predictions to keep JSON file size manageable
        "predictions_sample": y_pred_xgb[:100].tolist() if len(y_pred_xgb) > 100 else y_pred_xgb.tolist(),
        "true_values_sample": y_test[:100].tolist() if len(y_test) > 100 else y_test.tolist(),
        "n_samples": len(y_test)
    }
    
    print(f"   XGBoost - MAE: {metrics_xgb['mae']:.4f}, RMSE: {metrics_xgb['rmse']:.4f}, R²: {metrics_xgb['r2']:.4f}")
    
    # Visualize XGBoost results
    visualizer.plot_prediction_comparison(
        y_test, y_pred_xgb, "XGBoost",
        save_path=os.path.join(PLOTS_DIR, "xgb_predictions.png")
    )
    
    # Save XGBoost model
    import pickle
    with open(os.path.join(MODELS_DIR, "xgb_centralized.pkl"), 'wb') as f:
        pickle.dump(xgb_model, f)
    
    # Model comparison
    print("\n7. Model comparison...")
    comparison = evaluator.compare_models(results)
    visualizer.plot_model_comparison(comparison)
    
    # Save results
    evaluator.save_results(results, "centralized_results.json")
    
    print("\n" + "=" * 60)
    print("Centralized training completed!")
    print("=" * 60)
    
    return results


if __name__ == "__main__":
    train_centralized_models()
