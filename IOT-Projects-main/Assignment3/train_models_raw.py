import pandas as pd
import numpy as np
import pickle
import json
from typing import Dict, List, Tuple
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from data_loader import MQTTDataLoader
from preprocessor import MQTTPreprocessor
from feature_extractor import MQTTFeatureExtractor
from classical_models import RandomForestIDS
from anomaly_models import IsolationForestIDS
from fault_injector import FaultInjector, FaultType
from evaluator import IDSEvaluator
from visualization import IDSVisualizer

# Configuration
DATA_DIR = "data"  # Update with actual data directory
OUTPUT_DIR = "output_raw"  # Different output directory for raw data version
MODELS_DIR = "models_raw"  # Different models directory for raw data version
PLOTS_DIR = "plots_raw"  # Different plots directory for raw data version

# Create directories
for dir_path in [OUTPUT_DIR, MODELS_DIR, PLOTS_DIR]:
    Path(dir_path).mkdir(exist_ok=True)


def load_and_preprocess_data(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("Loading data...")
    loader = MQTTDataLoader(data_dir)
    
    # Try to load raw data first, fallback to preprocessed
    try:
        df = loader.load_raw_data()
        print(f"Loaded raw data: {len(df)} records")
    except Exception as e:
        print(f"Could not load raw data: {e}")
        try:
            df = loader.load_preprocessed_data()
            print(f"Fell back to preprocessed data: {len(df)} records")
        except Exception as e2:
            print(f"Error loading preprocessed data: {e2}")
            print("Creating sample data for demonstration...")
            df = create_sample_data()
    
    # Preprocess
    print("Preprocessing data...")
    preprocessor = MQTTPreprocessor()
    df = preprocessor.preprocess(df, fit=True)
    
    # Time-aware split
    train_df, val_df, test_df = preprocessor.time_aware_split(df)
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Save preprocessor
    with open(f"{MODELS_DIR}/preprocessor.pkl", 'wb') as f:
        pickle.dump(preprocessor, f)
    
    return train_df, val_df, test_df


def extract_features(df: pd.DataFrame, feature_extractor: MQTTFeatureExtractor, 
                     fit: bool = True) -> Tuple[pd.DataFrame, List[str]]:
    df = feature_extractor.extract_all_features(df)
    feature_cols = feature_extractor.get_feature_list()
    
    if fit:
        # Save feature extractor
        with open(f"{MODELS_DIR}/feature_extractor.pkl", 'wb') as f:
            pickle.dump(feature_extractor, f)
        
        # Save feature list
        feature_summary = feature_extractor.get_feature_summary()
        with open(f"{OUTPUT_DIR}/feature_list.json", 'w') as f:
            json.dump({
                'features': feature_cols,
                'summary': feature_summary
            }, f, indent=2)
    
    return df, feature_cols


def prepare_data(df: pd.DataFrame, feature_cols: List[str], 
                label_col: str = 'binary_label') -> Tuple[np.ndarray, np.ndarray]:
    X = df[feature_cols].values
    y = df[label_col].values
    
    return X, y


def train_classical_models(X_train: np.ndarray, y_train: np.ndarray,
                          X_val: np.ndarray, y_val: np.ndarray,
                          feature_cols: List[str]) -> Dict:
    models = {}
    
    print("\n=== Training Random Forest ===")
    
    print("Training Random Forest...")
    rf = RandomForestIDS(n_estimators=100, max_depth=20, random_state=42)
    rf.train(X_train, y_train, X_val, y_val, tune_hyperparameters=False)
    models['RandomForest'] = rf
    rf.save(f"{MODELS_DIR}/random_forest.pkl")
    
    return models


def train_anomaly_models(X_train: np.ndarray, y_train: np.ndarray,
                        X_val: np.ndarray, y_val: np.ndarray) -> Dict:
    models = {}
    
    print("\n=== Training Isolation Forest ===")
    
    print("Training Isolation Forest...")
    iso_forest = IsolationForestIDS(contamination=0.1, random_state=42)
    iso_forest.train(X_train, y_train, X_val, y_val)
    models['IsolationForest'] = iso_forest
    iso_forest.save(f"{MODELS_DIR}/isolation_forest.pkl")
    
    return models


def evaluate_models(models: Dict, X_test: np.ndarray, y_test: np.ndarray,
                   evaluator: IDSEvaluator) -> Dict:
    results = {}
    
    print("\n=== Evaluating Models ===")
    print(f"Test set label distribution: {np.bincount(y_test.astype(int))}")
    print(f"Test set unique labels: {np.unique(y_test)}")
    
    for name, model in models.items():
        print(f"Evaluating {name}...")
        
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
        
        print(f"  Predictions distribution: {np.bincount(y_pred.astype(int))}")
        print(f"  Predictions unique: {np.unique(y_pred)}")
        
        metrics = evaluator.evaluate_binary(y_test, y_pred, y_proba)
        results[name] = metrics
        
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"  F1: {metrics['f1']:.4f}")
        print(f"  Confusion Matrix: {metrics['confusion_matrix']}")
    
    return results


def fault_injection_experiments(models: Dict, X_test: np.ndarray, y_test: np.ndarray,
                                feature_cols: List[str], evaluator: IDSEvaluator) -> Dict:
    print("\n=== Fault Injection Experiments ===")
    
    fault_injector = FaultInjector(random_state=42)
    fault_levels = [0.0, 0.1, 0.3]
    fault_types = [FaultType.RANDOM_CORRUPTION, FaultType.PAYLOAD_LOSS]
    
    results = {}
    
    for fault_level in fault_levels:
        results[f"{int(fault_level * 100)}%"] = {}
        
        for fault_type in fault_types:
            print(f"\nTesting {fault_type.value} at {int(fault_level * 100)}% fault level...")
            
            # Create DataFrame for fault injection
            test_df = pd.DataFrame(X_test, columns=feature_cols)
            test_df['binary_label'] = y_test
            
            # Inject faults
            corrupted_df = fault_injector.inject_faults(test_df, fault_type, fault_level)
            
            X_corrupted = corrupted_df[feature_cols].values
            y_corrupted = corrupted_df['binary_label'].values
            
            # Evaluate each model
            for name, model in models.items():
                try:
                    y_pred = model.predict(X_corrupted)
                    y_proba = model.predict_proba(X_corrupted) if hasattr(model, 'predict_proba') else None
                    
                    metrics = evaluator.evaluate_binary(y_corrupted, y_pred, y_proba)
                    
                    if name not in results[f"{int(fault_level * 100)}%"]:
                        results[f"{int(fault_level * 100)}%"][name] = {}
                    
                    results[f"{int(fault_level * 100)}%"][name][fault_type.value] = metrics
                    
                except Exception as e:
                    print(f"  Error evaluating {name}: {e}")
    
    return results


def analyze_feature_importance(models: Dict, feature_cols: List[str]) -> Dict:
    print("\n=== Feature Importance Analysis ===")
    
    importance_results = {}
    
    for name, model in models.items():
        if hasattr(model, 'get_feature_importance'):
            try:
                importances = model.get_feature_importance()
                importance_results[name] = {
                    'features': feature_cols,
                    'importances': importances.tolist()
                }
                
                # Get top features
                top_indices = np.argsort(importances)[::-1][:10]
                top_features = [feature_cols[i] for i in top_indices]
                print(f"{name} top features: {top_features[:5]}")
                
            except Exception as e:
                print(f"  Error getting importance for {name}: {e}")
    
    return importance_results


def create_sample_data() -> pd.DataFrame:
    n_samples = 10000
    
    data = {
        'timestamp': pd.date_range(start='2024-01-01', periods=n_samples, freq='1S'),
        'frame_len': np.random.randint(100, 1500, n_samples),
        'src_port': np.random.choice([1883, 8080, 443], n_samples),
        'dst_port': np.random.choice([1883, 8080, 443], n_samples),
        'mqtt.msgtype': np.random.choice(['PUBLISH', 'SUBSCRIBE', 'CONNECT'], n_samples),
        'mqtt.topic': np.random.choice(['sensor/temp', 'sensor/humidity', 'sensor/pressure'], n_samples),
        'mqtt.qos': np.random.choice([0, 1, 2], n_samples),
        'mqtt.payload_len': np.random.randint(0, 500, n_samples),
        'mqtt.retain': np.random.choice([0, 1], n_samples),
        'label': np.random.choice(['benign', 'DoS', 'BruteForce'], n_samples, p=[0.7, 0.2, 0.1])
    }
    
    return pd.DataFrame(data)


def train_model_func():
    print("=" * 60)
    print("IDS Training Pipeline (Using Raw Data)")
    print("=" * 60)
    
    # Load and preprocess data
    train_df, val_df, test_df = load_and_preprocess_data(DATA_DIR)
    
    # Extract features
    feature_extractor = MQTTFeatureExtractor()
    train_df, feature_cols = extract_features(train_df, feature_extractor, fit=True)
    val_df, _ = extract_features(val_df, feature_extractor, fit=False)
    test_df, _ = extract_features(test_df, feature_extractor, fit=False)
    
    print(f"\nExtracted {len(feature_cols)} features")
    
    # Prepare data
    X_train, y_train = prepare_data(train_df, feature_cols, 'binary_label')
    X_val, y_val = prepare_data(val_df, feature_cols, 'binary_label')
    X_test, y_test = prepare_data(test_df, feature_cols, 'binary_label')
    
    # Train models
    classical_models = train_classical_models(X_train, y_train, X_val, y_val, feature_cols)
    anomaly_models = train_anomaly_models(X_train, y_train, X_val, y_val)
    
    all_models = {**classical_models, **anomaly_models}
    
    # Evaluate models
    evaluator = IDSEvaluator()
    test_results = evaluate_models(all_models, X_test, y_test, evaluator)
    
    # Save results
    with open(f"{OUTPUT_DIR}/test_results.json", 'w') as f:
        json.dump(test_results, f, indent=2, default=str)
    
    # Fault injection experiments
    fault_results = fault_injection_experiments(all_models, X_test, y_test, feature_cols, evaluator)
    
    with open(f"{OUTPUT_DIR}/fault_injection_results.json", 'w') as f:
        json.dump(fault_results, f, indent=2, default=str)
    
    # Feature importance
    importance_results = analyze_feature_importance(all_models, feature_cols)
    
    with open(f"{OUTPUT_DIR}/feature_importance.json", 'w') as f:
        json.dump(importance_results, f, indent=2, default=str)
    
    # Visualizations
    print("\n=== Generating Visualizations ===")
    visualizer = IDSVisualizer(output_dir=PLOTS_DIR)
    
    # Feature distributions
    visualizer.plot_feature_distributions(test_df, feature_cols[:12], 'binary_label')
    
    # Confusion matrices
    for name, model in all_models.items():
        y_pred = model.predict(X_test)
        visualizer.plot_confusion_matrix(y_test, y_pred, title=f"{name} Confusion Matrix")
    
    # Model comparison
    visualizer.plot_model_comparison(test_results, 'f1')
    visualizer.plot_model_comparison(test_results, 'precision')
    visualizer.plot_model_comparison(test_results, 'recall')
    
    # Feature importance
    for name, imp_data in importance_results.items():
        visualizer.plot_feature_importance(
            imp_data['features'],
            np.array(imp_data['importances']),
            title=f"{name} Feature Importance"
        )
    
    # Summary dashboard
    summary_results = {
        'model_metrics': test_results,
        'fault_injection': fault_results,
        'feature_importance': importance_results.get('RandomForest', {})
    }
    visualizer.create_summary_dashboard(summary_results)
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print(f"Results saved to: {OUTPUT_DIR}/")
    print(f"Models saved to: {MODELS_DIR}/")
    print(f"Plots saved to: {PLOTS_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    import sys
    print("Script execution started (Raw Data Version)", file=sys.stderr, flush=True)
    sys.stdout.flush()
    try:
        train_model_func()
    except KeyboardInterrupt:
        print("\nInterrupted by user", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\nFATAL ERROR: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        import traceback
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)

