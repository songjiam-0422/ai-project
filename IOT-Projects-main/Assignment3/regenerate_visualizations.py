"""
Regenerate visualizations from existing trained models.
This script loads pre-trained models and regenerates all visualizations
without retraining.
"""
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
from evaluator import IDSEvaluator
from visualization import IDSVisualizer


def load_models_and_data(models_dir: str, output_dir: str, data_dir: str) -> Tuple[Dict, pd.DataFrame, List[str], np.ndarray, np.ndarray]:
    """Load models, preprocessor, feature extractor, and test data."""
    print(f"\nLoading models from {models_dir}...")
    
    # Load preprocessor
    with open(f"{models_dir}/preprocessor.pkl", 'rb') as f:
        preprocessor = pickle.load(f)
    
    # Load feature extractor
    with open(f"{models_dir}/feature_extractor.pkl", 'rb') as f:
        feature_extractor = pickle.load(f)
    
    # Load feature list
    with open(f"{output_dir}/feature_list.json", 'r') as f:
        feature_data = json.load(f)
        feature_cols = feature_data['features']
    
    # Load data
    print("Loading and preprocessing data...")
    loader = MQTTDataLoader(data_dir)
    
    try:
        df = loader.load_preprocessed_data()
        print(f"Loaded preprocessed data: {len(df)} records")
    except:
        try:
            df = loader.load_raw_data()
            print(f"Loaded raw data: {len(df)} records")
        except Exception as e:
            print(f"Error loading data: {e}")
            raise
    
    # Preprocess (using existing preprocessor)
    df = preprocessor.preprocess(df, fit=False)
    
    # Time-aware split
    train_df, val_df, test_df = preprocessor.time_aware_split(df)
    print(f"Test set: {len(test_df)} records")
    
    # Extract features
    test_df = feature_extractor.extract_all_features(test_df)
    
    # Prepare data
    X_test = test_df[feature_cols].values
    y_test = test_df['binary_label'].values
    
    # Load models
    models = {}
    
    # Load Random Forest
    try:
        rf = RandomForestIDS()
        rf.load(f"{models_dir}/random_forest.pkl")
        models['RandomForest'] = rf
        print("Loaded RandomForest model")
    except Exception as e:
        print(f"Warning: Could not load RandomForest: {e}")
    
    # Load Isolation Forest
    try:
        # Try loading the pickle file - it might be saved as dict or full object
        with open(f"{models_dir}/isolation_forest.pkl", 'rb') as f:
            data = pickle.load(f)
        
        iso_forest = IsolationForestIDS()
        if isinstance(data, dict):
            iso_forest.model = data.get('model')
            iso_forest.name = data.get('name', 'IsolationForest')
            iso_forest.is_fitted = data.get('is_fitted', False)
            # Try to get scaler if it was saved
            if 'scaler' in data:
                iso_forest.scaler = data['scaler']
            elif hasattr(iso_forest, 'scaler'):
                # If scaler not saved, we need to refit it (but we can't without training data)
                # This is a limitation - scaler should have been saved
                print("Warning: Scaler not found in saved model. Model may not work correctly.")
        else:
            # If entire object was pickled directly
            iso_forest = data
        
        models['IsolationForest'] = iso_forest
        print("Loaded IsolationForest model")
    except Exception as e:
        print(f"Warning: Could not load IsolationForest: {e}")
    
    return models, test_df, feature_cols, X_test, y_test


def regenerate_visualizations(models_dir: str, output_dir: str, plots_dir: str, data_dir: str):
    """Regenerate all visualizations for a set of models."""
    print("=" * 60)
    print(f"Regenerating Visualizations")
    print(f"Models: {models_dir}")
    print(f"Plots: {plots_dir}")
    print("=" * 60)
    
    # Load models and data
    models, test_df, feature_cols, X_test, y_test = load_models_and_data(
        models_dir, output_dir, data_dir
    )
    
    if not models:
        print("No models loaded. Skipping visualizations.")
        return
    
    # Evaluate models
    print("\n=== Evaluating Models ===")
    evaluator = IDSEvaluator()
    test_results = {}
    
    for name, model in models.items():
        print(f"Evaluating {name}...")
        
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
        
        metrics = evaluator.evaluate_binary(y_test, y_pred, y_proba)
        test_results[name] = metrics
        
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"  F1: {metrics['f1']:.4f}")
    
    # Load feature importance if available
    importance_results = {}
    try:
        with open(f"{output_dir}/feature_importance.json", 'r') as f:
            importance_data = json.load(f)
            importance_results = importance_data
    except:
        print("Warning: Could not load feature importance data")
        # Try to extract from models
        for name, model in models.items():
            if hasattr(model, 'get_feature_importance'):
                try:
                    importances = model.get_feature_importance()
                    importance_results[name] = {
                        'features': feature_cols,
                        'importances': importances.tolist()
                    }
                except:
                    pass
    
    # Generate visualizations
    print("\n=== Generating Visualizations ===")
    visualizer = IDSVisualizer(output_dir=plots_dir)
    
    # Feature distributions
    print("Generating feature distributions...")
    visualizer.plot_feature_distributions(test_df, feature_cols[:12], 'binary_label')
    
    # Confusion matrices
    print("Generating confusion matrices...")
    for name, model in models.items():
        y_pred = model.predict(X_test)
        visualizer.plot_confusion_matrix(y_test, y_pred, title=f"{name} Confusion Matrix")
    
    # Model comparison
    print("Generating model comparison plots...")
    visualizer.plot_model_comparison(test_results, 'f1')
    visualizer.plot_model_comparison(test_results, 'precision')
    visualizer.plot_model_comparison(test_results, 'recall')
    
    # Feature importance
    print("Generating feature importance plots...")
    for name, imp_data in importance_results.items():
        visualizer.plot_feature_importance(
            imp_data['features'],
            np.array(imp_data['importances']),
            title=f"{name} Feature Importance"
        )
    
    # Summary dashboard
    print("Generating summary dashboard...")
    summary_results = {
        'model_metrics': test_results,
        'feature_importance': importance_results.get('RandomForest', {})
    }
    
    # Try to load fault injection results if available
    try:
        with open(f"{output_dir}/fault_injection_results.json", 'r') as f:
            summary_results['fault_injection'] = json.load(f)
    except:
        pass
    
    visualizer.create_summary_dashboard(summary_results)
    
    print("\n" + "=" * 60)
    print("Visualization regeneration complete!")
    print(f"Plots saved to: {plots_dir}/")
    print("=" * 60)


def main():
    """Regenerate visualizations for both normal and raw models."""
    DATA_DIR = "data"
    
    # Normal models
    print("\n" + "=" * 60)
    print("REGENERATING VISUALIZATIONS FOR NORMAL MODELS")
    print("=" * 60)
    regenerate_visualizations(
        models_dir="models",
        output_dir="output",
        plots_dir="plots",
        data_dir=DATA_DIR
    )
    
    # Raw models
    print("\n" + "=" * 60)
    print("REGENERATING VISUALIZATIONS FOR RAW MODELS")
    print("=" * 60)
    regenerate_visualizations(
        models_dir="models_raw",
        output_dir="output_raw",
        plots_dir="plots_raw",
        data_dir=DATA_DIR
    )
    
    print("\n" + "=" * 60)
    print("ALL VISUALIZATIONS REGENERATED!")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"\nERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()

