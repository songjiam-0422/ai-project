"""
Main script to run both centralized and federated training
and compare results
"""
import json
import os
from train_centralized import train_centralized_models
from train_federated import train_federated
from visualization import RULVisualizer
from config import OUTPUT_DIR, PLOTS_DIR


def compare_centralized_vs_federated():
    """Compare centralized and federated learning results"""
    
    print("=" * 60)
    print("Running Complete Training Pipeline")
    print("=" * 60)
    
    # Run centralized training
    print("\n" + "=" * 60)
    print("PART 1: Centralized Training")
    print("=" * 60)
    centralized_results = train_centralized_models()
    
    # Run federated training
    print("\n" + "=" * 60)
    print("PART 2: Federated Learning")
    print("=" * 60)
    federated_results = train_federated()
    
    # Compare results
    print("\n" + "=" * 60)
    print("COMPARISON: Centralized vs Federated")
    print("=" * 60)
    
    # Load results
    with open(os.path.join(OUTPUT_DIR, "centralized_results.json"), 'r') as f:
        centralized = json.load(f)
    
    with open(os.path.join(OUTPUT_DIR, "federated_results.json"), 'r') as f:
        federated = json.load(f)
    
    print("\nPerformance Comparison:")
    print("-" * 60)
    print(f"{'Model':<20} {'MAE':<12} {'RMSE':<12} {'R²':<12}")
    print("-" * 60)
    
    if "LSTM" in centralized:
        print(f"{'Centralized LSTM':<20} {centralized['LSTM']['metrics']['mae']:<12.4f} "
              f"{centralized['LSTM']['metrics']['rmse']:<12.4f} {centralized['LSTM']['metrics']['r2']:<12.4f}")
    
    if "metrics" in federated:
        print(f"{'Federated LSTM':<20} {federated['metrics']['mae']:<12.4f} "
              f"{federated['metrics']['rmse']:<12.4f} {federated['metrics']['r2']:<12.4f}")
    
    print("-" * 60)
    
    # Create comparison visualization
    visualizer = RULVisualizer()
    
    comparison_dict = {}
    if "LSTM" in centralized:
        comparison_dict["Centralized LSTM"] = centralized["LSTM"]["metrics"]
    if "metrics" in federated:
        comparison_dict["Federated LSTM"] = federated["metrics"]
    
    if comparison_dict:
        visualizer.plot_model_comparison(
            comparison_dict,
            save_path=os.path.join(PLOTS_DIR, "centralized_vs_federated.png")
        )
    
    # Save comparison
    comparison = {
        "centralized": centralized,
        "federated": federated,
        "summary": {
            "centralized_mae": centralized.get("LSTM", {}).get("metrics", {}).get("mae"),
            "federated_mae": federated.get("metrics", {}).get("mae"),
            "performance_gap": abs(
                centralized.get("LSTM", {}).get("metrics", {}).get("mae", 0) -
                federated.get("metrics", {}).get("mae", 0)
            )
        }
    }
    
    with open(os.path.join(OUTPUT_DIR, "comparison.json"), 'w') as f:
        json.dump(comparison, f, indent=2)
    
    print("\n" + "=" * 60)
    print("All training completed!")
    print("=" * 60)
    print(f"\nResults saved to: {OUTPUT_DIR}")
    print(f"Plots saved to: {PLOTS_DIR}")
    print(f"Models saved to: models/")


if __name__ == "__main__":
    compare_centralized_vs_federated()
