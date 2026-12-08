import pandas as pd
import sys
from pathlib import Path

from realtime_detector import RealTimeIDSDetector
from csv_storage import CSVStorage

MODELS_DIR = "models_raw"  # Use raw models directory
OUTPUT_CSV = "realtime_predictions_raw.csv"  # Different output file


def main():
    if len(sys.argv) < 2:
        print("Usage: python run_realtime_detection_raw.py <input_csv> [model_name]")
        print("Example: python run_realtime_detection_raw.py test_data.csv RandomForest")
        sys.exit(1)
    
    input_csv = f"/Users/petralinaru/Desktop/Master DS/An2/IOT/Assigment3/data/Test_Data/{sys.argv[1]}"
    model_name = sys.argv[2] if len(sys.argv) > 2 else "Random Forest"
    
    # Model paths - using raw models directory
    # Handle both "RandomForest" and "Random Forest" formats
    model_file_name = model_name.lower().replace(' ', '_')
    # Map common variations to actual file names
    model_mapping = {
        'randomforest': 'random_forest',
        'isolationforest': 'isolation_forest',
        'random_forest': 'random_forest',
        'isolation_forest': 'isolation_forest'
    }
    model_file_name = model_mapping.get(model_file_name, model_file_name)
    model_path = f"{MODELS_DIR}/{model_file_name}.pkl"
    preprocessor_path = f"{MODELS_DIR}/preprocessor.pkl"
    feature_extractor_path = f"{MODELS_DIR}/feature_extractor.pkl"
    
    print(f"Loading model (Raw Data Version): {model_name}")
    print(f"Input CSV: {input_csv}")
    print(f"Models directory: {MODELS_DIR}")
    
    # Initialize detector
    try:
        detector = RealTimeIDSDetector(model_path, preprocessor_path, feature_extractor_path)
    except Exception as e:
        print(f"Error loading detector: {e}")
        print("Make sure models are trained first (run train_models_raw.py)")
        sys.exit(1)
    
    # Initialize storage
    storage = CSVStorage(OUTPUT_CSV)
    
    # Replay and detect
    print("Starting real-time detection (Raw Data Models)...")
    prediction_count = 0
    
    try:
        for prediction in detector.replay_from_csv(input_csv):
            storage.save(prediction)
            prediction_count += 1
            
            if prediction_count % 100 == 0:
                print(f"Processed {prediction_count} records...")
                print(f"  Latest: Label={prediction['predicted_label']}, "
                      f"Confidence={prediction['confidence']:.3f}")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    print(f"\nDetection complete!")
    print(f"Total predictions: {prediction_count}")
    print(f"Results saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()

