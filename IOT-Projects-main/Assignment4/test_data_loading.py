"""
Quick test script to verify data loading works correctly
"""
from data_loader import CMAPSSDataLoader
from config import RAW_DATA_DIR

def test_data_loading():
    """Test that data loads correctly"""
    print("Testing data loading...")
    print(f"Data directory: {RAW_DATA_DIR}")
    
    loader = CMAPSSDataLoader()
    
    # Load training data
    print("\n1. Loading training data...")
    train_data = loader.load_train_data()
    print(f"   Shape: {train_data.shape}")
    print(f"   Columns: {list(train_data.columns[:5])}... (showing first 5)")
    print(f"   Unique engines: {train_data['unit'].nunique()}")
    print(f"   Sample data:\n{train_data.head(3)}")
    
    # Load test data
    print("\n2. Loading test data...")
    test_data = loader.load_test_data()
    print(f"   Shape: {test_data.shape}")
    print(f"   Unique engines: {test_data['unit'].nunique()}")
    
    # Load RUL labels
    print("\n3. Loading RUL labels...")
    rul_labels = loader.load_rul_labels()
    print(f"   Shape: {rul_labels.shape}")
    print(f"   Sample RUL values:\n{rul_labels.head(10)}")
    
    print("\n✓ Data loading test passed!")

if __name__ == "__main__":
    test_data_loading()
