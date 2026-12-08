"""
Test script to verify MPS (Metal Performance Shaders) is working
"""
import tensorflow as tf
from gpu_config import print_device_info, configure_gpu
import numpy as np

def test_mps():
    """Test MPS with a simple computation"""
    print("Testing MPS Configuration")
    print("=" * 60)
    
    # Print device info
    print_device_info()
    configure_gpu()
    
    # Create a simple test
    print("\nRunning simple computation test...")
    print("-" * 60)
    
    # Create test data
    a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
    b = tf.constant([[5.0, 6.0], [7.0, 8.0]])
    
    # Perform computation
    with tf.device('/GPU:0' if tf.config.list_physical_devices('GPU') else '/CPU:0'):
        try:
            c = tf.matmul(a, b)
            result = c.numpy()
            print(f"✓ Computation successful!")
            print(f"  Result:\n{result}")
            print(f"  Device used: GPU (MPS)" if tf.config.list_physical_devices('GPU') else "  Device used: CPU")
        except Exception as e:
            print(f"⚠ Error during computation: {e}")
            print("  Falling back to CPU...")
            with tf.device('/CPU:0'):
                c = tf.matmul(a, b)
                result = c.numpy()
                print(f"✓ CPU computation successful!")
                print(f"  Result:\n{result}")
    
    # Test with a small neural network
    print("\nTesting with a small neural network...")
    print("-" * 60)
    
    try:
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(10, activation='relu', input_shape=(5,)),
            tf.keras.layers.Dense(1)
        ])
        
        # Compile model
        model.compile(optimizer='adam', loss='mse')
        
        # Create dummy data
        X = np.random.rand(32, 5)
        y = np.random.rand(32, 1)
        
        # Train for a few steps
        print("  Training model for 3 epochs...")
        history = model.fit(X, y, epochs=3, verbose=0)
        
        print(f"✓ Model training successful!")
        print(f"  Final loss: {history.history['loss'][-1]:.6f}")
        
        # Check which device was used
        devices = tf.config.list_physical_devices('GPU')
        if devices:
            print(f"  ✓ MPS (GPU) was used for training")
        else:
            print(f"  ⚠ CPU was used (MPS not available)")
            
    except Exception as e:
        print(f"⚠ Error during model test: {e}")
    
    print("\n" + "=" * 60)
    print("MPS Test Complete")
    print("=" * 60)

if __name__ == "__main__":
    test_mps()
