"""
GPU/MPS configuration for TensorFlow
Configures TensorFlow to use MPS (Metal Performance Shaders) on Apple Silicon
"""
import os
import tensorflow as tf


def configure_gpu():
    """
    Configure TensorFlow to use MPS (Metal Performance Shaders) on Apple Silicon
    or fall back to CPU if MPS is not available
    """
    # Check if running on macOS
    if hasattr(os, 'uname') and os.uname().sysname == 'Darwin':
        # Check TensorFlow version and MPS availability
        try:
            # TensorFlow 2.5+ supports MPS
            if hasattr(tf.config.experimental, 'list_physical_devices'):
                # List all available devices
                physical_devices = tf.config.list_physical_devices()
                
                # On macOS with TensorFlow 2.5+, MPS devices appear as 'GPU' devices
                # Check for GPU devices (which will be MPS on Apple Silicon)
                gpu_devices = tf.config.list_physical_devices('GPU')
                mps_devices = gpu_devices if gpu_devices else []
                
                # Also check device names for MPS
                if not mps_devices:
                    mps_devices = [d for d in physical_devices if 'GPU' in str(d) or 'MPS' in str(d)]
                
                if mps_devices:
                    print(f"✓ MPS (Metal Performance Shaders) available!")
                    print(f"  Using device: {mps_devices[0]}")
                    
                    # Enable memory growth to avoid allocating all GPU memory at once
                    try:
                        for device in mps_devices:
                            tf.config.experimental.set_memory_growth(device, True)
                    except:
                        pass  # Some TensorFlow versions don't support this for MPS
                    
                    return True
                else:
                    print("⚠ MPS not available, using CPU")
                    return False
            else:
                # Older TensorFlow version
                print("⚠ TensorFlow version may not support MPS, using CPU")
                return False
        except Exception as e:
            print(f"⚠ Error checking for MPS: {e}")
            print("  Falling back to CPU")
            return False
    else:
        # Not macOS, check for CUDA (NVIDIA GPU)
        try:
            gpus = tf.config.list_physical_devices('GPU')
            if gpus:
                print(f"✓ CUDA GPU available!")
                print(f"  Using device: {gpus[0]}")
                try:
                    for gpu in gpus:
                        tf.config.experimental.set_memory_growth(gpu, True)
                except:
                    pass
                return True
            else:
                print("⚠ No GPU available, using CPU")
                return False
        except Exception as e:
            print(f"⚠ Error checking for GPU: {e}")
            print("  Falling back to CPU")
            return False


def print_device_info():
    """Print information about available devices"""
    print("\n" + "=" * 60)
    print("Device Configuration")
    print("=" * 60)
    
    try:
        physical_devices = tf.config.list_physical_devices()
        print(f"\nAvailable devices:")
        for device in physical_devices:
            print(f"  - {device}")
        
        # Check TensorFlow version
        print(f"\nTensorFlow version: {tf.__version__}")
        
        # Check if MPS is available (macOS)
        if hasattr(os, 'uname') and os.uname().sysname == 'Darwin':
            print(f"Platform: macOS")
            # Try to detect MPS
            try:
                import platform
                if platform.processor() == 'arm':
                    print("  Apple Silicon detected - MPS should be available")
                else:
                    print("  Intel Mac detected - MPS not available")
            except:
                pass
        
    except Exception as e:
        print(f"Error getting device info: {e}")
    
    print("=" * 60 + "\n")


if __name__ == "__main__":
    # Test configuration
    print_device_info()
    configure_gpu()
