# testing tensorflow 
import tensorflow as tf
import numpy as np
import librosa

print("TensorFlow version:", tf.__version__)
print("NumPy version:", np.__version__)
print("Librosa version:", librosa.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))