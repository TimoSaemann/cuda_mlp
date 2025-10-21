import numpy as np

in_features = 4096
hidden_features = 16384
out_features = 4096

scale = 0.00001

num_floats = in_features * hidden_features + hidden_features + hidden_features * out_features + out_features
weights = np.random.randn(num_floats).astype(np.float32) * scale
weights.tofile("../data/weights.bin")
print("weights.bin created with", num_floats, "floats")
