import argparse
import os
import subprocess

import numpy as np
import torch

from src.mlp import SimpleMLP, w1, b1, w2, b2, in_features, out_features, run_forward_and_time

# ---------------- Command-line arguments ----------------
parser = argparse.ArgumentParser(description="Run CUDA MLP and compare with PyTorch")
parser.add_argument("--B", type=int, default=128, help="Batch size")
parser.add_argument("--tileB", type=int, default=16384, help="Tile size for batch processing")
args = parser.parse_args()

B = args.B
tileB = args.tileB

# ---------------- Paths ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = os.path.join(BASE_DIR, "build")
WEIGHTS_PATH = os.path.join(BASE_DIR, "weights.bin")

# ---------------- Run CUDA binary ----------------
print("Running CUDA binary...")
subprocess.run(
    [
        "./main",
        "../data/weights.bin",
        "--outdir", "../data",
        "--time",
        "--B", str(B),
        "--tileB", str(tileB)
    ],
    cwd=BUILD_DIR,
    check=True
)

# ---------------- Load input and output ----------------
x_np = np.fromfile("data/input.bin", dtype=np.float32).reshape(B, in_features)
y_cuda_np = np.fromfile("data/output.bin", dtype=np.float32).reshape(B, out_features)

# ---------------- Forward through PyTorch ----------------
mlp = SimpleMLP(w1, b1, w2, b2).to("cuda").eval()
x_torch = torch.from_numpy(x_np).cuda()
y_torch = run_forward_and_time(B, timing=False, tileB=tileB)

# ---------------- Compare outputs ----------------
# Robust comparison of PyTorch and CUDA outputs:
# - Outputs can contain very large and near-zero values, so simple np.allclose may be misleading.
# - Print min/max absolute differences, max relative difference, and output ranges to give perspective.
# - Count elements exceeding combined absolute+relative tolerance to quantify practically significant deviations.
#   This is useful when np.allclose fails for very few elements that are otherwise negligible.

# ---------------- Compute differences ----------------
diff = np.abs(y_torch - y_cuda_np)
max_diff = diff.max()
min_diff = diff.min()
rel_diff = diff / (np.abs(y_cuda_np) + 1e-8)  # avoid division by zero

# ---------------- Output ranges ----------------
y_torch_min, y_torch_max = y_torch.min(), y_torch.max()
y_cuda_min, y_cuda_max = y_cuda_np.min(), y_cuda_np.max()

# ---------------- Summary print ----------------
print(f"PyTorch output range: [{y_torch_min:.2f}, {y_torch_max:.2f}]")
print(f"CUDA output range:    [{y_cuda_min:.2f}, {y_cuda_max:.2f}]")
print(f"Absolute difference range: [{min_diff:.6f}, {max_diff:.2f}]")
print(f"Max relative difference: {rel_diff.max():.2e}")
print(f"Outputs match within tolerance (atol=1e-2, rtol=1e-2)? "
      f"{'Yes' if np.allclose(y_torch, y_cuda_np, atol=1e-2, rtol=1e-2) else 'No'}")

# ---------------- Element-wise tolerance check ----------------
mask = diff > (1e-2 + 1e-2 * np.abs(y_cuda_np))
num_fail = np.sum(mask)
total = y_cuda_np.size
print(f"{num_fail}/{total} elements exceed tolerance ({num_fail/total*100:.5f}%)")


# ---------------- Timing ----------------
run_forward_and_time(B, timing=True, tileB=tileB)
