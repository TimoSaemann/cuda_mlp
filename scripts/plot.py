import matplotlib.pyplot as plt
import numpy as np

# -----------------------------
# Example data — replace with your own measurements
# -----------------------------
batch_sizes = np.array([128, 256, 512, 1024, 2048, 4096, 8192, 16536, 32768, 65536, 131072, 262144])

# PyTorch vs CUDA runtimes in milliseconds
pytorch_time = np.array([1.01, 1.6, 2.62, 5.51, 10.57, 20.72, 39.84, 76.89, 153.14, 308.51, 609.55, 1226.38])
cuda_time    = np.array([0.7, 1.06, 1.95, 3.61, 6.61, 11.9, 23.6, 44.2, 87.92, 175.85, 348.53, 707.58])

# PyTorch vs CUDA VRAM usage in GB
pytorch_vram = np.array([1.6, 1.7, 1.7, 1.8, 2.0, 2.3, 3.0, 4.4, 5.2, 6.7, 9.8, 16.0])
cuda_vram    = np.array([2.7, 2.7, 2.7, 2.7, 2.8, 2.8, 2.9, 3.1, 3.7, 4.7, 6.7, 10.8])

# -----------------------------
# Create figure
# -----------------------------
plt.figure(figsize=(10, 6))
plt.suptitle("PyTorch vs Custom CUDA Performance and VRAM Usage", fontsize=16, weight='bold')

# ----- (1) Runtime plot -----
ax1 = plt.subplot(2, 1, 1)
ax1.plot(batch_sizes, pytorch_time, marker='o', label="PyTorch Runtime", color='tab:blue')
ax1.plot(batch_sizes, cuda_time, marker='s', label="CUDA Runtime", color='tab:orange')

ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_ylabel("Runtime (ms)", fontsize=12)
ax1.grid(True, which='both', linestyle='--', alpha=0.4)
ax1.legend()
ax1.set_title("Forward Runtime vs Batch Size")

# ----- (2) VRAM plot -----
ax2 = plt.subplot(2, 1, 2)
ax2.plot(batch_sizes, pytorch_vram, marker='o', label="PyTorch VRAM", color='tab:green')
ax2.plot(batch_sizes, cuda_vram, marker='s', label="CUDA VRAM", color='tab:red')

ax2.set_xscale('log')
ax2.set_xlabel("Batch Size", fontsize=12)
ax2.set_ylabel("Peak VRAM (GB)", fontsize=12)
ax2.grid(True, which='both', linestyle='--', alpha=0.4)
ax2.legend()
ax2.set_title("GPU Memory Usage vs Batch Size")

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("pytorch_vs_cuda_runtime.png", dpi=300, bbox_inches="tight")
plt.show()
