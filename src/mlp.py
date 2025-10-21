import os

import numpy as np
import torch
from torch.utils.benchmark import Timer


# -----------------------
# MLP dimensions
in_features = 4096
hidden_features = 16384
out_features = 4096

# -----------------------
# Current file directory (src/)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Path to data folder (one level up from src/)
DATA_DIR = os.path.join(BASE_DIR, "..", "data")

# Load weights
WEIGHTS_PATH = os.path.join(DATA_DIR, "weights.bin")
weights = np.fromfile(WEIGHTS_PATH, dtype=np.float32)

# Slice arrays the same way as in C++ code
w1 = torch.from_numpy(weights[:in_features * hidden_features].reshape(hidden_features, in_features))
b1 = torch.from_numpy(weights[in_features * hidden_features:in_features * hidden_features + hidden_features])
w2 = torch.from_numpy(weights[in_features * hidden_features + hidden_features:
                             in_features * hidden_features + hidden_features + hidden_features * out_features]
                      .reshape(out_features, hidden_features))
b2 = torch.from_numpy(weights[-out_features:])

# -----------------------
# Create PyTorch MLP
class SimpleMLP(torch.nn.Module):
    def __init__(self, w1, b1, w2, b2):
        super().__init__()
        self.linear1 = torch.nn.Linear(in_features, hidden_features)
        self.linear2 = torch.nn.Linear(hidden_features, out_features)

        # Load weights
        self.linear1.weight.data = w1
        self.linear1.bias.data = b1
        self.linear2.weight.data = w2
        self.linear2.bias.data = b2

    def forward(self, x):
        x = self.linear1(x)
        x = torch.relu(x)
        x = self.linear2(x)
        return x


def run_forward_and_time(batch_size, timing=True, tileB=None):
    """Create example input, run forward pass (optionally tiled), optionally time it."""
    mlp = SimpleMLP(w1, b1, w2, b2).to("cuda").eval()
    # mlp = torch.compile(mlp_init)
    x = torch.arange(batch_size * in_features, dtype=torch.float32).reshape(batch_size, in_features) * 0.1
    x = x.to("cuda").contiguous()
    y = torch.empty((batch_size, out_features), device=x.device, dtype=x.dtype)

    def forward_fn():
        if tileB is None:
            return mlp(x)
        else:
            with torch.no_grad():
                for start in range(0, batch_size, tileB):
                    end = min(start + tileB, batch_size)
                    x_tile = x[start:end].contiguous()
                    y[start:end] = mlp(x_tile)

            return y
    # ---------------- Warmup ----------------
    if timing:
        for _ in range(5):
            _ = forward_fn()

        # ---------------- Timing ----------------
        with torch.no_grad():
            torch.cuda.synchronize()
            t = Timer(
                stmt="forward_fn()",
                globals={"forward_fn": forward_fn},
            )
            m = t.timeit(50)
            avg_ms = m.mean * 1000  # convert seconds → milliseconds
            print(f"[PyTorch] Average forward time over 50 runs: {avg_ms:.6f} ms")

    # ---------------- Compute Output ----------------
    with torch.no_grad():
        y = forward_fn().cpu().numpy()

    return y


if __name__ == "__main__":
    # Run timing only if the file is executed directly
    run_forward_and_time(16384, timing=True, tileB=16384)
