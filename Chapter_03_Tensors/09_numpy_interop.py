"""
Chapter 3 — It starts with a tensor
Topic 9: NumPy interoperability (book section 3.10)

`tensor.numpy()` and `torch.from_numpy(array)` convert without copying: both objects
share the same memory, so changing one changes the other.

Run:
    python 09_numpy_interop.py
"""

import numpy as np
import torch

points = torch.ones(3, 4)
points_np = points.numpy()                 # no copy: shares the tensor's storage
print("points.numpy():\n", points_np, points_np.dtype)

points_np[0, 0] = 42.0
print("changing the array changes the tensor:", points[0, 0].item())

array = np.arange(6, dtype=np.float64).reshape(2, 3)
tensor = torch.from_numpy(array)           # no copy either
print("\ntorch.from_numpy(array):\n", tensor)
print("dtype is kept (float64!):", tensor.dtype, "-> use .float() for float32")

# torch.tensor(array) DOES copy
copied = torch.tensor(array)
array[0, 0] = -1
print("from_numpy sees the change:", tensor[0, 0].item(), "| torch.tensor copy does not:", copied[0, 0].item())

# GPU tensors must be moved to the CPU first
if torch.cuda.is_available():
    gpu = torch.ones(2, device="cuda")
    print("GPU tensor -> numpy:", gpu.cpu().numpy())

# Tensors that require gradients need .detach() first
w = torch.ones(2, requires_grad=True)
print("detach().numpy():", w.detach().numpy())
