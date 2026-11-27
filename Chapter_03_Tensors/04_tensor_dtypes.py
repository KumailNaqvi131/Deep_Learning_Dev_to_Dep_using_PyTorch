"""
Chapter 3 — It starts with a tensor
Topic 4: Tensor element types (book section 3.5)

Every tensor has a single `dtype` for all its elements. Defaults:
  * float32 for real numbers (enough precision for neural networks, half the memory of float64)
  * int64 for integer tensors (e.g. indices)
  * bool for comparison results (masks)

Run:
    python 04_tensor_dtypes.py
"""

import torch

# Specifying the dtype at creation ---------------------------------------------------------
double_points = torch.ones(10, 2, dtype=torch.double)
short_points = torch.tensor([[1, 2], [3, 4]], dtype=torch.short)
print("double_points.dtype :", double_points.dtype)
print("short_points.dtype  :", short_points.dtype)

# Default dtypes
print("torch.tensor([1.0]).dtype :", torch.tensor([1.0]).dtype)
print("torch.tensor([1]).dtype   :", torch.tensor([1]).dtype)
print("(tensor > 0).dtype        :", (torch.tensor([1.0, -1.0]) > 0).dtype)

# Converting: methods or .to() -----------------------------------------------------------------
double_points = torch.zeros(10, 2).double()
short_points = torch.ones(10, 2).short()
print("\n.double() / .short()      :", double_points.dtype, short_points.dtype)
double_points = torch.zeros(10, 2).to(torch.double)
short_points = torch.ones(10, 2).to(dtype=torch.short)
print(".to(...)                  :", double_points.dtype, short_points.dtype)

# Mixed-type operations are promoted to the larger type
points_64 = torch.rand(5, dtype=torch.double)
points_short = points_64.to(torch.short)
print("double * short ->", (points_64 * points_short).dtype)

# Memory per element
print("\nBytes per element:")
for dt in (torch.float64, torch.float32, torch.float16, torch.bfloat16, torch.int64,
           torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool):
    print(f"  {str(dt):15s} {torch.tensor([], dtype=dt).element_size()}")

# float16 loses precision quickly -- the reason float32 is the default
x = torch.tensor(1000.1)
print("\n1000.1 as float32:", x.item(), "  as float16:", x.half().item())
