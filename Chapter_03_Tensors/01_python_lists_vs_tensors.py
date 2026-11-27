"""
Chapter 3 — It starts with a tensor
Topic 1: From Python lists to PyTorch tensors (book sections 3.1-3.2)

Deep learning turns every input (images, text, sound...) into floating-point numbers
and stores them in *tensors*: multidimensional arrays. Unlike Python lists, tensors
store numbers contiguously in memory as unboxed C numbers, so maths on them is fast.

Run:
    python 01_python_lists_vs_tensors.py
"""

import time

import torch

# 3.2.1 Python lists: each element is a separate boxed Python object ---------------------
a = [1.0, 2.0, 1.0]
print("list a[0]       :", a[0])
a[2] = 3.0
print("modified list   :", a)

# 3.2.2 Constructing our first tensors -------------------------------------------------------
a = torch.ones(3)              # 1D tensor of size 3 filled with 1.0
print("\ntorch.ones(3)   :", a)
print("a[1]            :", a[1], "-> float(a[1]) =", float(a[1]))
a[2] = 2.0
print("after a[2] = 2  :", a)

# 3.2.3 The essence of tensors: storing 2D points ----------------------------------------------
# Three triangle corners (x, y). Option 1: a flat 1D tensor, x and y interleaved
points = torch.zeros(6)
points[0], points[1] = 4.0, 1.0
points[2], points[3] = 5.0, 3.0
points[4], points[5] = 2.0, 1.0
print("\nflat points     :", points)
print("first point     :", float(points[0]), float(points[1]))

# Option 2: a 2D tensor, one row per point (much clearer)
points = torch.tensor([[4.0, 1.0], [5.0, 3.0], [2.0, 1.0]])
print("2D points       :\n", points)
print("shape           :", points.shape)        # 3 points x 2 coordinates
print("points[0, 1]    :", points[0, 1])        # y coordinate of the first point
print("points[0]       :", points[0])           # first point (a view, not a copy)

print("torch.zeros(3, 2):\n", torch.zeros(3, 2))

# Why tensors are faster than lists --------------------------------------------------------------
n = 1_000_000
py_list = [float(i) for i in range(n)]
tensor = torch.arange(n, dtype=torch.float32)

t0 = time.perf_counter()
py_result = [x * 2 + 1 for x in py_list]
t_list = time.perf_counter() - t0

t0 = time.perf_counter()
t_result = tensor * 2 + 1                       # one vectorised operation
t_tensor = time.perf_counter() - t0

print(f"\n{n:,} multiply-adds: list {t_list * 1000:.1f} ms, tensor {t_tensor * 1000:.2f} ms "
      f"(~{t_list / max(t_tensor, 1e-9):.0f}x faster)")
assert py_result[123] == t_result[123].item()
