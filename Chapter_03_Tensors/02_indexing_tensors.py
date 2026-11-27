"""
Chapter 3 — It starts with a tensor
Topic 2: Indexing tensors (book section 3.3)

Tensors use the same range-indexing ("slicing") syntax as Python lists, extended to
every dimension, plus `None` to add a dimension of size 1.

Run:
    python 02_indexing_tensors.py
"""

import torch

some_list = list(range(6))
print("list slicing:")
print("  some_list[:]     ", some_list[:])       # all elements
print("  some_list[1:4]   ", some_list[1:4])     # from element 1 inclusive to 4 exclusive
print("  some_list[1:]    ", some_list[1:])      # from element 1 to the end
print("  some_list[:4]    ", some_list[:4])      # from the start to element 4 exclusive
print("  some_list[:-1]   ", some_list[:-1])     # all but the last element
print("  some_list[1:4:2] ", some_list[1:4:2])   # from 1 to 4 in steps of 2

points = torch.tensor([[4.0, 1.0], [5.0, 3.0], [2.0, 1.0]])
print("\npoints:\n", points)
print("points[1:]       all rows after the first, all columns:\n", points[1:])
print("points[1:, :]    same thing, explicit:\n", points[1:, :])
print("points[1:, 0]    rows after the first, first column:", points[1:, 0])
print("points[None]     adds a dimension of size 1 ->", tuple(points[None].shape))

# Boolean masks and integer lists ("advanced indexing")
print("\npoints[points[:, 1] > 1]  rows whose y > 1:\n", points[points[:, 1] > 1])
print("points[[0, 2]]  rows 0 and 2:\n", points[[0, 2]])

# Negative indexes count from the end
print("points[-1]  last row:", points[-1])
