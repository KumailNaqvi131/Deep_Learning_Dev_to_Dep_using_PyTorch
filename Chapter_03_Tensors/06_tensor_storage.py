"""
Chapter 3 — It starts with a tensor
Topic 6: Tensors are views of storage (book section 3.7)

A tensor's numbers live in a *storage*: one contiguous 1D block of memory. The tensor
is a view on it that knows how to map (row, column, ...) to a position in that block.
Several tensors can share the same storage, which makes many operations free.

Run:
    python 06_tensor_storage.py
"""

import torch

points = torch.tensor([[4.0, 1.0], [5.0, 3.0], [2.0, 1.0]])

# 3.7.1 Indexing into storage -------------------------------------------------------------
# The 3x2 tensor is stored as 6 consecutive floats (row by row)
storage = points.untyped_storage()           # raw bytes; the book's .storage() is deprecated
print("storage size in bytes :", storage.nbytes(), "=", points.numel(), "floats x 4 bytes")
flat = torch.tensor([], dtype=points.dtype).set_(storage)   # view the storage as a 1D float tensor
print("storage as 1D floats  :", flat.tolist())
print("flat[1] == points[0,1]:", flat[1].item(), "==", points[0, 1].item())

# Changing the storage changes the tensor (they share memory)
flat[0] = 2.0
print("after flat[0] = 2     :\n", points)

# 3.7.2 In-place operations: methods ending in "_" ------------------------------------------
a = torch.ones(3, 2)
a.zero_()                           # modifies `a`, returns it
print("\na.zero_():\n", a)

b = torch.ones(3, 2)
c = b.add(1)                        # returns a NEW tensor
b.add_(1)                           # modifies b in place
print("b.add(1) is new memory:", c.data_ptr() != b.data_ptr(), "| b after add_:", b[0].tolist())
