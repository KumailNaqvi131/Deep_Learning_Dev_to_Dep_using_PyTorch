"""
Chapter 3 — It starts with a tensor
Topic 5: The tensor API (book section 3.6)

Most operations exist both as a function in the `torch` module and as a method on
the tensor; the two are equivalent. The docs group them as: creation, indexing/slicing,
math (pointwise, reductions, comparisons, spectral...), random sampling, serialization,
parallelism.

Run:
    python 05_tensor_api.py
"""

import torch

torch.manual_seed(0)
a = torch.ones(3, 2)

# Function vs method: same result
a_t = torch.transpose(a, 0, 1)
a_t2 = a.transpose(0, 1)
print("torch.transpose:", tuple(a_t.shape), "  a.transpose:", tuple(a_t2.shape))

# Creation ops
print("\nCreation:")
print("  zeros      ", torch.zeros(2, 3).tolist())
print("  arange     ", torch.arange(0, 10, 3).tolist())
print("  linspace   ", torch.linspace(0, 1, 5).tolist())
print("  eye        ", torch.eye(2).tolist())
print("  full       ", torch.full((2,), 7.0).tolist())

# Pointwise ops
x = torch.tensor([-1.0, 0.0, 2.0])
print("\nPointwise:  abs", x.abs().tolist(), " exp", [round(v, 3) for v in x.exp().tolist()],
      " clamp(0,1)", x.clamp(0, 1).tolist())

# Reductions
m = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print("Reductions: sum", m.sum().item(), " mean(dim=0)", m.mean(0).tolist(),
      " max(dim=1)", m.max(dim=1).values.tolist(), " std", round(m.std().item(), 3))

# Comparisons
print("Comparison: eq", torch.eq(m, 2).tolist(), " argmax(dim=1)", m.argmax(1).tolist())

# Random sampling
print("Random:     rand", [round(v, 3) for v in torch.rand(3).tolist()],
      " randn", [round(v, 3) for v in torch.randn(3).tolist()],
      " randint", torch.randint(0, 10, (3,)).tolist(), " randperm", torch.randperm(5).tolist())

# Matrix maths
print("BLAS/LAPACK: m @ m.T =", (m @ m.T).tolist())

# In-place versions end with an underscore and modify the tensor itself
a = torch.ones(3)
a.zero_()
print("\nIn-place a.zero_():", a)
