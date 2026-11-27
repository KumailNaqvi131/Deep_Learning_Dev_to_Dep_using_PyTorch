"""
Chapter 3 — It starts with a tensor
Topic 7: Tensor metadata: size, offset and stride (book section 3.8)

How a tensor finds element [i, j] in its storage:

    position = storage_offset + stride[0] * i + stride[1] * j

Changing only this metadata (not the data) gives us free views: slicing, transposing...

Run:
    python 07_size_offset_stride.py
"""

import torch

points = torch.tensor([[4.0, 1.0], [5.0, 3.0], [2.0, 1.0]])

# 3.8.1 Views of another tensor's storage ------------------------------------------------------
second_point = points[1]
print("points.stride()              :", points.stride())   # (2, 1): next row = +2, next column = +1
print("second_point.storage_offset():", second_point.storage_offset())  # skips the first point
print("second_point.size()          :", second_point.size())
print("second_point.stride()        :", second_point.stride())

# A view shares memory: changing it changes the original
second_point[0] = 10.0
print("after second_point[0] = 10   :", points.tolist())

# Use clone() to get an independent copy
points = torch.tensor([[4.0, 1.0], [5.0, 3.0], [2.0, 1.0]])
second_point = points[1].clone()
second_point[0] = 10.0
print("with clone(), points unchanged:", points.tolist())

# 3.8.2 Transposing without copying ---------------------------------------------------------------
points_t = points.t()
print("\npoints.t():", points_t.tolist())
print("same storage? ", points.untyped_storage().data_ptr() == points_t.untyped_storage().data_ptr())
print("strides       ", points.stride(), "->", points_t.stride(), "(just swapped)")

# 3.8.3 Transposing in higher dimensions ------------------------------------------------------------
some_t = torch.ones(3, 4, 5)
transpose_t = some_t.transpose(0, 2)
print("\n3D:", some_t.shape, some_t.stride(), "-> transpose(0,2):", transpose_t.shape, transpose_t.stride())

# 3.8.4 Contiguous tensors ---------------------------------------------------------------------------
print("\npoints.is_contiguous()  :", points.is_contiguous())
print("points_t.is_contiguous():", points_t.is_contiguous())
points_t_cont = points_t.contiguous()            # copies data into a new, row-ordered storage
print("after .contiguous()     :", points_t_cont.is_contiguous(), points_t_cont.stride())

# Why it matters: view() needs contiguous memory, reshape() copies if it must
try:
    points_t.view(-1)
except RuntimeError as e:
    print("points_t.view(-1) fails :", str(e)[:70], "...")
print("points_t.reshape(-1)    :", points_t.reshape(-1).tolist())
