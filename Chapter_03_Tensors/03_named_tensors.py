"""
Chapter 3 — It starts with a tensor
Topic 3: Named tensors (book section 3.4)

Problem: as tensors get more dimensions, it's easy to forget which dimension is
which. Example: converting an RGB image to greyscale with per-channel weights.

We solve it three ways:
  1. index arithmetic with negative dims and broadcasting (works for any batch shape)
  2. einsum with letters for dimensions
  3. named tensors (an experimental PyTorch feature, as the book warns)

Run:
    python 03_named_tensors.py
"""

import warnings

import torch

warnings.filterwarnings("ignore", message="Named tensors")   # it's still a prototype feature

img_t = torch.randn(3, 5, 5)                       # shape [channels, rows, columns]
weights = torch.tensor([0.2126, 0.7152, 0.0722])   # how much R, G, B contribute to brightness
batch_t = torch.randn(2, 3, 5, 5)                  # shape [batch, channels, rows, columns]

# 1. Plain broadcasting: count channels from the end (-3) so batches work too -------------------
img_gray_naive = img_t.mean(-3)
batch_gray_naive = batch_t.mean(-3)
print("unweighted mean :", tuple(img_gray_naive.shape), tuple(batch_gray_naive.shape))

unsqueezed_weights = weights.unsqueeze(-1).unsqueeze_(-1)    # [3] -> [3, 1, 1]
img_weights = img_t * unsqueezed_weights                     # broadcasts over rows and columns
batch_weights = batch_t * unsqueezed_weights
img_gray_weighted = img_weights.sum(-3)
batch_gray_weighted = batch_weights.sum(-3)
print("weighted        :", tuple(batch_weights.shape), tuple(batch_gray_weighted.shape),
      tuple(unsqueezed_weights.shape))

# 2. einsum: name each dimension with a letter; '...' stands for "any leading dims" -------------
img_gray_weighted_fancy = torch.einsum("...chw,c->...hw", img_t, weights)
batch_gray_weighted_fancy = torch.einsum("...chw,c->...hw", batch_t, weights)
print("einsum          :", tuple(batch_gray_weighted_fancy.shape),
      "same result:", torch.allclose(batch_gray_weighted, batch_gray_weighted_fancy))

# 3. Named tensors ------------------------------------------------------------------------------
weights_named = torch.tensor([0.2126, 0.7152, 0.0722], names=["channels"])
print("\nnamed weights   :", weights_named)

img_named = img_t.refine_names(..., "channels", "rows", "columns")
batch_named = batch_t.refine_names(..., "channels", "rows", "columns")
print("img names       :", img_named.names)
print("batch names     :", batch_named.names)

# align_as adds missing dims and orders them to match the other tensor
weights_aligned = weights_named.align_as(img_named)
print("aligned weights :", tuple(weights_aligned.shape), weights_aligned.names)

# Functions that take a dimension accept its name
gray_named = (img_named * weights_aligned).sum("channels")
print("gray (named)    :", tuple(gray_named.shape), gray_named.names)

# Combining dimensions with different names is an error -- that's the point!
try:
    gray_named = (img_named[..., :3] * weights_named).sum("channels")
except Exception as e:
    print("error caught    :", str(e).splitlines()[0][:90], "...")

# Most operations still need plain tensors: drop the names with rename(None)
gray_plain = gray_named.rename(None)
print("unnamed again   :", tuple(gray_plain.shape), gray_plain.names)
