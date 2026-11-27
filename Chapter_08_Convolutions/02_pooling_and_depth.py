"""
Chapter 8 — Using convolutions to generalize
Topic 2: Looking further with depth and pooling; putting it together (book sections 8.2.3-8.2.4)

A 3x3 kernel only sees 3x3 pixels. To see larger objects we:
  * downsample with max pooling (keep the largest value of each 2x2 block)
  * stack convolutions: after conv-pool-conv, each output "sees" an 8x8 area of the input

Run:
    python 02_pooling_and_depth.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from common.cifar import get_cifar2

cifar2, _ = get_cifar2()
img, _ = cifar2[0]

# 8.2.3 Max pooling ----------------------------------------------------------------------------
pool = nn.MaxPool2d(2)
output = pool(img.unsqueeze(0))
print("MaxPool2d(2):", tuple(img.unsqueeze(0).shape), "->", tuple(output.shape))
x = torch.tensor([[[[1.0, 2.0, 5.0, 0.0],
                    [3.0, 4.0, 1.0, 1.0],
                    [0.0, 0.0, 7.0, 8.0],
                    [1.0, 0.0, 6.0, 9.0]]]])
print("max pooling a 4x4 example:\n", x[0, 0].tolist(), "->", pool(x)[0, 0].tolist())

# Receptive field: how many input pixels influence one output pixel
print("\nreceptive field: conv3x3 -> 3x3, + pool2 -> 4x4, + conv3x3 -> 8x8 input pixels")

# 8.2.4 Putting it all together ------------------------------------------------------------------
model = nn.Sequential(
    nn.Conv2d(3, 16, kernel_size=3, padding=1),  # 3x32x32 -> 16x32x32
    nn.Tanh(),
    nn.MaxPool2d(2),                             #          -> 16x16x16
    nn.Conv2d(16, 8, kernel_size=3, padding=1),  #          -> 8x16x16
    nn.Tanh(),
    nn.MaxPool2d(2),                             #          -> 8x8x8
    # ... we need to flatten 8x8x8 = 512 values here before the Linear layers
    nn.Linear(8 * 8 * 8, 32),
    nn.Tanh(),
    nn.Linear(32, 2),
)
numel_list = [p.numel() for p in model.parameters()]
print("\nparameters:", sum(numel_list), numel_list, "(compare: 3.7 million for the fully connected model)")

# Watch the shapes, and the error at the missing flatten step
x = img.unsqueeze(0)
for layer in model:
    try:
        x = layer(x)
        print(f"  {layer.__class__.__name__:10s} -> {tuple(x.shape)}")
    except RuntimeError as e:
        print(f"  {layer.__class__.__name__:10s} -> ERROR: {str(e).splitlines()[0]}")
        break

print("\nThe fix: add nn.Flatten() (PyTorch >= 1.2) or subclass nn.Module and call .view() in forward:")
model.insert(6, nn.Flatten())
print("  output with nn.Flatten():", tuple(model(img.unsqueeze(0)).shape))
