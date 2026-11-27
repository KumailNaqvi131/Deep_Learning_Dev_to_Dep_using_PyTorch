"""
Chapter 8 — Using convolutions to generalize
Topic 1: What convolutions do, padding, and detecting features (book sections 8.1-8.2.2)

A convolution slides a small kernel (e.g. 3x3) over the image and computes a weighted
sum at every position. The SAME weights are used everywhere, so:
  * locality: each output only looks at a small neighbourhood
  * translation invariance: a pattern is detected wherever it appears
  * far fewer parameters than a fully connected layer

Run:
    python 01_convolutions_in_action.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from common import outputs_dir
from common.cifar import get_cifar2

OUT = outputs_dir(__file__)
torch.manual_seed(123)
cifar2, _ = get_cifar2(normalize=False)
img = next(img for img, label in cifar2 if label == 1)     # the first bird

# 8.2 Convolutions in action ------------------------------------------------------------------
conv = nn.Conv2d(3, 16, kernel_size=3)       # 3 input channels (RGB) -> 16 output channels
print(conv)
print("weight shape:", tuple(conv.weight.shape), "(out_ch, in_ch, kH, kW)  bias shape:", tuple(conv.bias.shape))
print("parameters:", sum(p.numel() for p in conv.parameters()),
      "vs", 3072 * 16 * 30 * 30, "for a fully connected layer with the same output size")

output = conv(img.unsqueeze(0))              # conv layers expect a batch: [B, C, H, W]
print("input", tuple(img.unsqueeze(0).shape), "-> output", tuple(output.shape), "(lost 1 pixel at each border)")

# 8.2.1 Padding the boundary -----------------------------------------------------------------------
conv = nn.Conv2d(3, 1, kernel_size=3, padding=1)
output = conv(img.unsqueeze(0))
print("with padding=1:", tuple(img.unsqueeze(0).shape), "->", tuple(output.shape))


def save(t, name):
    a = t.detach().squeeze().numpy()
    a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    Image.fromarray((a * 255).astype(np.uint8)).resize((128, 128), Image.NEAREST).save(OUT / name)


save(img.mean(0), "conv_input_gray.png")

# 8.2.2 Detecting features with convolutions: set the weights by hand ----------------------------------
# A blur: every output pixel is the average of its 3x3 neighbourhood
with torch.no_grad():
    conv.bias.zero_()
    conv.weight.fill_(1.0 / 9.0)
output = conv(img.unsqueeze(0))
save(output, "conv_blur.png")
print("\nblur kernel: weight =", conv.weight[0, 0].tolist())

# A vertical edge detector: right column minus left column
conv = nn.Conv2d(3, 1, kernel_size=3, padding=1)
with torch.no_grad():
    conv.weight[:] = torch.tensor([[-1.0, 0.0, 1.0],
                                   [-1.0, 0.0, 1.0],
                                   [-1.0, 0.0, 1.0]])
    conv.bias.zero_()
output = conv(img.unsqueeze(0))
save(output, "conv_vertical_edges.png")
print("edge kernel:", conv.weight[0, 0].tolist())
print("Saved input, blurred and edge images to", OUT)
print("A network LEARNS kernels like these (and many others) from data.")
