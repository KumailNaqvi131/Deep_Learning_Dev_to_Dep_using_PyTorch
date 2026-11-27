"""
Chapter 7 — Telling birds from airplanes: Learning from images
Topic 1: A dataset of tiny images: CIFAR-10, the Dataset class and transforms (book section 7.1)

* torchvision.datasets.CIFAR10 is a `Dataset`: it has __len__ and __getitem__
* dataset[i] returns (PIL image, label); a `transform` turns the image into a tensor
* we compute the per-channel mean and std and normalise with transforms.Normalize

Default: an offline synthetic CIFAR-10 look-alike (same classes, 32x32 RGB).
Use --cifar to download the real CIFAR-10 (170 MB) into data/cifar-10.

Run:
    python 01_cifar10_dataset_and_transforms.py
    python 01_cifar10_dataset_and_transforms.py --cifar
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from PIL import Image
from torchvision import transforms

from common import outputs_dir
from common.cifar import CLASS_NAMES, get_cifar10

OUT = outputs_dir(__file__)
parser = argparse.ArgumentParser()
parser.add_argument("--cifar", action="store_true", help="use the real CIFAR-10 (download)")
args = parser.parse_args()

# 7.1.1-7.1.2 The Dataset class ------------------------------------------------------------------
cifar10 = get_cifar10(train=True, real=args.cifar)
cifar10_val = get_cifar10(train=False, real=args.cifar)
print("type:", type(cifar10).__name__, "| a torch Dataset:", isinstance(cifar10, torch.utils.data.Dataset))
print("len(train) =", len(cifar10), " len(val) =", len(cifar10_val))

img, label = cifar10[99]
print("cifar10[99] ->", img, "label", label, CLASS_NAMES[label])

# Save a grid: one row per class
cell, per_class = 32, 8
grid = Image.new("RGB", (cell * per_class, cell * 10))
counts = [0] * 10
for i in range(len(cifar10)):
    im, lbl = cifar10[i]
    if counts[lbl] < per_class:
        grid.paste(im, (counts[lbl] * cell, lbl * cell))
        counts[lbl] += 1
    if min(counts) == per_class:
        break
grid.resize((grid.width * 3, grid.height * 3), Image.NEAREST).save(OUT / "cifar10_grid.png")
print("Saved a grid of examples (rows:", ", ".join(CLASS_NAMES), ") ->", OUT / "cifar10_grid.png")

# 7.1.3 Dataset transforms: PIL image -> tensor ------------------------------------------------------
to_tensor = transforms.ToTensor()
img_t = to_tensor(img)
print("\nToTensor:", tuple(img_t.shape), img_t.dtype, "range", img_t.min().item(), "-", img_t.max().item())
print("(C x H x W; for matplotlib you would use img_t.permute(1, 2, 0) to get H x W x C)")

# Pass the transform to the dataset so every sample comes out as a tensor
tensor_cifar10 = get_cifar10(train=True, transform=transforms.ToTensor(), real=args.cifar)
img_t, _ = tensor_cifar10[99]
print("dataset with transform:", type(img_t).__name__, tuple(img_t.shape))

# 7.1.4 Normalizing data: per-channel mean and std over the whole training set -----------------------
imgs = torch.stack([img_t for img_t, _ in tensor_cifar10], dim=3)   # [3, 32, 32, N]
print("\nall images stacked:", tuple(imgs.shape))
mean = imgs.view(3, -1).mean(dim=1)       # view(3, -1) keeps channels, flattens everything else
std = imgs.view(3, -1).std(dim=1)
print("per-channel mean:", [round(v, 4) for v in mean.tolist()])
print("per-channel std :", [round(v, 4) for v in std.tolist()])
print("(real CIFAR-10: mean (0.4915, 0.4823, 0.4468), std (0.2470, 0.2435, 0.2616))")

transformed_cifar10 = get_cifar10(train=True, real=args.cifar, transform=transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean.tolist(), std.tolist()),
]))
img_t, _ = transformed_cifar10[99]
print("after Normalize: mean", round(img_t.mean().item(), 3), "std", round(img_t.std().item(), 3),
      "(roughly 0 and 1)")
