"""
Chapter 2 — Pretrained networks
Topic 1: Obtaining a pretrained network: AlexNet and ResNet (book sections 2.1.1-2.1.3)

torchvision.models contains famous architectures. Capitalised names are classes
(AlexNet, ResNet), lowercase names are functions that build a configured model
(alexnet, resnet101). Building a model does NOT download anything; only asking for
`weights=...` does (see 02_resnet_classify_image.py).

Run:
    python 01_torchvision_models.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torchvision import models

from common import count_parameters

# Everything torchvision offers -------------------------------------------------
names = models.list_models(module=models)
print(f"torchvision.models has {len(names)} image-classification models, e.g.:")
print("  ", ", ".join(sorted(names)[:12]), "...")

# AlexNet (2012): the network that started the deep learning boom -------------------
alexnet = models.alexnet()            # random weights, nothing downloaded
print("\nAlexNet:")
print(alexnet)
print(f"Parameters: {count_parameters(alexnet):,}")

# ResNet-101 (2015): 101 layers, made trainable by residual (skip) connections ---------
resnet = models.resnet101()
print(f"\nResNet-101 has {count_parameters(resnet):,} parameters. Its top-level blocks:")
for name, child in resnet.named_children():
    print(f"  {name:8s} {child.__class__.__name__}")

print("\nOne bottleneck block of layer1 (the repeated unit of ResNet):")
print(resnet.layer1[0])

# Feed a fake image through and look at the output -------------------------------------
resnet.eval()
x = torch.rand(1, 3, 224, 224)        # batch of 1 RGB image, 224x224 pixels
with torch.no_grad():
    out = resnet(x)
print(f"\nInput {tuple(x.shape)} -> output {tuple(out.shape)}: one score per ImageNet class (1000).")
