"""
Chapter 11 — Training a classification model to detect suspected tumors
Topic 1: Our first-pass neural network design: LunaModel (book section 11.4)

    tail      BatchNorm3d               normalises the raw HU values
    backbone  4 x LunaBlock             conv3d-relu-conv3d-relu-maxpool, channels 8 -> 64
    head      Linear(1152, 2) + Softmax nodule / not nodule

Every LunaBlock halves the crop: 32x48x48 -> 16x24x24 -> 8x12x12 -> 4x6x6 -> 2x3x3,
so the head gets 64 channels * 2*3*3 = 1152 values.

Run:
    python 01_luna_model.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from common import count_parameters


# 11.4.1 The core convolutions ----------------------------------------------------------------
class LunaBlock(nn.Module):
    def __init__(self, in_channels, conv_channels):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, conv_channels, kernel_size=3, padding=1, bias=True)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(conv_channels, conv_channels, kernel_size=3, padding=1, bias=True)
        self.relu2 = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(2, 2)

    def forward(self, input_batch):
        block_out = self.conv1(input_batch)
        block_out = self.relu1(block_out)
        block_out = self.conv2(block_out)
        block_out = self.relu2(block_out)
        return self.maxpool(block_out)


# 11.4.2 The full model ---------------------------------------------------------------------------
class LunaModel(nn.Module):
    def __init__(self, in_channels=1, conv_channels=8):
        super().__init__()
        # Tail
        self.tail_batchnorm = nn.BatchNorm3d(1)
        # Backbone
        self.block1 = LunaBlock(in_channels, conv_channels)
        self.block2 = LunaBlock(conv_channels, conv_channels * 2)
        self.block3 = LunaBlock(conv_channels * 2, conv_channels * 4)
        self.block4 = LunaBlock(conv_channels * 4, conv_channels * 8)
        # Head
        self.head_linear = nn.Linear(1152, 2)
        self.head_softmax = nn.Softmax(dim=1)
        self._init_weights()

    def _init_weights(self):
        # Kaiming initialisation suited to ReLU (book listing 11.9)
        for m in self.modules():
            if type(m) in {nn.Linear, nn.Conv3d, nn.Conv2d, nn.ConvTranspose2d, nn.ConvTranspose3d}:
                nn.init.kaiming_normal_(m.weight.data, a=0, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    _fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(m.weight.data)
                    bound = 1 / math.sqrt(fan_out)
                    nn.init.normal_(m.bias, -bound, bound)

    def forward(self, input_batch):
        bn_output = self.tail_batchnorm(input_batch)
        block_out = self.block1(bn_output)
        block_out = self.block2(block_out)
        block_out = self.block3(block_out)
        block_out = self.block4(block_out)
        conv_flat = block_out.view(block_out.size(0), -1)     # flatten, keep the batch dim
        linear_output = self.head_linear(conv_flat)
        # Return BOTH: logits for the loss (CrossEntropyLoss), probabilities for us
        return linear_output, self.head_softmax(linear_output)


if __name__ == "__main__":
    model = LunaModel()
    print(model)
    print(f"\nparameters: {count_parameters(model):,}")

    x = torch.randn(4, 1, 32, 48, 48) * 300 - 500     # a fake batch of 4 crops in HU
    print("\nshape through the network:")
    print(f"  input           {tuple(x.shape)}")
    out = model.tail_batchnorm(x)
    print(f"  tail_batchnorm  {tuple(out.shape)}  mean {out.mean():.2f}, std {out.std():.2f}")
    for name in ["block1", "block2", "block3", "block4"]:
        out = getattr(model, name)(out)
        print(f"  {name:15s} {tuple(out.shape)}")
    print(f"  flatten         {tuple(out.view(out.size(0), -1).shape)}")

    logits, probs = model(x)
    print(f"  head            logits {tuple(logits.shape)}, probabilities {tuple(probs.shape)}")
    print("\nprobabilities (untrained):\n", probs.detach())
