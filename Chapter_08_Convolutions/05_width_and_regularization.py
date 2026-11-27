"""
Chapter 8 — Using convolutions to generalize
Topic 5: Model design: width and regularization (book sections 8.5.1-8.5.2)

* Width: more channels per layer = more capacity (and more risk of overfitting)
* Regularization, to help the model generalize:
    - L2 weight decay: add lambda * sum(w^2) to the loss (or `weight_decay=` in the optimizer)
    - Dropout: randomly zero activations during training
    - Batch normalization: normalise activations per batch; stabilises and speeds up training

Run:
    python 05_width_and_regularization.py
    python 05_width_and_regularization.py --cifar --epochs 50
"""

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from convnet_training import device, get_loaders, train_and_validate


# 8.5.1 Adding memory capacity: width ---------------------------------------------------------
class NetWidth(nn.Module):
    def __init__(self, n_chans1=32):
        super().__init__()
        self.n_chans1 = n_chans1
        self.conv1 = nn.Conv2d(3, n_chans1, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(n_chans1, n_chans1 // 2, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(8 * 8 * n_chans1 // 2, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        out = F.max_pool2d(torch.tanh(self.conv1(x)), 2)
        out = F.max_pool2d(torch.tanh(self.conv2(out)), 2)
        out = out.view(-1, 8 * 8 * self.n_chans1 // 2)
        out = torch.tanh(self.fc1(out))
        return self.fc2(out)


# 8.5.2 Dropout ---------------------------------------------------------------------------------
class NetDropout(nn.Module):
    def __init__(self, n_chans1=32):
        super().__init__()
        self.n_chans1 = n_chans1
        self.conv1 = nn.Conv2d(3, n_chans1, kernel_size=3, padding=1)
        self.conv1_dropout = nn.Dropout2d(p=0.4)        # zeroes whole channels at random
        self.conv2 = nn.Conv2d(n_chans1, n_chans1 // 2, kernel_size=3, padding=1)
        self.conv2_dropout = nn.Dropout2d(p=0.4)
        self.fc1 = nn.Linear(8 * 8 * n_chans1 // 2, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        out = F.max_pool2d(torch.tanh(self.conv1(x)), 2)
        out = self.conv1_dropout(out)                   # only active in model.train() mode
        out = F.max_pool2d(torch.tanh(self.conv2(out)), 2)
        out = self.conv2_dropout(out)
        out = out.view(-1, 8 * 8 * self.n_chans1 // 2)
        out = torch.tanh(self.fc1(out))
        return self.fc2(out)


# 8.5.2 Batch normalization -------------------------------------------------------------------------
class NetBatchNorm(nn.Module):
    def __init__(self, n_chans1=32):
        super().__init__()
        self.n_chans1 = n_chans1
        self.conv1 = nn.Conv2d(3, n_chans1, kernel_size=3, padding=1)
        self.conv1_batchnorm = nn.BatchNorm2d(num_features=n_chans1)
        self.conv2 = nn.Conv2d(n_chans1, n_chans1 // 2, kernel_size=3, padding=1)
        self.conv2_batchnorm = nn.BatchNorm2d(num_features=n_chans1 // 2)
        self.fc1 = nn.Linear(8 * 8 * n_chans1 // 2, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        out = self.conv1_batchnorm(self.conv1(x))
        out = F.max_pool2d(torch.tanh(out), 2)
        out = self.conv2_batchnorm(self.conv2(out))
        out = F.max_pool2d(torch.tanh(out), 2)
        out = out.view(-1, 8 * 8 * self.n_chans1 // 2)
        out = torch.tanh(self.fc1(out))
        return self.fc2(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cifar", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    train_loader, val_loader = get_loaders(real=args.cifar)
    print(f"Training on {device}, {args.epochs} epochs per model\n")

    torch.manual_seed(0)
    print("== NetWidth (32 channels instead of 16)")
    model = NetWidth(n_chans1=32)
    print(f"  parameters: {sum(p.numel() for p in model.parameters()):,}")
    train_and_validate(model, train_loader, val_loader, args.epochs, name="width")

    torch.manual_seed(0)
    print("\n== NetWidth + L2 regularization (weight decay by hand, lambda = 0.001)")
    train_and_validate(NetWidth(), train_loader, val_loader, args.epochs, l2_lambda=0.001, name="l2 reg")
    print("  (same as torch.optim.SGD(..., weight_decay=2 * 0.001))")

    torch.manual_seed(0)
    print("\n== NetDropout")
    train_and_validate(NetDropout(), train_loader, val_loader, args.epochs, name="dropout")

    torch.manual_seed(0)
    print("\n== NetBatchNorm")
    train_and_validate(NetBatchNorm(), train_loader, val_loader, args.epochs, name="batch_norm")
