"""
Chapter 8 — Using convolutions to generalize
Topic 6: Going deeper: depth, skip connections, and very deep residual nets (book section 8.5.3)

Deeper networks can learn more complex structure, but gradients vanish as they travel
back through many layers. A *skip connection* adds a layer's input to its output
(out = f(x) + x), giving gradients a short path back: the idea behind ResNet.

Run:
    python 06_depth_and_skip_connections.py
    python 06_depth_and_skip_connections.py --blocks 100     # the book's 100-block ResNet
"""

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from convnet_training import device, get_loaders, train_and_validate


class NetDepth(nn.Module):
    """Three convolutions instead of two."""

    def __init__(self, n_chans1=32):
        super().__init__()
        self.n_chans1 = n_chans1
        self.conv1 = nn.Conv2d(3, n_chans1, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(n_chans1, n_chans1 // 2, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(n_chans1 // 2, n_chans1 // 2, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(4 * 4 * n_chans1 // 2, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        out = F.max_pool2d(torch.relu(self.conv1(x)), 2)
        out = F.max_pool2d(torch.relu(self.conv2(out)), 2)
        out = F.max_pool2d(torch.relu(self.conv3(out)), 2)
        out = out.view(-1, 4 * 4 * self.n_chans1 // 2)
        out = torch.relu(self.fc1(out))
        return self.fc2(out)


class NetRes(nn.Module):
    """NetDepth with one skip connection around the third convolution."""

    def __init__(self, n_chans1=32):
        super().__init__()
        self.n_chans1 = n_chans1
        self.conv1 = nn.Conv2d(3, n_chans1, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(n_chans1, n_chans1 // 2, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(n_chans1 // 2, n_chans1 // 2, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(4 * 4 * n_chans1 // 2, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        out = F.max_pool2d(torch.relu(self.conv1(x)), 2)
        out = F.max_pool2d(torch.relu(self.conv2(out)), 2)
        out1 = out
        out = F.max_pool2d(torch.relu(self.conv3(out)) + out1, 2)   # <- the skip connection
        out = out.view(-1, 4 * 4 * self.n_chans1 // 2)
        out = torch.relu(self.fc1(out))
        return self.fc2(out)


class ResBlock(nn.Module):
    """conv -> batchnorm -> relu, plus the input. Initialised so each block starts near identity."""

    def __init__(self, n_chans):
        super().__init__()
        self.conv = nn.Conv2d(n_chans, n_chans, kernel_size=3, padding=1, bias=False)  # BN has a bias
        self.batch_norm = nn.BatchNorm2d(num_features=n_chans)
        torch.nn.init.kaiming_normal_(self.conv.weight, nonlinearity="relu")
        torch.nn.init.constant_(self.batch_norm.weight, 0.5)
        torch.nn.init.zeros_(self.batch_norm.bias)

    def forward(self, x):
        out = self.conv(x)
        out = self.batch_norm(out)
        out = torch.relu(out)
        return out + x


class NetResDeep(nn.Module):
    def __init__(self, n_chans1=32, n_blocks=10):
        super().__init__()
        self.n_chans1 = n_chans1
        self.conv1 = nn.Conv2d(3, n_chans1, kernel_size=3, padding=1)
        # NOTE: the book writes  nn.Sequential(*(n_blocks * [ResBlock(n_chans=n_chans1)]))
        # which repeats the SAME block object n_blocks times (shared weights). We create
        # n_blocks independent blocks, which is what a real ResNet does.
        self.resblocks = nn.Sequential(*[ResBlock(n_chans=n_chans1) for _ in range(n_blocks)])
        self.fc1 = nn.Linear(8 * 8 * n_chans1, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        out = F.max_pool2d(torch.relu(self.conv1(x)), 2)
        out = self.resblocks(out)
        out = F.max_pool2d(out, 2)
        out = out.view(-1, 8 * 8 * self.n_chans1)
        out = torch.relu(self.fc1(out))
        return self.fc2(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cifar", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--blocks", type=int, default=20, help="residual blocks in NetResDeep")
    args = parser.parse_args()
    train_loader, val_loader = get_loaders(real=args.cifar)
    print(f"Training on {device}, {args.epochs} epochs per model\n")

    torch.manual_seed(0)
    print("== NetDepth (3 conv layers)")
    train_and_validate(NetDepth(), train_loader, val_loader, args.epochs, name="depth")

    torch.manual_seed(0)
    print("\n== NetRes (3 conv layers + 1 skip connection)")
    train_and_validate(NetRes(), train_loader, val_loader, args.epochs, name="res")

    torch.manual_seed(0)
    print(f"\n== NetResDeep ({args.blocks} residual blocks)")
    model = NetResDeep(n_chans1=32, n_blocks=args.blocks)
    print(f"  parameters: {sum(p.numel() for p in model.parameters()):,}, "
          f"conv layers: {1 + args.blocks}")
    train_and_validate(model, train_loader, val_loader, args.epochs, lr=3e-3, name="res deep")
