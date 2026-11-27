"""
Chapter 8 — Using convolutions to generalize
Topic 3: Subclassing nn.Module and the functional API (book section 8.3)

For anything beyond a straight pipeline we write our own nn.Module:
  * create submodules in __init__ (as attributes, so PyTorch registers their parameters)
  * describe the computation in forward()
Layers without parameters (tanh, pooling) can be called as functions from torch.nn.functional.

Run:
    python 03_subclassing_nn_module.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# 8.3.1 Our network as an nn.Module -------------------------------------------------------------
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.act1 = nn.Tanh()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(16, 8, kernel_size=3, padding=1)
        self.act2 = nn.Tanh()
        self.pool2 = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(8 * 8 * 8, 32)
        self.act3 = nn.Tanh()
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        out = self.pool1(self.act1(self.conv1(x)))
        out = self.pool2(self.act2(self.conv2(out)))
        out = out.view(-1, 8 * 8 * 8)          # flatten: this is why we subclass
        out = self.act3(self.fc1(out))
        out = self.fc2(out)
        return out


model = Net()
print(model)

# 8.3.2 How PyTorch keeps track of parameters and submodules ---------------------------------------
numel_list = [p.numel() for p in model.parameters()]
print("\nparameters:", sum(numel_list), numel_list)
for name, child in model.named_children():
    print(f"  {name:6s} {child.__class__.__name__}")


# Pitfall: submodules inside a plain Python list are NOT registered
class Broken(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(4, 4), nn.Linear(4, 2)]          # plain list: invisible!


class Fixed(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 2)])

print("\nparameters registered: plain list ->", len(list(Broken().parameters())),
      "| nn.ModuleList ->", len(list(Fixed().parameters())))


# 8.3.3 The functional API: stateless layers become function calls -----------------------------------
class NetFunctional(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 8, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(8 * 8 * 8, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        out = F.max_pool2d(torch.tanh(self.conv1(x)), 2)
        out = F.max_pool2d(torch.tanh(self.conv2(out)), 2)
        out = out.view(-1, 8 * 8 * 8)
        out = torch.tanh(self.fc1(out))
        out = self.fc2(out)
        return out


model = NetFunctional()
img = torch.randn(1, 3, 32, 32)
print("\nNetFunctional output:", model(img))
print("same number of parameters:", sum(p.numel() for p in model.parameters()))

# Same weights -> same output
net = Net()
net_f = NetFunctional()
net_f.load_state_dict({k: v for k, v in net.state_dict().items()})
print("Net and NetFunctional agree:", torch.allclose(net(img), net_f(img)))
