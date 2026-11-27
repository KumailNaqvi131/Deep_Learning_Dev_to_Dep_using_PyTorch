"""
Chapter 6 — Using a neural network to fit the data
Topic 1: Artificial neurons and activation functions (book section 6.1)

A neuron computes  o = f(w * x + b): a linear transformation followed by a non-linear
*activation* f. Stacking neurons with activations lets a network approximate curves
that a linear model cannot.

Run:
    python 01_neurons_and_activations.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from common import outputs_dir, try_import_matplotlib

OUT = outputs_dir(__file__)

# One neuron by hand
x = torch.tensor([1.0, 2.0, 3.0])
w, b = 0.5, -1.0
print("neuron  tanh(w*x + b) =", torch.tanh(w * x + b))

# 6.1.4 More activation functions (book figure 6.8) ---------------------------------------
activations = {
    "Tanh": nn.Tanh(), "Hardtanh": nn.Hardtanh(), "Sigmoid": nn.Sigmoid(),
    "Softplus": nn.Softplus(), "ReLU": nn.ReLU(), "LeakyReLU": nn.LeakyReLU(0.1),
    "ELU": nn.ELU(), "GELU": nn.GELU(), "SiLU": nn.SiLU(),
}
inputs = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
print(f"\n{'':10s}" + "".join(f"{v:>8.1f}" for v in inputs.tolist()))
for name, act in activations.items():
    print(f"{name:10s}" + "".join(f"{v:8.3f}" for v in act(inputs).tolist()))

# What they have in common (section 6.1.5): non-linear, differentiable (almost everywhere),
# with a sensitive range around 0 and (often) saturating ranges far from 0.
x = torch.linspace(-3, 3, 7, requires_grad=True)
torch.tanh(x).sum().backward()
print("\ntanh gradient: largest at 0, near 0 when saturated:", [round(g, 3) for g in x.grad.tolist()])

# 6.1.3 Why we need activations: two linear layers collapse into one linear layer
lin1, lin2 = nn.Linear(1, 4), nn.Linear(4, 1)
inp = torch.randn(5, 1)
combined_w = lin2.weight @ lin1.weight
combined_b = lin2.weight @ lin1.bias + lin2.bias
print("\nlinear(linear(x)) == a single linear layer:",
      torch.allclose(lin2(lin1(inp)), inp @ combined_w.T + combined_b, atol=1e-6))

plt = try_import_matplotlib()
if plt:
    t = torch.linspace(-3, 3, 200)
    fig, axes = plt.subplots(3, 3, figsize=(9, 7), sharex=True)
    for ax, (name, act) in zip(axes.flat, activations.items()):
        ax.plot(t.numpy(), act(t).numpy())
        ax.set_title(name)
        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="gray", lw=0.5)
    fig.tight_layout()
    fig.savefig(OUT / "activation_functions.png")
    print("Saved", OUT / "activation_functions.png")
