"""
Chapter 6 — Using a neural network to fit the data
Topic 3: Finally a neural network (book section 6.3)

Replace nn.Linear(1, 1) with a small network:  Linear(1 -> 13) -> Tanh -> Linear(13 -> 1).
We build it with nn.Sequential (positional and named versions), inspect its
parameters, train it, and compare its curve with the linear model's.

Run:
    python 03_first_neural_network.py
"""

import sys
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.optim as optim

from common import outputs_dir, try_import_matplotlib

OUT = outputs_dir(__file__)
torch.manual_seed(0)
t_c = torch.tensor([0.5, 14.0, 15.0, 28.0, 11.0, 8.0, 3.0, -4.0, 6.0, 13.0, 21.0]).unsqueeze(1)
t_u = torch.tensor([35.7, 55.9, 58.2, 81.9, 56.3, 48.9, 33.9, 21.8, 48.4, 60.4, 68.4]).unsqueeze(1)
shuffled = torch.randperm(11)
train_idx, val_idx = shuffled[:-2], shuffled[-2:]
t_un_train, t_c_train = 0.1 * t_u[train_idx], t_c[train_idx]
t_un_val, t_c_val = 0.1 * t_u[val_idx], t_c[val_idx]

# 6.3.1 Replacing the linear model --------------------------------------------------------------
seq_model = nn.Sequential(
    nn.Linear(1, 13),     # 13 is arbitrary: "a few" hidden neurons
    nn.Tanh(),
    nn.Linear(13, 1),     # back to one output
)
print(seq_model)

# 6.3.2 Inspecting the parameters ------------------------------------------------------------------
print("\nparameter shapes:", [param.shape for param in seq_model.parameters()])
for name, param in seq_model.named_parameters():
    print(f"  {name:10s} {tuple(param.shape)}")

# Give the submodules readable names with an OrderedDict
seq_model = nn.Sequential(OrderedDict([
    ("hidden_linear", nn.Linear(1, 8)),
    ("hidden_activation", nn.Tanh()),
    ("output_linear", nn.Linear(8, 1)),
]))
print("\n", seq_model)
for name, param in seq_model.named_parameters():
    print(f"  {name:22s} {tuple(param.shape)}")
print("access by name: seq_model.output_linear.bias =", seq_model.output_linear.bias)


def training_loop(n_epochs, optimizer, model, loss_fn, t_u_train, t_u_val, t_c_train, t_c_val):
    for epoch in range(1, n_epochs + 1):
        loss_train = loss_fn(model(t_u_train), t_c_train)
        with torch.no_grad():
            loss_val = loss_fn(model(t_u_val), t_c_val)
        optimizer.zero_grad()
        loss_train.backward()
        optimizer.step()
        if epoch == 1 or epoch % 1000 == 0:
            print(f"  Epoch {epoch}, Training loss {loss_train.item():.4f}, "
                  f"Validation loss {loss_val.item():.4f}")


print("\nTraining the neural network:")
optimizer = optim.SGD(seq_model.parameters(), lr=1e-3)    # smaller lr for stability
training_loop(n_epochs=5000, optimizer=optimizer, model=seq_model, loss_fn=nn.MSELoss(),
              t_u_train=t_un_train, t_u_val=t_un_val, t_c_train=t_c_train, t_c_val=t_c_val)
print("output     :", seq_model(t_un_val).detach().flatten().tolist())
print("answer     :", t_c_val.flatten().tolist())
print("hidden grad:", seq_model.hidden_linear.weight.grad.flatten()[:4].tolist(), "...")

# 6.3.3 Comparing to the linear model ----------------------------------------------------------------
plt = try_import_matplotlib()
if plt:
    t_range = torch.arange(20.0, 90.0).unsqueeze(1)
    fig = plt.figure(dpi=100)
    plt.xlabel("Fahrenheit")
    plt.ylabel("Celsius")
    plt.plot(t_u.numpy(), t_c.numpy(), "o", label="data")
    plt.plot(t_range.numpy(), seq_model(0.1 * t_range).detach().numpy(), "c-", label="network")
    plt.plot(t_u.numpy(), seq_model(0.1 * t_u).detach().numpy(), "kx", label="network at data points")
    plt.legend()
    fig.savefig(OUT / "neural_network_fit.png")
    print("Saved", OUT / "neural_network_fit.png")
