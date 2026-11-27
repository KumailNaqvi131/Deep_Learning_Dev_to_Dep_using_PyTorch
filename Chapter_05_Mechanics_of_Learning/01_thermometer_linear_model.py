"""
Chapter 5 — The mechanics of learning
Topic 1: Learning is parameter estimation: the thermometer problem (book sections 5.1-5.3)

We have a thermometer with unknown units (t_u) and matching readings in Celsius (t_c).
We guess the relationship is linear,  t_c = w * t_u + b,  and "learning" means finding
the w and b that make the predictions closest to the data: the smallest *loss*.

Run:
    python 01_thermometer_linear_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from common import outputs_dir, try_import_matplotlib

OUT = outputs_dir(__file__)

# 5.2.2 Gathering some data ----------------------------------------------------------------
t_c = [0.5, 14.0, 15.0, 28.0, 11.0, 8.0, 3.0, -4.0, 6.0, 13.0, 21.0]          # Celsius
t_u = [35.7, 55.9, 58.2, 81.9, 56.3, 48.9, 33.9, 21.8, 48.4, 60.4, 68.4]     # unknown units
t_c = torch.tensor(t_c)
t_u = torch.tensor(t_u)


# 5.2.4 Choosing a linear model as a first try ---------------------------------------------------
def model(t_u, w, b):
    return w * t_u + b


# 5.3 Less loss is what we want: mean squared error ------------------------------------------------
def loss_fn(t_p, t_c):
    squared_diffs = (t_p - t_c) ** 2
    return squared_diffs.mean()


# 5.3.1 Initialise the parameters and compute the loss
w = torch.ones(())          # a scalar (zero-dimensional) tensor
b = torch.zeros(())
t_p = model(t_u, w, b)
print("predictions with w=1, b=0:", t_p)
loss = loss_fn(t_p, t_c)
print("loss:", loss.item())

# Why squared error? It is convex for a linear model: one minimum, no local traps.
# Let's look at the loss for a grid of w values (b fixed at 0)
print("\nloss as a function of w (b = 0):")
for w_try in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
    print(f"  w = {w_try:.1f}  loss = {loss_fn(model(t_u, w_try, 0.0), t_c).item():9.2f}")

# Broadcasting recap (the book's sidebar): scalar * tensor works element by element
x = torch.ones(())
y = torch.ones(3, 1)
z = torch.ones(1, 3)
a = torch.ones(2, 1, 1)
print(f"\nbroadcasting shapes: x*y {tuple((x * y).shape)}, y*z {tuple((y * z).shape)}, "
      f"y*z*a {tuple((y * z * a).shape)}")

# 5.2.3 Visualizing the data -------------------------------------------------------------------------
plt = try_import_matplotlib()
if plt:
    fig = plt.figure(dpi=100)
    plt.xlabel("Measurement (unknown units)")
    plt.ylabel("Temperature (°Celsius)")
    plt.plot(t_u.numpy(), t_c.numpy(), "o")
    fig.savefig(OUT / "temp_unknown_plot.png")
    print("Saved", OUT / "temp_unknown_plot.png")
