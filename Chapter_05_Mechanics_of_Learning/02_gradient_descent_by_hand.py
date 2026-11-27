"""
Chapter 5 — The mechanics of learning
Topic 2: Down along the gradient, by hand (book section 5.4)

Gradient descent: compute how the loss changes when each parameter changes a tiny bit
(the gradient), then move each parameter a small step in the opposite direction.

1. estimate the gradient numerically (finite differences)
2. compute it analytically with the chain rule
3. iterate: the training loop
4. see what goes wrong with a too-large learning rate, and fix it by normalizing inputs

Run:
    python 02_gradient_descent_by_hand.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from common import outputs_dir, try_import_matplotlib

OUT = outputs_dir(__file__)
t_c = torch.tensor([0.5, 14.0, 15.0, 28.0, 11.0, 8.0, 3.0, -4.0, 6.0, 13.0, 21.0])
t_u = torch.tensor([35.7, 55.9, 58.2, 81.9, 56.3, 48.9, 33.9, 21.8, 48.4, 60.4, 68.4])


def model(t_u, w, b):
    return w * t_u + b


def loss_fn(t_p, t_c):
    return ((t_p - t_c) ** 2).mean()


# 5.4.1 Decreasing loss: estimate the rate of change numerically ---------------------------------
w, b = torch.ones(()), torch.zeros(())
delta = 0.1
loss_rate_of_change_w = (loss_fn(model(t_u, w + delta, b), t_c)
                         - loss_fn(model(t_u, w - delta, b), t_c)) / (2.0 * delta)
learning_rate = 1e-2
print("numerical d loss/d w :", loss_rate_of_change_w.item())
w = w - learning_rate * loss_rate_of_change_w
loss_rate_of_change_b = (loss_fn(model(t_u, w, b + delta), t_c)
                         - loss_fn(model(t_u, w, b - delta), t_c)) / (2.0 * delta)
b = b - learning_rate * loss_rate_of_change_b
print("after one step       : w =", w.item(), " b =", b.item())


# 5.4.2 Getting analytical: chain rule  d loss/d w = d loss/d t_p * d t_p/d w ------------------------
def dloss_fn(t_p, t_c):
    dsq_diffs = 2 * (t_p - t_c) / t_p.size(0)     # derivative of the mean of squares
    return dsq_diffs


def dmodel_dw(t_u, w, b):
    return t_u


def dmodel_db(t_u, w, b):
    return 1.0


def grad_fn(t_u, t_c, t_p, w, b):
    dloss_dtp = dloss_fn(t_p, t_c)
    dloss_dw = dloss_dtp * dmodel_dw(t_u, w, b)
    dloss_db = dloss_dtp * dmodel_db(t_u, w, b)
    return torch.stack([dloss_dw.sum(), dloss_db.sum()])   # sum over the data points


# 5.4.3 Iterating to fit the model ---------------------------------------------------------------------
def training_loop(n_epochs, learning_rate, params, t_u, t_c, print_params=True, log_every=None):
    for epoch in range(1, n_epochs + 1):
        w, b = params
        t_p = model(t_u, w, b)                 # forward pass
        loss = loss_fn(t_p, t_c)
        grad = grad_fn(t_u, t_c, t_p, w, b)    # backward pass
        params = params - learning_rate * grad
        if log_every is None or epoch % log_every == 0 or epoch <= 3:
            print(f"  Epoch {epoch:5d}, Loss {float(loss):12.6f}"
                  + (f"   params {params.tolist()}  grad {grad.tolist()}" if print_params else ""))
        if not torch.isfinite(loss):
            print("  ... the loss blew up (inf/nan): stop")
            break
    return params


print("\nlearning rate 1e-2 (too large: every step overshoots and the loss explodes):")
training_loop(n_epochs=10, learning_rate=1e-2, params=torch.tensor([1.0, 0.0]), t_u=t_u, t_c=t_c)

print("\nlearning rate 1e-4 (stable, but b barely moves: the gradient for w is ~50x bigger):")
training_loop(n_epochs=10, learning_rate=1e-4, params=torch.tensor([1.0, 0.0]), t_u=t_u, t_c=t_c)

# 5.4.4 Normalizing inputs: scale t_u so both gradients have a similar size ------------------------------
t_un = 0.1 * t_u
print("\nnormalized inputs (t_un = 0.1 * t_u), learning rate 1e-2:")
training_loop(n_epochs=10, learning_rate=1e-2, params=torch.tensor([1.0, 0.0]), t_u=t_un, t_c=t_c)

print("\n... and 5000 epochs:")
params = training_loop(n_epochs=5000, learning_rate=1e-2, params=torch.tensor([1.0, 0.0]),
                       t_u=t_un, t_c=t_c, print_params=False, log_every=1000)
print("final params:", params.tolist())
print("Celsius = 5/9 * (Fahrenheit - 32) -> w = 0.5556, b = -17.78 for Fahrenheit inputs;")
print(f"our w*0.1 = {params[0].item() * 0.1:.4f}, b = {params[1].item():.2f}: the thermometer is in Fahrenheit!")

# 5.4.5 Visualizing (again) -----------------------------------------------------------------------------------
plt = try_import_matplotlib()
if plt:
    t_p = model(t_un, *params)
    fig = plt.figure(dpi=100)
    plt.xlabel("Temperature (°Fahrenheit)")
    plt.ylabel("Temperature (°Celsius)")
    plt.plot(t_u.numpy(), t_p.detach().numpy(), label="model")
    plt.plot(t_u.numpy(), t_c.numpy(), "o", label="data")
    plt.legend()
    fig.savefig(OUT / "temp_unknown_plot_fit.png")
    print("Saved", OUT / "temp_unknown_plot_fit.png")
