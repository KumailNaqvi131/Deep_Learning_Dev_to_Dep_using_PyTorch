"""
Chapter 5 — The mechanics of learning
Topic 5: Training, validation and overfitting; switching autograd off (book sections 5.5.3-5.5.4)

A low training loss only tells us the model fits the data it has seen. To know if it
*generalizes*, we hold out a validation set and watch its loss too:
  * training loss falls, validation loss falls       -> learning
  * training loss falls, validation loss rises        -> overfitting
We also show how to skip building the autograd graph when we don't need gradients.

Run:
    python 05_train_val_split_overfitting.py
"""

import torch
import torch.optim as optim

torch.manual_seed(0)
t_c = torch.tensor([0.5, 14.0, 15.0, 28.0, 11.0, 8.0, 3.0, -4.0, 6.0, 13.0, 21.0])
t_u = torch.tensor([35.7, 55.9, 58.2, 81.9, 56.3, 48.9, 33.9, 21.8, 48.4, 60.4, 68.4])


def model(t_u, w, b):
    return w * t_u + b


def loss_fn(t_p, t_c):
    return ((t_p - t_c) ** 2).mean()


# Splitting a dataset: shuffle the indices, keep 20% for validation -------------------------------
n_samples = t_u.shape[0]
n_val = int(0.2 * n_samples)
shuffled_indices = torch.randperm(n_samples)
train_indices = shuffled_indices[:-n_val]
val_indices = shuffled_indices[-n_val:]
print("train indices:", train_indices.tolist(), " val indices:", val_indices.tolist())

train_t_u, train_t_c = t_u[train_indices], t_c[train_indices]
val_t_u, val_t_c = t_u[val_indices], t_c[val_indices]
train_t_un, val_t_un = 0.1 * train_t_u, 0.1 * val_t_u


def training_loop(n_epochs, optimizer, params, train_t_u, val_t_u, train_t_c, val_t_c):
    for epoch in range(1, n_epochs + 1):
        train_t_p = model(train_t_u, *params)
        train_loss = loss_fn(train_t_p, train_t_c)

        with torch.no_grad():                      # no graph needed: we never call backward on it
            val_t_p = model(val_t_u, *params)
            val_loss = loss_fn(val_t_p, val_t_c)
            assert val_loss.requires_grad is False

        optimizer.zero_grad()
        train_loss.backward()                      # only the training loss drives the update
        optimizer.step()

        if epoch <= 3 or epoch % 500 == 0:
            print(f"  Epoch {epoch:4d}, Training loss {train_loss.item():.4f}, "
                  f"Validation loss {val_loss.item():.4f}")
    return params


params = torch.tensor([1.0, 0.0], requires_grad=True)
optimizer = optim.SGD([params], lr=1e-2)
params = training_loop(3000, optimizer, params, train_t_un, val_t_un, train_t_c, val_t_c)
print("params:", params.tolist())

# Overfitting demo: a too-flexible model (degree-7 polynomial) on 8 training points -----------------
print("\nOverfitting: a degree-7 polynomial has enough parameters to pass through every training point")
feats = lambda x: torch.stack([((x - 5.0) / 2.0) ** k for k in range(8)], dim=1)
poly = torch.zeros(8, requires_grad=True)
opt = optim.Adam([poly], lr=0.05)
for epoch in range(1, 6001):
    train_loss = loss_fn(feats(train_t_un) @ poly, train_t_c)
    with torch.no_grad():
        val_loss = loss_fn(feats(val_t_un) @ poly, val_t_c)
    opt.zero_grad()
    train_loss.backward()
    opt.step()
    if epoch in (100, 1000, 3000, 6000):
        print(f"  Epoch {epoch:4d}, Training loss {train_loss.item():8.4f}, Validation loss {val_loss.item():10.4f}")
print("-> training loss keeps falling while validation loss grows: memorizing, not learning")


# Autograd nits: torch.no_grad() and torch.set_grad_enabled() ----------------------------------------
def calc_forward(t_u, t_c, is_train):
    with torch.set_grad_enabled(is_train):        # one function for training and validation
        t_p = model(t_u, *params)
        loss = loss_fn(t_p, t_c)
    return loss


print("\nset_grad_enabled(True) ->", calc_forward(train_t_un, train_t_c, True).requires_grad,
      "| set_grad_enabled(False) ->", calc_forward(val_t_un, val_t_c, False).requires_grad)
