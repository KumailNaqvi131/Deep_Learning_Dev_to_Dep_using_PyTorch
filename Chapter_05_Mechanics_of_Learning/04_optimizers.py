"""
Chapter 5 — The mechanics of learning
Topic 4: Optimizers à la carte (book section 5.5.2)

`torch.optim` implements update rules so we don't write `params -= lr * grad` by hand.
Every optimizer has two methods:
    optimizer.zero_grad()   -> set the .grad of every parameter to zero
    optimizer.step()        -> update every parameter using its .grad

Run:
    python 04_optimizers.py
"""

import torch
import torch.optim as optim

t_c = torch.tensor([0.5, 14.0, 15.0, 28.0, 11.0, 8.0, 3.0, -4.0, 6.0, 13.0, 21.0])
t_u = torch.tensor([35.7, 55.9, 58.2, 81.9, 56.3, 48.9, 33.9, 21.8, 48.4, 60.4, 68.4])
t_un = 0.1 * t_u


def model(t_u, w, b):
    return w * t_u + b


def loss_fn(t_p, t_c):
    return ((t_p - t_c) ** 2).mean()


print("Optimizers in torch.optim:", [name for name in dir(optim) if name[0].isupper()
                                     and name not in ("Optimizer",)][:14], "...")

# One step with SGD -----------------------------------------------------------------------------
params = torch.tensor([1.0, 0.0], requires_grad=True)
optimizer = optim.SGD([params], lr=1e-5)
t_p = model(t_u, *params)
loss = loss_fn(t_p, t_c)
loss.backward()
optimizer.step()
print("\nafter one SGD step:", params.tolist())

# The loop: zero_grad -> forward -> loss -> backward -> step
params = torch.tensor([1.0, 0.0], requires_grad=True)
optimizer = optim.SGD([params], lr=1e-2)
t_p = model(t_un, *params)
loss = loss_fn(t_p, t_c)
optimizer.zero_grad()      # must happen before backward()
loss.backward()
optimizer.step()
print("one step on normalized data:", params.tolist())


def training_loop(n_epochs, optimizer, params, t_u, t_c, name):
    for epoch in range(1, n_epochs + 1):
        t_p = model(t_u, *params)
        loss = loss_fn(t_p, t_c)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % 1000 == 0 or epoch == n_epochs:
            print(f"  {name} epoch {epoch:5d}, loss {float(loss):.6f}")
    return params


print("\nSGD, normalized inputs:")
params = torch.tensor([1.0, 0.0], requires_grad=True)
training_loop(5000, optim.SGD([params], lr=1e-2), params, t_un, t_c, "SGD ")
print("  params:", params.tolist())

# Adam adapts the learning rate per parameter, so it copes with the UNnormalized input
print("\nAdam, original (unnormalized) inputs:")
params = torch.tensor([1.0, 0.0], requires_grad=True)
training_loop(2000, optim.Adam([params], lr=1e-1), params, t_u, t_c, "Adam")
print("  params:", params.tolist(), "(w is 10x smaller because the input wasn't scaled)")
