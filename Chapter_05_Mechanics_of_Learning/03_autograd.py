"""
Chapter 5 — The mechanics of learning
Topic 3: PyTorch's autograd: computing the gradient automatically (book section 5.5.1)

With `requires_grad=True`, PyTorch records every operation on a tensor. Calling
`loss.backward()` walks that record backwards (the chain rule, automatically) and
*adds* the gradient to `params.grad`. So we must zero it before each new backward pass.

Run:
    python 03_autograd.py
"""

import torch

t_c = torch.tensor([0.5, 14.0, 15.0, 28.0, 11.0, 8.0, 3.0, -4.0, 6.0, 13.0, 21.0])
t_u = torch.tensor([35.7, 55.9, 58.2, 81.9, 56.3, 48.9, 33.9, 21.8, 48.4, 60.4, 68.4])
t_un = 0.1 * t_u


def model(t_u, w, b):
    return w * t_u + b


def loss_fn(t_p, t_c):
    return ((t_p - t_c) ** 2).mean()


# Applying autograd ------------------------------------------------------------------------------
params = torch.tensor([1.0, 0.0], requires_grad=True)
print("params.grad before backward:", params.grad)          # None

loss = loss_fn(model(t_u, *params), t_c)
loss.backward()
print("params.grad after backward :", params.grad)          # same numbers as grad_fn in 02_*

# Gradients ACCUMULATE: calling backward again adds to .grad
loss = loss_fn(model(t_u, *params), t_c)
loss.backward()
print("after a 2nd backward       :", params.grad, "(doubled!)")

# So zero it explicitly
if params.grad is not None:
    params.grad.zero_()
print("after params.grad.zero_()  :", params.grad)


# The training loop with autograd ------------------------------------------------------------------
def training_loop(n_epochs, learning_rate, params, t_u, t_c):
    for epoch in range(1, n_epochs + 1):
        if params.grad is not None:
            params.grad.zero_()                   # could be anywhere before backward()
        t_p = model(t_u, *params)
        loss = loss_fn(t_p, t_c)
        loss.backward()
        with torch.no_grad():                     # the update itself must not be recorded
            params -= learning_rate * params.grad
        if epoch % 500 == 0:
            print(f"  Epoch {epoch}, Loss {float(loss):.6f}")
    return params


print("\nTraining with autograd:")
params = training_loop(n_epochs=5000, learning_rate=1e-2,
                       params=torch.tensor([1.0, 0.0], requires_grad=True), t_u=t_un, t_c=t_c)
print("params:", params.tolist(), "(same result as the hand-written gradient)")

# The computation graph is visible through grad_fn
loss = loss_fn(model(t_un, *params), t_c)
print("\nloss.grad_fn:", loss.grad_fn, "-> next:", [f[0] for f in loss.grad_fn.next_functions])
