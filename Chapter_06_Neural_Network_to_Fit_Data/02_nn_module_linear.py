"""
Chapter 6 — Using a neural network to fit the data
Topic 2: The PyTorch nn module: nn.Linear replaces our hand-written model (book section 6.2)

* nn.Linear(in_features, out_features) holds a weight and a bias, and computes x @ W.T + b
* call the module (model(x)), not model.forward(x): __call__ also runs hooks
* nn modules expect a BATCH dimension first: inputs of shape [B, Nin]
* nn.MSELoss replaces our loss_fn

Run:
    python 02_nn_module_linear.py
"""

import torch
import torch.nn as nn
import torch.optim as optim

torch.manual_seed(0)
t_c = [0.5, 14.0, 15.0, 28.0, 11.0, 8.0, 3.0, -4.0, 6.0, 13.0, 21.0]
t_u = [35.7, 55.9, 58.2, 81.9, 56.3, 48.9, 33.9, 21.8, 48.4, 60.4, 68.4]
t_c = torch.tensor(t_c).unsqueeze(1)    # [11] -> [11, 1]: 11 samples with 1 feature each
t_u = torch.tensor(t_u).unsqueeze(1)
print("input shape with batch dimension:", tuple(t_u.shape))

n_samples = t_u.shape[0]
n_val = int(0.2 * n_samples)
shuffled_indices = torch.randperm(n_samples)
train_indices, val_indices = shuffled_indices[:-n_val], shuffled_indices[-n_val:]
t_un_train, t_c_train = 0.1 * t_u[train_indices], t_c[train_indices]
t_un_val, t_c_val = 0.1 * t_u[val_indices], t_c[val_indices]

# 6.2.2 Returning to the linear model ---------------------------------------------------------------
linear_model = nn.Linear(1, 1)          # 1 input feature, 1 output feature
print("\nlinear_model(t_un_val):\n", linear_model(t_un_val))
print("weight:", linear_model.weight, "\nbias:", linear_model.bias)

x = torch.ones(10, 1)                   # a batch of 10 inputs at once
print("batch output shape:", tuple(linear_model(x).shape))

optimizer = optim.SGD(linear_model.parameters(), lr=1e-2)   # parameters() replaces [params]
print("parameters:", list(linear_model.parameters()))


def training_loop(n_epochs, optimizer, model, loss_fn, t_u_train, t_u_val, t_c_train, t_c_val):
    for epoch in range(1, n_epochs + 1):
        t_p_train = model(t_u_train)
        loss_train = loss_fn(t_p_train, t_c_train)

        with torch.no_grad():
            t_p_val = model(t_u_val)
            loss_val = loss_fn(t_p_val, t_c_val)

        optimizer.zero_grad()
        loss_train.backward()
        optimizer.step()

        if epoch == 1 or epoch % 1000 == 0:
            print(f"  Epoch {epoch}, Training loss {loss_train.item():.4f}, "
                  f"Validation loss {loss_val.item():.4f}")


print("\nTraining nn.Linear with nn.MSELoss:")
linear_model = nn.Linear(1, 1)
optimizer = optim.SGD(linear_model.parameters(), lr=1e-2)
training_loop(n_epochs=3000, optimizer=optimizer, model=linear_model, loss_fn=nn.MSELoss(),
              t_u_train=t_un_train, t_u_val=t_un_val, t_c_train=t_c_train, t_c_val=t_c_val)
print("weight:", linear_model.weight.item(), " bias:", linear_model.bias.item())
