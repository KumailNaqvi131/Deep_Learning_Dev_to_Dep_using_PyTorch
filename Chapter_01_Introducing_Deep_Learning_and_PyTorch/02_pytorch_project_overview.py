"""
Chapter 1 — Introducing deep learning and the PyTorch library
Topic 2: How PyTorch supports a deep learning project, end to end
         (book section 1.4, figure 1.2)

Figure 1.2 of the book shows the pieces of every PyTorch project:

    data source -> Dataset -> DataLoader (multiprocess) -> batch tensors
                -> untrained model -> training loop -> trained model
                -> export (TorchScript / ONNX) -> production

This script walks through each piece on a toy problem (is a point inside a circle?),
so you see the whole pipeline once before the book explains each part in detail.

Run:
    python 02_pytorch_project_overview.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from common import get_device, outputs_dir, set_seed

OUT = outputs_dir(__file__)
set_seed(0)
device = get_device()


# 1. DATA SOURCE + DATASET ---------------------------------------------------
# A Dataset knows how many samples there are (__len__) and returns one sample as
# tensors (__getitem__). Here the "data source" is a random number generator.
class CircleDataset(Dataset):
    def __init__(self, n=4000):
        self.points = torch.rand(n, 2) * 2 - 1                  # points in [-1, 1] x [-1, 1]
        self.labels = (self.points.norm(dim=1) < 0.7).long()    # 1 if inside the circle

    def __len__(self):
        return len(self.points)

    def __getitem__(self, idx):
        return self.points[idx], self.labels[idx]


dataset = CircleDataset()
print("1. Dataset:", len(dataset), "samples; sample 0 =", dataset[0])

# 2. DATALOADER --------------------------------------------------------------
# Groups samples into batches, shuffles them, and can load them in parallel
# worker processes (num_workers > 0) while the GPU is busy training.
loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=2)
points, labels = next(iter(loader))
print("2. DataLoader: a batch has shape", tuple(points.shape), "and labels", tuple(labels.shape))

# 3. UNTRAINED MODEL -----------------------------------------------------------
model = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 2)).to(device)
print("3. Model:", model)

# 4. TRAINING LOOP --------------------------------------------------------------
# For every batch: forward pass -> loss -> backward pass (gradients) -> update weights.
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
loss_fn = nn.CrossEntropyLoss()
for epoch in range(1, 11):
    correct = 0
    for points, labels in loader:
        points, labels = points.to(device), labels.to(device)
        logits = model(points)
        loss = loss_fn(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        correct += (logits.argmax(1) == labels).sum().item()
    if epoch % 2 == 0:
        print(f"4. Training: epoch {epoch:2d}  loss {loss.item():.4f}  accuracy {correct / len(dataset):.2%}")

# 5. TRAINED MODEL -> EXPORT ------------------------------------------------------
# TorchScript turns the model into a file that can run without the Python code
# (in a C++ program, on a phone, ...). Chapter 15 covers this in depth.
model.eval().cpu()
example = torch.tensor([[0.0, 0.0], [0.9, 0.9]])
traced = torch.jit.trace(model, example)
traced.save(OUT / "circle_model.pt")
print("5. Exported TorchScript model ->", OUT / "circle_model.pt")

# 6. PRODUCTION: load the exported model and predict -------------------------------
loaded = torch.jit.load(OUT / "circle_model.pt")
with torch.no_grad():
    pred = loaded(example).argmax(1)
for p, c in zip(example.tolist(), pred.tolist()):
    print(f"6. Production: point {p} -> {'inside' if c else 'outside'} the circle")
