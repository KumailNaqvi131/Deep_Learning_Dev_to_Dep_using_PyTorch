"""
Chapter 7 — Telling birds from airplanes: Learning from images
Topic 3: Training the classifier, and the limits of going fully connected
         (book sections 7.2.6-7.2.7)

* minibatches with DataLoader (instead of one sample at a time)
* accuracy on the training and validation sets
* a deeper fully connected model with nn.CrossEntropyLoss
* counting parameters: why fully connected layers do not scale to images
* a fully connected net is not translation invariant: shifting the image changes the answer

Run:
    python 03_training_the_classifier.py              # synthetic data, 20 epochs
    python 03_training_the_classifier.py --cifar --epochs 100
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.optim as optim

from common import get_device, set_seed
from common.cifar import get_cifar2

parser = argparse.ArgumentParser()
parser.add_argument("--cifar", action="store_true", help="use the real CIFAR-10 (download)")
parser.add_argument("--epochs", type=int, default=20)
args = parser.parse_args()

set_seed(0)
device = get_device()
cifar2, cifar2_val = get_cifar2(real=args.cifar)

# Minibatches: shuffle each epoch, 64 images per gradient step
train_loader = torch.utils.data.DataLoader(cifar2, batch_size=64, shuffle=True)
val_loader = torch.utils.data.DataLoader(cifar2_val, batch_size=64, shuffle=False)


def train(model, loss_fn, n_epochs, lr=1e-2):
    optimizer = optim.SGD(model.parameters(), lr=lr)
    for epoch in range(1, n_epochs + 1):
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            batch_size = imgs.shape[0]
            outputs = model(imgs.view(batch_size, -1))      # flatten each image to 3072 values
            loss = loss_fn(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch == 1 or epoch % 5 == 0:
            print(f"  Epoch: {epoch}, Loss: {float(loss):f}")


def accuracy(model, loader):
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs.view(imgs.shape[0], -1))
            _, predicted = torch.max(outputs, dim=1)
            total += labels.shape[0]
            correct += int((predicted == labels).sum())
    return correct / total


# The book's first model: LogSoftmax + NLLLoss ------------------------------------------------------
model = nn.Sequential(nn.Linear(3072, 512), nn.Tanh(), nn.Linear(512, 2), nn.LogSoftmax(dim=1)).to(device)
print("Model 1: 3072 -> 512 -> 2 with NLLLoss")
train(model, nn.NLLLoss(), args.epochs)
print(f"Accuracy: train {accuracy(model, train_loader):.3f}, val {accuracy(model, val_loader):.3f}")

# A bigger model, raw outputs + CrossEntropyLoss ----------------------------------------------------
model = nn.Sequential(
    nn.Linear(3072, 1024), nn.Tanh(),
    nn.Linear(1024, 512), nn.Tanh(),
    nn.Linear(512, 128), nn.Tanh(),
    nn.Linear(128, 2),
).to(device)
print("\nModel 2: 3072 -> 1024 -> 512 -> 128 -> 2 with CrossEntropyLoss")
train(model, nn.CrossEntropyLoss(), args.epochs)
train_acc, val_acc = accuracy(model, train_loader), accuracy(model, val_loader)
print(f"Accuracy: train {train_acc:.3f}, val {val_acc:.3f}")
print(f"-> gap of {train_acc - val_acc:.3f}: the more parameters, the more the model memorizes "
      "the training set (overfitting)")

# How many parameters? ---------------------------------------------------------------------------------
numel_list = [p.numel() for p in model.parameters() if p.requires_grad]
print("\nparameters of model 2:", sum(numel_list), numel_list)
first_model = nn.Sequential(nn.Linear(3072, 512), nn.Tanh(), nn.Linear(512, 2))
print("parameters of model 1:", sum(p.numel() for p in first_model.parameters()))
print("a single Linear(1024*1024*3 -> 1024) for a 1-megapixel image:",
      f"{(1024 * 1024 * 3) * 1024 + 1024:,} parameters (~12 GB of float32)!")

# 7.2.7 The limits of going fully connected: translation -----------------------------------------------
# The model has a separate weight for every pixel position, so it has to learn
# "airplane in the top-left" and "airplane in the bottom-right" separately.
print("\nShifting the validation images by a few pixels (np.roll):")
model.eval()
for shift in [0, 4, 8]:
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = torch.roll(imgs, shifts=(shift, shift), dims=(2, 3)).to(device)
            pred = model(imgs.view(imgs.shape[0], -1)).argmax(1).cpu()
            correct += int((pred == labels).sum())
            total += len(labels)
    print(f"  shift {shift} px -> val accuracy {correct / total:.3f}")
print("Convolutions (Chapter 8) fix this by sharing the same weights at every position.")
