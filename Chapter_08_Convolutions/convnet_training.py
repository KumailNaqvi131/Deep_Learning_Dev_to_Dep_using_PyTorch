"""Chapter 8 helpers: data loaders, the training loop and accuracy (book sections 8.4-8.4.3).

Kept in one small module so every script in this chapter trains models the same way.
"""

import datetime
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from common import get_device, outputs_dir
from common.cifar import get_cifar2

OUT = outputs_dir(__file__)
device = get_device()


def get_loaders(real=False, batch_size=64):
    cifar2, cifar2_val = get_cifar2(real=real)
    train_loader = torch.utils.data.DataLoader(cifar2, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(cifar2_val, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def training_loop(n_epochs, optimizer, model, loss_fn, train_loader, l2_lambda=0.0, log_every=10):
    """The book's training loop (listing in 8.4), on the GPU, with optional L2 regularization."""
    for epoch in range(1, n_epochs + 1):
        model.train()
        loss_train = 0.0
        for imgs, labels in train_loader:
            imgs = imgs.to(device=device)        # move each batch to the same device as the model
            labels = labels.to(device=device)
            outputs = model(imgs)
            loss = loss_fn(outputs, labels)

            if l2_lambda:                        # weight decay by hand (section 8.5.2)
                l2_norm = sum(p.pow(2.0).sum() for p in model.parameters())
                loss = loss + l2_lambda * l2_norm

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_train += loss.item()

        if epoch == 1 or epoch % log_every == 0:
            print(f"  {datetime.datetime.now():%H:%M:%S} Epoch {epoch}, "
                  f"Training loss {loss_train / len(train_loader):.4f}")


def validate(model, train_loader, val_loader, verbose=True):
    model.eval()                                 # dropout off, batchnorm uses running stats
    accdict = {}
    for name, loader in [("train", train_loader), ("val", val_loader)]:
        correct = total = 0
        with torch.no_grad():
            for imgs, labels in loader:
                imgs, labels = imgs.to(device=device), labels.to(device=device)
                outputs = model(imgs)
                _, predicted = torch.max(outputs, dim=1)
                total += labels.shape[0]
                correct += int((predicted == labels).sum())
        accdict[name] = correct / total
        if verbose:
            print(f"  Accuracy {name}: {correct / total:.3f}")
    return accdict


def train_and_validate(model, train_loader, val_loader, n_epochs, lr=1e-2, l2_lambda=0.0, name=None):
    model = model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    training_loop(n_epochs, optimizer, model, nn.CrossEntropyLoss(), train_loader, l2_lambda=l2_lambda)
    acc = validate(model, train_loader, val_loader)
    if name:
        save_result(name, acc)
    return acc


def save_result(name, accdict):
    """Store accuracies in outputs/results.json so 07_compare_designs.py can plot them."""
    path = OUT / "results.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    results[name] = accdict
    path.write_text(json.dumps(results, indent=2))
