"""
Chapter 8 — Using convolutions to generalize
Topic 4: Training our convnet: accuracy, saving/loading, and the GPU (book section 8.4)

Run:
    python 04_training_convnet.py                   # synthetic CIFAR-2, 100 epochs
    python 04_training_convnet.py --cifar            # real CIFAR-10 (download)
"""

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from convnet_training import OUT, device, get_loaders, train_and_validate, validate


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 8, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(8 * 8 * 8, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        out = F.max_pool2d(torch.tanh(self.conv1(x)), 2)
        out = F.max_pool2d(torch.tanh(self.conv2(out)), 2)
        out = out.view(-1, 8 * 8 * 8)
        out = torch.tanh(self.fc1(out))
        return self.fc2(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cifar", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    torch.manual_seed(0)

    train_loader, val_loader = get_loaders(real=args.cifar)
    print(f"Training Net on {device} for {args.epochs} epochs")
    model = Net()
    train_and_validate(model, train_loader, val_loader, args.epochs, name="baseline")
    print("(the fully connected model of Chapter 7 reached ~0.73 val accuracy on the synthetic data)")

    # 8.4.2 Saving and loading our model: save only the weights (the state_dict)
    torch.save(model.state_dict(), OUT / "birds_vs_airplanes.pt")
    print("\nSaved", OUT / "birds_vs_airplanes.pt")

    loaded_model = Net()                          # we need the class to rebuild the model
    loaded_model.load_state_dict(torch.load(OUT / "birds_vs_airplanes.pt",
                                            map_location=device))   # remaps GPU tensors if needed
    loaded_model.to(device)
    print("Loaded model accuracy:")
    validate(loaded_model, train_loader, val_loader)
