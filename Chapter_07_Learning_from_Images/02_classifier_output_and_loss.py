"""
Chapter 7 — Telling birds from airplanes: Learning from images
Topic 2: Building the dataset, a fully connected model, softmax and a loss for
         classifying (book sections 7.2.1-7.2.4)

* CIFAR-2: keep only airplanes and birds, relabelled 0 and 1
* a fully connected model: flatten 3x32x32 = 3072 inputs -> 512 hidden -> 2 outputs
* softmax turns the 2 outputs into probabilities that sum to 1
* the loss: negative log likelihood of the correct class (nn.LogSoftmax + nn.NLLLoss,
  or nn.CrossEntropyLoss on raw outputs, which does both)

Run:
    python 02_classifier_output_and_loss.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from common.cifar import get_cifar2

torch.manual_seed(0)
parser = argparse.ArgumentParser()
parser.add_argument("--cifar", action="store_true", help="use the real CIFAR-10 (download)")
args = parser.parse_args()

# 7.2.1 Building the dataset -----------------------------------------------------------------
cifar2, cifar2_val = get_cifar2(real=args.cifar)
class_names = ["airplane", "bird"]
print(f"cifar2: {len(cifar2)} training and {len(cifar2_val)} validation images")

# 7.2.2 A fully connected model -----------------------------------------------------------------
n_out = 2
model = nn.Sequential(
    nn.Linear(3072, 512),     # 3072 = 3 * 32 * 32 input features: every pixel of every channel
    nn.Tanh(),
    nn.Linear(512, n_out),
)


# 7.2.4 Representing the output as probabilities: softmax ------------------------------------------
def softmax(x):
    return torch.exp(x) / torch.exp(x).sum()


x = torch.tensor([1.0, 2.0, 3.0])
print("\nsoftmax(x)          :", softmax(x), "sum =", softmax(x).sum().item())

softmax_module = nn.Softmax(dim=1)          # dim=1: normalise across classes, per sample
x = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
print("nn.Softmax(dim=1)(x):\n", softmax_module(x))

model = nn.Sequential(nn.Linear(3072, 512), nn.Tanh(), nn.Linear(512, 2), nn.Softmax(dim=1))

# Run one image through the (untrained) model
img, label = cifar2[0]
img_batch = img.view(-1).unsqueeze(0)       # [3, 32, 32] -> [3072] -> [1, 3072]
out = model(img_batch)
print("\nuntrained output for one image:", out, "| true label:", class_names[label])
_, index = torch.max(out, dim=1)
print("predicted class index:", index.item())

# 7.2.5 A loss for classifying -------------------------------------------------------------------------
# NLL loss = -log(probability of the correct class). Use LogSoftmax (numerically stable) + NLLLoss.
model = nn.Sequential(nn.Linear(3072, 512), nn.Tanh(), nn.Linear(512, 2), nn.LogSoftmax(dim=1))
loss = nn.NLLLoss()
out = model(img_batch)
print("\nNLL loss for this image:", loss(out, torch.tensor([label])).item())

# Why NLL and not MSE? When the prediction is badly wrong, NLL still has a large slope,
# while MSE flattens out, so learning from big mistakes is slow.
print("\nloss (and its slope) as the probability of the correct class goes from bad to good:")
print(f"{'p(correct)':>12s} {'NLL':>8s} {'dNLL/dp':>9s} {'MSE':>8s} {'dMSE/dp':>9s}")
for p in [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99]:
    nll, dnll = -torch.log(torch.tensor(p)).item(), -1 / p
    mse, dmse = (1 - p) ** 2, -2 * (1 - p)      # one-hot target [0, 1], prediction [1-p, p]
    print(f"{p:12.2f} {nll:8.3f} {dnll:9.2f} {mse:8.3f} {dmse:9.2f}")

# CrossEntropyLoss = LogSoftmax + NLLLoss, applied to raw scores (logits)
logits_model = nn.Sequential(nn.Linear(3072, 512), nn.Tanh(), nn.Linear(512, 2))
logits = logits_model(img_batch)
ce = nn.CrossEntropyLoss()(logits, torch.tensor([label]))
nll = nn.NLLLoss()(nn.LogSoftmax(dim=1)(logits), torch.tensor([label]))
print(f"\nCrossEntropyLoss {ce.item():.6f} == LogSoftmax+NLLLoss {nll.item():.6f}")
