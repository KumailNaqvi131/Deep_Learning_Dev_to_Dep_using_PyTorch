"""
Chapter 12 — Improving training with metrics and augmentation
Topic 1: False positives and negatives; precision, recall and the F1 score
         (book sections 12.2-12.3)

The book's guard dogs:
  * Roxie barks at everything: she never misses a burglar (high RECALL) but most of her
    alarms are false (low PRECISION).
  * Preston only barks when he is sure: his alarms are real (high precision) but he
    misses most burglars (low recall).

    recall    = TP / (TP + FN)    "of all real nodules, how many did we find?"
    precision = TP / (TP + FP)    "of everything we flagged, how much was real?"
    F1        = 2 * p * r / (p + r)   high only if BOTH are high

Run:
    python 01_precision_recall_f1.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from common import outputs_dir, try_import_matplotlib

OUT = outputs_dir(__file__)


def confusion(label_t, pred_t):
    tp = int((label_t & pred_t).sum())
    fp = int((~label_t & pred_t).sum())
    fn = int((label_t & ~pred_t).sum())
    tn = int((~label_t & ~pred_t).sum())
    return tp, fp, fn, tn


def precision_recall_f1(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


# 1000 nights, 10 burglaries
torch.manual_seed(0)
burglar = torch.zeros(1000, dtype=torch.bool)
burglar[torch.randperm(1000)[:10]] = True

dogs = {
    "Roxie (barks at everything)": torch.ones(1000, dtype=torch.bool),
    "Preston (barks only when sure)": burglar & (torch.rand(1000) < 0.2),
    "Never barks": torch.zeros(1000, dtype=torch.bool),
    "A good dog": (burglar & (torch.rand(1000) < 0.9)) | (torch.rand(1000) < 0.01),
}
print(f"{'dog':32s} {'TP':>3s} {'FP':>4s} {'FN':>3s} {'TN':>4s} {'accuracy':>9s} "
      f"{'precision':>9s} {'recall':>7s} {'F1':>6s}")
for name, barks in dogs.items():
    tp, fp, fn, tn = confusion(burglar, barks)
    p, r, f1 = precision_recall_f1(tp, fp, fn)
    acc = (tp + tn) / 1000
    print(f"{name:32s} {tp:3d} {fp:4d} {fn:3d} {tn:4d} {acc:9.3f} {p:9.3f} {r:7.3f} {f1:6.3f}")
print("\n'Never barks' has 99% accuracy, like our Chapter 11 model, and an F1 score of 0.")

# 12.3.3 Why F1 and not the average or the minimum? ------------------------------------------
print("\nCombining precision and recall into one score:")
print(f"{'precision':>9s} {'recall':>7s} {'mean':>6s} {'min':>6s} {'F1':>6s}")
for p, r in [(1.0, 0.0), (0.9, 0.1), (0.5, 0.5), (0.8, 0.6), (0.99, 0.95)]:
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    print(f"{p:9.2f} {r:7.2f} {(p + r) / 2:6.3f} {min(p, r):6.3f} {f1:6.3f}")
print("The mean rewards a useless extreme (1.0, 0.0); F1 punishes it but still")
print("rewards improving either number, unlike min().")

# The same metric code as in the training app (logMetrics), on a metrics tensor
labels = burglar.float()
probabilities = torch.where(burglar, torch.rand(1000) * 0.5 + 0.5, torch.rand(1000) * 0.6)
neg_label, neg_pred = labels <= 0.5, probabilities <= 0.5
pos_label, pos_pred = ~neg_label, ~neg_pred
truePos = int((pos_label & pos_pred).sum())
falsePos = int((neg_label & pos_pred).sum())
falseNeg = int((pos_label & neg_pred).sum())
p, r, f1 = precision_recall_f1(truePos, falsePos, falseNeg)
print(f"\nlogMetrics-style: TP {truePos}, FP {falsePos}, FN {falseNeg} -> "
      f"precision {p:.3f}, recall {r:.3f}, F1 {f1:.3f}")

plt = try_import_matplotlib()
if plt:
    import numpy as np
    pp, rr = np.meshgrid(np.linspace(0.01, 1, 100), np.linspace(0.01, 1, 100))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (name, z) in zip(axes, [("mean", (pp + rr) / 2), ("min", np.minimum(pp, rr)),
                                    ("F1", 2 * pp * rr / (pp + rr))]):
        ax.contourf(pp, rr, z, levels=20)
        ax.set_title(name)
        ax.set_xlabel("precision")
        ax.set_ylabel("recall")
    fig.tight_layout()
    fig.savefig(OUT / "precision_recall_scores.png")
    print("Saved", OUT / "precision_recall_scores.png")
