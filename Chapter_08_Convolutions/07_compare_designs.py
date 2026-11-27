"""
Chapter 8 — Using convolutions to generalize
Topic 7: Comparing the designs (book section 8.5.4, figure 8.13)

Reads the accuracies saved by 04, 05 and 06 (outputs/results.json), prints a table and,
if matplotlib is installed, draws the book's bar chart of train vs validation accuracy.

Run (after 04, 05 and 06):
    python 07_compare_designs.py
"""

import json
import sys

from convnet_training import OUT
from common import try_import_matplotlib

path = OUT / "results.json"
if not path.exists():
    sys.exit("No results yet: run 04_training_convnet.py, 05_* and 06_* first.")
results = json.loads(path.read_text())

order = ["baseline", "width", "l2 reg", "dropout", "batch_norm", "depth", "res", "res deep"]
names = [n for n in order if n in results] + [n for n in results if n not in order]

print(f"{'model':12s} {'train':>7s} {'val':>7s} {'gap':>7s}")
for n in names:
    tr, va = results[n]["train"], results[n]["val"]
    print(f"{n:12s} {tr:7.3f} {va:7.3f} {tr - va:7.3f}")

best = max(names, key=lambda n: results[n]["val"])
print(f"\nBest validation accuracy: {best} ({results[best]['val']:.3f})")
print("A large train/val gap means overfitting; regularization should shrink it.")

plt = try_import_matplotlib()
if plt:
    import numpy as np
    x = np.arange(len(names))
    fig = plt.figure(figsize=(9, 4))
    plt.bar(x - 0.2, [results[n]["train"] for n in names], width=0.4, label="train")
    plt.bar(x + 0.2, [results[n]["val"] for n in names], width=0.4, label="val")
    plt.xticks(x, names)
    plt.ylim(0.5, 1.0)
    plt.ylabel("accuracy")
    plt.legend()
    fig.tight_layout()
    fig.savefig(OUT / "compare_designs.png")
    print("Saved", OUT / "compare_designs.png")
