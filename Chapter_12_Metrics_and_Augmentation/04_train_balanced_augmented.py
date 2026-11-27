"""
Chapter 12 — Improving training with metrics and augmentation
Topic 4: Putting it together: training with precision/recall/F1, balancing and
         augmentation (book sections 12.3.4, 12.4.2, 12.6.2)

Runs the classification training app (common/luna_training.py, the Chapter 11 app plus
this chapter's improvements) in three configurations and compares them:

    1. unbalanced              (the Chapter 11 setup, now with precision/recall/F1)
    2. --balanced              (one positive per negative)
    3. --balanced --augmented  (plus flip/offset/scale/rotate/noise)

The best model of run 3 is saved as outputs/cls_model.best.state; Chapters 14 and 15 use it.

Run:
    python 04_train_balanced_augmented.py                 # all three runs, ~3 minutes on a GPU
    python 04_train_balanced_augmented.py --only augmented --epochs 10
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import outputs_dir
from common.luna_training import ClassificationTrainingApp

OUT = outputs_dir(__file__)

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--epoch-size", type=int, default=20000, help="samples per balanced epoch")
parser.add_argument("--num-workers", type=int, default=4)
parser.add_argument("--only", choices=["unbalanced", "balanced", "augmented"], default=None)
args = parser.parse_args()

runs = {
    "unbalanced": ["--model-name", "cls_unbalanced"],
    "balanced": ["--balanced", "--model-name", "cls_balanced"],
    "augmented": ["--balanced", "--augmented", "--model-name", "cls_model"],
}
if args.only:
    runs = {args.only: runs[args.only]}

results = {}
for name, extra in runs.items():
    print(f"\n{'=' * 30} {name} {'=' * 30}")
    app = ClassificationTrainingApp([
        "--epochs", str(args.epochs), "--epoch-size", str(args.epoch_size),
        "--num-workers", str(args.num_workers), "--out-dir", str(OUT),
        "--tb-prefix", "p2ch12", *extra, name])
    history = app.main()
    results[name] = history[-1]

print(f"\n{'run':12s} {'val precision':>14s} {'val recall':>11s} {'val F1':>7s} "
      f"{'neg correct':>12s} {'pos correct':>12s}")
for name, m in results.items():
    print(f"{name:12s} {m['pr/precision']:14.3f} {m['pr/recall']:11.3f} {m['pr/f1_score']:7.3f} "
          f"{m['correct/neg']:11.1f}% {m['correct/pos']:11.1f}%")
print("""
How to read this (book sections 12.4.2 and 12.6.2):
  * unbalanced: the model learns "never a nodule": recall (and F1) near 0.
  * balanced: recall jumps; the price is more false positives (lower precision).
  * augmented: training is harder (every sample looks a little different), so it needs
    more epochs to catch up, but it overfits less. Try --epochs 10 and compare again.
The validation set here is small (3 CT scans), so numbers jump around from run to run.""")
