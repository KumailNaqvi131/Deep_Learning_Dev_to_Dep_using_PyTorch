"""
Chapter 14 — End-to-end nodule analysis, and where to go next
Topic 3: Reusing preexisting weights: fine-tuning a malignancy classifier
         (book sections 14.5.3-14.5.4)

We have few malignant/benign examples, but our nodule classifier (Chapter 12) already
learned useful features of nodules. Fine-tuning reuses them:

  * load the nodule classifier's weights
  * replace the head (a new Linear layer for the new question: benign or malignant?)
  * train only the last `--finetune-depth` blocks; freeze the rest (requires_grad=False)

    depth 1 -> only head_linear is trained (the features stay exactly as they were)
    depth 2 -> head_linear + block4 are trained

The metric is the AUC, to compare with the diameter baseline (02_*.py).
The depth-2 model is saved as outputs/mal_model.best.state for 04_nodule_analysis.py.

Run:
    python 03_finetune_malignancy.py
    python 03_finetune_malignancy.py --epochs 10
"""

import argparse
import sys
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import outputs_dir
from common.luna_dsets import MalignantLunaDataset
from common.luna_models import LunaModel
from common.luna_pretrained import cls_model_path
from common.luna_training import ClassificationTrainingApp

OUT = outputs_dir(__file__)
parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--epoch-size", type=int, default=5000)
parser.add_argument("--num-workers", type=int, default=4)
args = parser.parse_args()

pretrained = cls_model_path()
print("Starting from the nodule classifier:", pretrained)

# Which parameters does each depth train?
model = LunaModel()
blocks = [n for n, m in model.named_children() if len(list(m.parameters())) > 0]
print("blocks with parameters (tail -> head):", blocks)
for depth in (1, 2):
    trained = blocks[-depth:]
    n_trained = sum(p.numel() for n, p in model.named_parameters() if n.split(".")[0] in trained)
    print(f"  --finetune-depth {depth}: trains {trained}, {n_trained:,} of "
          f"{sum(p.numel() for p in model.parameters()):,} parameters")

results = {}
for depth, name in [(1, "mal_finetune_depth1"), (2, "mal_model")]:
    print(f"\n{'=' * 25} fine-tuning depth {depth} {'=' * 25}")
    app = ClassificationTrainingApp([
        "--malignant", "--balanced", "--epochs", str(args.epochs), "--epoch-size", str(args.epoch_size),
        "--num-workers", str(args.num_workers), "--finetune", str(pretrained),
        "--finetune-depth", str(depth), "--out-dir", str(OUT), "--model-name", name,
        "--tb-prefix", "p2ch14", f"finetune_depth{depth}"])
    history = app.main()
    results[depth] = max(m["auc"] for m in history)

diameter_roc = import_module("02_malignancy_diameter_baseline").diameter_roc
val = MalignantLunaDataset(val_stride=10, isValSet_bool=True)
_, _, _, auc_diam = diameter_roc(val.ben_list + val.mal_list)

print(f"\n{'model':28s} {'val AUC':>8s}")
print(f"{'diameter baseline':28s} {auc_diam:8.3f}")
for depth, auc in results.items():
    print(f"{f'fine-tuned, depth {depth}':28s} {auc:8.3f}")
print("\nWith only ~10 validation nodules these AUCs are noisy. On the real data the book gets")
print("0.888 for depth 1 and 0.911 for depth 2, versus 0.901 for the diameter baseline:")
print("only training deeper layers beats the simple baseline.")
