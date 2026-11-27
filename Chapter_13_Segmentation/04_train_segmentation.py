"""
Chapter 13 — Using segmentation to find suspected nodules
Topic 4: Updating the training script for segmentation (book sections 13.6-13.7)

Runs SegmentationTrainingApp (common/luna_training.py). Compared with the classifier:
  * model: UNetWrapper + SegmentationAugmentation (on the GPU)
  * optimizer: Adam (13.6.2) - less tuning of the learning rate needed
  * loss: Dice + 8 x false-negative Dice (13.6.3)
  * metrics: per-pixel true positives / false negatives / false positives, precision,
    recall and F1 (13.6.5); false positives are reported as % of the nodule pixels, so
    they can be much more than 100%
  * images: validation slices with predictions coloured in (13.6.4):
        green = found nodule pixels, red = false positives, orange = missed nodule pixels
  * saving: the model with the best validation RECALL is kept (13.6.6)

The best model is saved as outputs/seg_model.best.state (used by Chapters 14 and 15).

Run:
    python 04_train_segmentation.py                 # 5 epochs x 8000 crops, ~1 minute on a GPU
    python 04_train_segmentation.py --epochs 20 --augmented
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import outputs_dir
from common.luna_training import SegmentationTrainingApp

OUT = outputs_dir(__file__)

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--out-dir" not in argv:
        argv = ["--out-dir", str(OUT), "--tb-prefix", "p2ch13"] + argv
    if not any(a.startswith("--augment") for a in argv):
        argv = ["--augmented"] + argv      # the book trains with all augmentations on
    history = SegmentationTrainingApp(argv).main()

    print(f"\n{'epoch':>5s} {'loss':>7s} {'precision':>9s} {'recall':>7s} {'F1':>6s}")
    for m in history:
        print(f"{m['epoch']:5d} {m['loss/all']:7.4f} {m['pr/precision']:9.4f} "
              f"{m['pr/recall']:7.4f} {m['pr/f1_score']:6.4f}")
    print("\nThe loss makes a missed nodule pixel 8x more expensive than a false alarm, so the")
    print("model favours recall: find (nearly) every nodule, and let the classifier in")
    print("Chapter 14 reject the false positives. (On real LUNA data precision is far lower.)")
    print("See the coloured validation images in", OUT)
