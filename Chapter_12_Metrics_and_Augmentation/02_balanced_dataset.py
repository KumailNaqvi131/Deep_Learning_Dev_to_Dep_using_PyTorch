"""
Chapter 12 — Improving training with metrics and augmentation
Topic 2: What does an ideal dataset look like? Balancing positives and negatives
         (book section 12.4)

With 100 negatives per positive, the gradient is dominated by negatives and the model
learns "always say no". Fix: show the model positives as often as negatives, by
*sampling* (not by duplicating data on disk):

    ratio_int = 1  ->  indexes go  pos, neg, pos, neg, ...
    ratio_int = 2  ->  pos, neg, neg, pos, neg, neg, ...

Each epoch has a fixed number of samples (the positives repeat, the negatives cycle
through), and we reshuffle both lists every epoch.

Run:
    python 02_balanced_dataset.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from torch.utils.data import Dataset

from common.luna_dsets import LunaDataset


class BalancedIndexDemo(Dataset):
    """The indexing logic of LunaDataset.__getitem__ (book listing 12.7), on plain lists."""

    def __init__(self, pos_list, neg_list, ratio_int):
        self.pos_list, self.negative_list, self.ratio_int = pos_list, neg_list, ratio_int

    def __len__(self):
        return 20                       # the book uses 200,000 samples per "epoch"

    def __getitem__(self, ndx):
        if self.ratio_int:
            pos_ndx = ndx // (self.ratio_int + 1)
            if ndx % (self.ratio_int + 1):                 # not a multiple: a negative
                neg_ndx = ndx - 1 - pos_ndx
                neg_ndx %= len(self.negative_list)         # wrap around when we run out
                return self.negative_list[neg_ndx]
            else:                                          # a multiple of ratio+1: a positive
                pos_ndx %= len(self.pos_list)
                return self.pos_list[pos_ndx]
        return (self.pos_list + self.negative_list)[ndx]


pos = ["P0", "P1", "P2"]
neg = [f"n{i}" for i in range(10)]
for ratio in (1, 2):
    demo = BalancedIndexDemo(pos, neg, ratio)
    print(f"ratio_int={ratio}:", " ".join(demo[i] for i in range(len(demo))))

# The real dataset (common/luna_dsets.py) uses exactly this logic
print()
unbalanced = LunaDataset(val_stride=10, isValSet_bool=False)
balanced = LunaDataset(val_stride=10, isValSet_bool=False, ratio_int=1, epoch_size=2000)

def positive_fraction(ds, n=400):
    return sum(int(ds[i][2]) for i in range(n)) / n

print(f"\nunbalanced: {len(unbalanced)} samples per epoch, "
      f"{positive_fraction(unbalanced):.1%} positives in the first 400")
print(f"balanced  : {len(balanced)} samples per epoch, "
      f"{positive_fraction(balanced):.1%} positives in the first 400")
balanced.shuffleSamples()      # called by the training loop at the start of every epoch
print("after shuffleSamples(), sample 0 is a different nodule:",
      "..." + balanced[0][3][-8:], tuple(balanced[0][4].tolist()))
