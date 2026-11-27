"""
Chapter 14 — End-to-end nodule analysis, and where to go next
Topic 1: Independence of the validation set (book section 14.2)

In Chapter 10 we put every 10th *candidate* into the validation set. But candidates
from the same CT scan (same patient, same scanner) are not independent: the model can
learn something about a patient from training candidates and get rewarded for it on
validation candidates of that same patient. That makes validation scores too optimistic.

The fix: split by *CT scan* (series_uid). And because the segmentation and
classification models are chained, both must use the SAME validation CTs.

Run:
    python 01_independent_validation_set.py
"""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.luna_dsets import (Luna2dSegmentationDataset, LunaDataset, getCandidateInfoList,
                               split_series)

candidates = getCandidateInfoList()

# Chapter 10 style: every 10th candidate ----------------------------------------------------------
val_by_candidate = candidates[::10]
train_by_candidate = copy.copy(candidates)
del train_by_candidate[::10]
val_series = {c.series_uid for c in val_by_candidate}
train_series = {c.series_uid for c in train_by_candidate}
print("split by candidate:")
print(f"  {len(train_series)} CTs in training, {len(val_series)} CTs in validation, "
      f"{len(train_series & val_series)} CTs in BOTH  <- leakage")

# Chapter 14 style: every 10th CT -------------------------------------------------------------------
all_series = {c.series_uid for c in candidates}
val_series = set(split_series(all_series, 10, True))
train_series = set(split_series(all_series, 10, False))
print("split by CT scan:")
print(f"  {len(train_series)} CTs in training, {len(val_series)} CTs in validation, "
      f"{len(train_series & val_series)} CTs in both")

# The classification and segmentation datasets use the same split function
cls_val = LunaDataset(val_stride=10, isValSet_bool=True)
seg_val = Luna2dSegmentationDataset(val_stride=10, isValSet_bool=True)
same = set(cls_val.series_list) == set(seg_val.series_list)
print(f"\nclassifier and segmenter validate on the same CTs: {same}")
print("-> the end-to-end pipeline (04_nodule_analysis.py) can be judged on CTs that")
print("   neither model has seen during training.")
