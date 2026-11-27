"""
Chapter 10 — Combining data sources into a unified dataset
Topic 4: A straightforward dataset implementation: LunaDataset (book section 10.5)

LunaDataset turns the candidate list into training samples:
    dataset[ndx] -> (candidate_t [1, 32, 48, 48],  pos_t [2] one-hot,  series_uid,  center_irc)

* caching: loading a CT is slow, so we keep recently used CTs in memory (lru_cache)
* train/validation split: every 10th candidate goes to validation (val_stride=10)

Run:
    python 04_luna_dataset.py
"""

import copy
import functools
import sys
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from common import outputs_dir
from common.luna_util import ensure_luna_data

OUT = outputs_dir(__file__)
getCandidateInfoList = import_module("01_parse_annotations").getCandidateInfoList
Ct = import_module("03_patient_coordinates").Ct


# 10.5.1 Caching ----------------------------------------------------------------------------------
# The book caches the Ct object with lru_cache(1) and the crops on disk with `diskcache`
# (real CTs are huge). Our synthetic CTs are small, so we keep several CTs in memory.
@functools.lru_cache(maxsize=32, typed=True)
def getCt(series_uid):
    return Ct(series_uid)


def getCtRawCandidate(series_uid, center_xyz, width_irc):
    ct = getCt(series_uid)
    ct_chunk, center_irc = ct.getRawCandidate(center_xyz, width_irc)
    return ct_chunk, center_irc


# 10.5.2-10.5.3 The dataset and the training/validation split -----------------------------------------
class LunaDataset(Dataset):
    def __init__(self, val_stride=0, isValSet_bool=None, series_uid=None):
        self.candidateInfo_list = copy.copy(getCandidateInfoList())   # copy: don't change the cache!

        if series_uid:
            self.candidateInfo_list = [x for x in self.candidateInfo_list if x.series_uid == series_uid]

        if isValSet_bool:
            assert val_stride > 0, val_stride
            self.candidateInfo_list = self.candidateInfo_list[::val_stride]   # every 10th sample
            assert self.candidateInfo_list
        elif val_stride > 0:
            del self.candidateInfo_list[::val_stride]                          # everything else
            assert self.candidateInfo_list

        print(f"{self!r}: {len(self.candidateInfo_list)} "
              f"{'validation' if isValSet_bool else 'training'} samples")

    def __len__(self):
        return len(self.candidateInfo_list)

    def __getitem__(self, ndx):
        candidateInfo_tup = self.candidateInfo_list[ndx]
        width_irc = (32, 48, 48)

        candidate_a, center_irc = getCtRawCandidate(
            candidateInfo_tup.series_uid, candidateInfo_tup.center_xyz, width_irc)

        candidate_t = torch.from_numpy(candidate_a).to(torch.float32)
        candidate_t = candidate_t.unsqueeze(0)          # add the channel dimension

        pos_t = torch.tensor([not candidateInfo_tup.isNodule_bool,
                              candidateInfo_tup.isNodule_bool], dtype=torch.long)
        return candidate_t, pos_t, candidateInfo_tup.series_uid, torch.tensor(center_irc)


if __name__ == "__main__":
    ensure_luna_data()
    ds = LunaDataset()
    candidate_t, pos_t, series_uid, center_irc = ds[0]
    print("\nds[0]:")
    print("  candidate_t", tuple(candidate_t.shape), candidate_t.dtype)
    print("  pos_t      ", pos_t.tolist(), "-> [not nodule, nodule]: this IS a nodule")
    print("  series_uid ", "..." + series_uid[-12:])
    print("  center_irc ", center_irc.tolist())

    train_ds = LunaDataset(val_stride=10, isValSet_bool=False)
    val_ds = LunaDataset(val_stride=10, isValSet_bool=True)
    print("\nBecause the list is sorted (nodules first, by size) and we take every 10th entry,")
    print("both sets get nodules of every size:")
    for name, d in (("train", train_ds), ("val", val_ds)):
        pos = [c for c in d.candidateInfo_list if c.isNodule_bool]
        sizes = sorted(c.diameter_mm for c in pos)
        print(f"  {name:5s}: {len(pos):3d} nodules, diameters {sizes[0]:.1f} .. {sizes[-1]:.1f} mm")

    # 10.5.4 Rendering the data: save the middle slices of a few positive and negative samples
    tiles = []
    for ndx in [0, 1, 2, len(ds) - 1, len(ds) - 2, len(ds) - 3]:
        t, pos, _, _ = ds[ndx]
        a = t[0, 16].numpy()
        tiles.append(((np.clip(a, -1000, 1000) + 1000) / 2000 * 255).astype(np.uint8))
    strip = np.concatenate(tiles, axis=1)
    Image.fromarray(strip).resize((strip.shape[1] * 3, strip.shape[0] * 3), Image.NEAREST).save(
        OUT / "samples_3pos_3neg.png")
    print("\nSaved middle slices of 3 nodules and 3 non-nodules ->", OUT / "samples_3pos_3neg.png")
