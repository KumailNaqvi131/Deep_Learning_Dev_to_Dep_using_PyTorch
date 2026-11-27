"""
Chapter 12 — Improving training with metrics and augmentation
Topic 3: Preventing overfitting with data augmentation (book sections 12.5-12.6)

With balancing, the model sees the same ~90 nodules over and over and starts to
memorise them (overfitting). Augmentation makes each repetition slightly different,
using changes that do not change the answer ("still a nodule"):

    mirroring   flip each axis with probability 0.5
    shifting    move by up to +-10% of the crop
    scaling     zoom by up to +-20%
    rotating    any angle, but only within the slice plane (voxels are not cubes)
    noise       add Gaussian noise (sigma 25 HU)

All geometric changes go into ONE 4x4 affine matrix, applied with F.affine_grid +
F.grid_sample (book listings 12.11-12.17).

Run:
    python 03_data_augmentation.py
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from common import outputs_dir
from common.luna_dsets import getCandidateInfoList, getCtRawCandidate

OUT = outputs_dir(__file__)


def getCtAugmentedCandidate(augmentation_dict, series_uid, center_xyz, width_irc):
    ct_chunk, _pos_chunk, center_irc = getCtRawCandidate(series_uid, center_xyz, width_irc)
    ct_t = torch.tensor(ct_chunk).unsqueeze(0).unsqueeze(0).to(torch.float32)  # [1, 1, I, R, C]

    transform_t = torch.eye(4)                       # start from "do nothing"
    for i in range(3):
        if "flip" in augmentation_dict:
            if random.random() > 0.5:
                transform_t[i, i] *= -1
        if "offset" in augmentation_dict:
            offset_float = augmentation_dict["offset"]
            random_float = random.random() * 2 - 1   # uniform in -1..1
            transform_t[i, 3] = offset_float * random_float
        if "scale" in augmentation_dict:
            scale_float = augmentation_dict["scale"]
            random_float = random.random() * 2 - 1
            transform_t[i, i] *= 1.0 + scale_float * random_float

    if "rotate" in augmentation_dict:
        angle_rad = random.random() * math.pi * 2
        s, c = math.sin(angle_rad), math.cos(angle_rad)
        rotation_t = torch.tensor([[c, -s, 0, 0],
                                   [s, c, 0, 0],
                                   [0, 0, 1, 0],
                                   [0, 0, 0, 1]])
        transform_t @= rotation_t

    affine_t = F.affine_grid(transform_t[:3].unsqueeze(0).to(torch.float32),
                             list(ct_t.size()), align_corners=False)
    augmented_chunk = F.grid_sample(ct_t, affine_t, padding_mode="border", align_corners=False)

    if "noise" in augmentation_dict:
        noise_t = torch.randn_like(augmented_chunk)
        noise_t *= augmentation_dict["noise"]
        augmented_chunk += noise_t

    return augmented_chunk[0], center_irc


def to_gray(t2d):
    return ((np.clip(t2d, -1000, 1000) + 1000) / 2000 * 255).astype(np.uint8)


if __name__ == "__main__":
    random.seed(0)
    torch.manual_seed(0)
    nodule = [c for c in getCandidateInfoList() if c.isNodule_bool][10]
    args = (nodule.series_uid, nodule.center_xyz, (32, 48, 48))

    variants = {
        "original": {},
        "flip": {"flip": True},
        "offset": {"offset": 0.1},
        "scale": {"scale": 0.2},
        "rotate": {"rotate": True},
        "noise": {"noise": 25.0},
        "all": {"flip": True, "offset": 0.1, "scale": 0.2, "rotate": True, "noise": 25.0},
    }
    rows = []
    for name, aug in variants.items():
        tiles = []
        for _ in range(4):           # 4 random draws of each augmentation
            chunk, _ = getCtAugmentedCandidate(aug, *args)
            tiles.append(to_gray(chunk[0, 16].numpy()))
        rows.append(np.concatenate(tiles, axis=1))
        print(f"{name:9s} -> crop shape {tuple(chunk.shape)}, mean {chunk.mean():8.1f} HU")
    grid = np.concatenate(rows, axis=0)
    Image.fromarray(grid).resize((grid.shape[1] * 3, grid.shape[0] * 3), Image.NEAREST).save(
        OUT / "augmentations.png")
    print("Saved a grid (rows: " + ", ".join(variants) + "; 4 random draws each) ->",
          OUT / "augmentations.png")
