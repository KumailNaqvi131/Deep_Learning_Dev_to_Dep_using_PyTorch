"""
Chapter 13 — Using segmentation to find suspected nodules
Topic 2: Updating the dataset for segmentation (book section 13.5)

1. Ground truth masks (13.5.3): LUNA only gives nodule centres and diameters, not
   per-voxel outlines. Ct.buildAnnotationMask builds a rough mask: from each centre,
   walk outwards along each axis while the density stays above -700 HU (still "solid",
   not lung air), take that bounding box, and keep only the dense voxels inside it.

2. Luna2dSegmentationDataset (13.5.4): VALIDATION samples are whole slices (all slices
   that contain nodule voxels), with 3 slices of context above and below as channels.

3. TrainingLuna2dSegmentationDataset (13.5.6): TRAINING samples are random 64x64 crops
   around nodules, so every training sample contains some positive pixels.

The code lives in common/luna_dsets.py; this script shows what it produces.

Run:
    python 02_segmentation_dataset.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from common import outputs_dir
from common.luna_dsets import (Luna2dSegmentationDataset, TrainingLuna2dSegmentationDataset,
                               getCandidateInfoList, getCt)
from common.luna_training import overlay_image

OUT = outputs_dir(__file__)

# 1. The mask for one CT ---------------------------------------------------------------------------
nodule = next(c for c in getCandidateInfoList() if c.isNodule_bool)
ct = getCt(nodule.series_uid)
print("CT", ct.hu_a.shape, "| nodules in this CT:", len(ct.positiveInfo_list))
print("mask voxels:", int(ct.positive_mask.sum()), f"({ct.positive_mask.mean():.4%} of the CT)")
print("slices containing nodule voxels:", ct.positive_indexes)

slice_ndx = ct.positive_indexes[len(ct.positive_indexes) // 2]
img = overlay_image(ct.hu_a[slice_ndx], ct.positive_mask[slice_ndx], ct.positive_mask[slice_ndx])
Image.fromarray(img).resize((480, 480), Image.NEAREST).save(OUT / "mask_example.png")
print("Saved slice", slice_ndx, "with its mask in green ->", OUT / "mask_example.png")

# 2. Validation dataset: full slices -------------------------------------------------------------------
val_ds = Luna2dSegmentationDataset(val_stride=10, isValSet_bool=True, contextSlices_count=3)
ct_t, pos_t, series_uid, slice_ndx = val_ds[0]
print(f"\nvalidation sample: ct_t {tuple(ct_t.shape)} (7 slices as channels), "
      f"pos_t {tuple(pos_t.shape)} {pos_t.dtype}, slice {slice_ndx}")

# 3. Training dataset: 64x64 crops around nodules ------------------------------------------------------
train_ds = TrainingLuna2dSegmentationDataset(val_stride=10, isValSet_bool=False, contextSlices_count=3)
tiles = []
for i in range(6):
    ct_t, pos_t, series_uid, slice_ndx = train_ds[i]
    tiles.append(overlay_image(ct_t[3].numpy(), pos_t[0].numpy(), pos_t[0].numpy()))
print(f"training sample:   ct_t {tuple(ct_t.shape)}, pos_t {tuple(pos_t.shape)} {pos_t.dtype}")
strip = np.concatenate(tiles, axis=1)
Image.fromarray(strip).resize((strip.shape[1] * 3, strip.shape[0] * 3), Image.NEAREST).save(
    OUT / "training_crops.png")
print("Saved 6 random training crops ->", OUT / "training_crops.png")
print(f"\n{len(train_ds)} training samples per epoch, drawn from {len(train_ds.pos_list)} nodules; "
      f"{len(val_ds)} validation slices")
