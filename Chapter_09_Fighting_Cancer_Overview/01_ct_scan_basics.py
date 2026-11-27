"""
Chapter 9 — Using PyTorch to fight cancer
Topic 1: What is a CT scan, exactly? (book sections 9.1-9.3)

A CT scan is a 3D array of *voxels* (volumetric pixels). Each voxel holds the X-ray
density of the body at that spot, in Hounsfield units (HU):
    air ~ -1000 HU,   fat ~ -100 HU,   water 0 HU,   soft tissue ~ +40 HU,   bone > +400 HU
Lungs are mostly air (very dark); nodules are lumps of tissue inside them (bright spots).

This script loads one CT (synthetic LUNA-style data, generated on first run), prints
its HU statistics, and saves the slice through a nodule with the nodule marked.

Run:
    python 01_ct_scan_basics.py
"""

import csv
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image, ImageDraw

from common import outputs_dir
from common.luna_util import LUNA_DIR, ensure_luna_data, read_mhd, xyz2irc

OUT = outputs_dir(__file__)
ensure_luna_data()

# Pick the first annotated nodule and load its CT
with open(LUNA_DIR / "annotations.csv") as f:
    series_uid, *xyz, diameter = next(row for row in list(csv.reader(f))[1:])
center_xyz, diameter = tuple(float(v) for v in xyz), float(diameter)
mhd = glob.glob(str(LUNA_DIR / "subset*" / f"{series_uid}.mhd"))[0]
ct_a, origin_xyz, vxSize_xyz, direction = read_mhd(mhd)

print("series_uid  :", series_uid)
print("CT shape    :", ct_a.shape, "(slices, rows, columns)")
print("voxel size  :", np.round(vxSize_xyz, 3), "mm (x, y, z) -> voxels are NOT cubes")
print(f"scan volume : {ct_a.shape[2] * vxSize_xyz[0]:.0f} x {ct_a.shape[1] * vxSize_xyz[1]:.0f} "
      f"x {ct_a.shape[0] * vxSize_xyz[2]:.0f} mm")

# Hounsfield units: what fraction of the scan is what?
total = ct_a.size
for name, lo, hi in [("outside field of view", -5000, -1001), ("air", -1001, -900),
                     ("lung tissue", -900, -500), ("fat", -500, -50), ("soft tissue/water", -50, 200),
                     ("bone / calcification", 200, 5000)]:
    frac = ((ct_a > lo) & (ct_a <= hi)).sum() / total
    print(f"  {name:24s} ({lo:6d}, {hi:5d}] HU: {frac:6.1%}")

center_irc = xyz2irc(center_xyz, origin_xyz, vxSize_xyz, direction)
nodule_voxels = (4 / 3 * np.pi * (diameter / 2) ** 3) / np.prod(vxSize_xyz)
print(f"\nnodule at xyz {np.round(center_xyz, 1)} mm -> voxel (index, row, col) {tuple(center_irc)}")
print(f"diameter {diameter:.1f} mm -> about {nodule_voxels:.0f} voxels out of {total:,} "
      f"({nodule_voxels / total:.4%} of the scan!)")

# Save the slice with the nodule, marked with a circle
sl = np.clip(ct_a[center_irc.index], -1000, 1000)
img = Image.fromarray(((sl + 1000) / 2000 * 255).astype(np.uint8)).convert("RGB")
scale = 3
img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
r = diameter / vxSize_xyz[0] / 2 * scale + 6
cx, cy = center_irc.col * scale, center_irc.row * scale
ImageDraw.Draw(img).ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 0, 0), width=2)
img.save(OUT / "ct_slice_with_nodule.png")
print("Saved", OUT / "ct_slice_with_nodule.png")

print("""
The plan for Part 2 (book figure 9.5):
  1. Data loading    (Ch. 10)  CT files + CSV annotations -> sample tensors
  2. Segmentation    (Ch. 13)  find voxels that might be nodules
  3. Grouping        (Ch. 14)  group flagged voxels into candidate nodules
  4. Classification  (Ch. 11-12) nodule or not? (then Ch. 14: benign or malignant?)
  5. Diagnosis       (Ch. 14)  combine everything into a per-patient answer
""")
