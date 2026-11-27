"""
Chapter 4 — Real-world data representation using tensors
Topic 2: 3D images: volumetric data (book section 4.2)

A CT scan is a stack of 2D slices: depth x height x width. With the (single) channel
dimension it becomes C x D x H x W, and a batch N x C x D x H x W.

The book reads a folder of DICOM files with imageio.volread. Here we read one CT from
the synthetic LUNA-style data (see Chapter 9), or a DICOM folder via --dicom-dir
(needs `pip install imageio pydicom`).

Run:
    python 02_volumetric_data.py
    python 02_volumetric_data.py --dicom-dir path/to/dicom_folder
"""

import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image

from common import outputs_dir
from common.luna_util import LUNA_DIR, ensure_luna_data, read_mhd

OUT = outputs_dir(__file__)
parser = argparse.ArgumentParser()
parser.add_argument("--dicom-dir", default=None)
args = parser.parse_args()

# 4.2.1 Loading a specialized format ---------------------------------------------------------
if args.dicom_dir:
    import imageio.v2 as imageio
    vol_arr = imageio.volread(args.dicom_dir, "DICOM")
else:
    ensure_luna_data()
    mhd_path = sorted(glob.glob(str(LUNA_DIR / "subset*" / "*.mhd")))[0]
    vol_arr, origin, spacing, _ = read_mhd(mhd_path)
    print("Loaded", Path(mhd_path).name[-20:], "| voxel size (x, y, z) mm:", np.round(spacing, 2))

print("volume array:", vol_arr.shape, vol_arr.dtype, "(slices x rows x columns)")
print("value range :", vol_arr.min(), "to", vol_arr.max(), "(Hounsfield units)")

vol = torch.from_numpy(vol_arr.astype(np.float32))
vol = torch.unsqueeze(vol, 0)           # add the channel dimension
print("as tensor   :", tuple(vol.shape), "(C x D x H x W)")
batch = vol.unsqueeze(0)
print("as a batch  :", tuple(batch.shape), "(N x C x D x H x W) -> ready for nn.Conv3d")

# Save three orthogonal views of the middle of the volume as images
d, h, w = vol_arr.shape
views = {"axial": vol_arr[d // 2], "coronal": vol_arr[:, h // 2, :], "sagittal": vol_arr[:, :, w // 2]}
for name, sl in views.items():
    img = ((np.clip(sl, -1000, 1000) + 1000) / 2000 * 255).astype(np.uint8)
    Image.fromarray(img).save(OUT / f"ct_{name}.png")
print("Saved axial/coronal/sagittal slices to", OUT)
