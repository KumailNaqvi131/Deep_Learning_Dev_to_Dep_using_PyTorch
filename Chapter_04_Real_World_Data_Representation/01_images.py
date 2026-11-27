"""
Chapter 4 — Real-world data representation using tensors
Topic 1: Working with images (book section 4.1)

An image is a grid of pixels: H x W x C (channels last) when loaded from a file.
PyTorch wants C x H x W (channels first), and batches N x C x H x W. Then we convert
to floating point and normalise.

The book loads `bobby.jpg` and a folder of cat photos. We generate a few cartoon
cat images instead (or pass --image-dir to use your own .png/.jpg files).

Run:
    python 01_images.py
    python 01_images.py --image-dir path/to/photos
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image

from common import DATA_ROOT
from common.cifar import draw_cartoon

parser = argparse.ArgumentParser()
parser.add_argument("--image-dir", default=None)
args = parser.parse_args()

data_dir = Path(args.image_dir) if args.image_dir else DATA_ROOT / "p1ch4" / "image-cats"
if not args.image_dir:
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(3):
        Image.fromarray(draw_cartoon(3, rng)).resize((256, 256), Image.BILINEAR).save(data_dir / f"cat{i}.png")

# 4.1.2 Loading an image file -------------------------------------------------------------
# The book uses imageio.imread; PIL + NumPy does the same job.
first = sorted(data_dir.glob("*.png")) + sorted(data_dir.glob("*.jpg"))
img_arr = np.array(Image.open(first[0]).convert("RGB"))
print("image as array:", img_arr.shape, img_arr.dtype, "(H x W x C, values 0..255)")

# 4.1.3 Changing the layout: H x W x C -> C x H x W ------------------------------------------
img = torch.from_numpy(img_arr)
out = img.permute(2, 0, 1)        # a view, no copy
print("permuted      :", tuple(out.shape))
print("shares memory :", out.data_ptr() == img.data_ptr())

# A batch of images: preallocate N x C x H x W and fill it
filenames = [p for p in sorted(data_dir.iterdir()) if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
batch_size = len(filenames)
batch = torch.zeros(batch_size, 3, 256, 256, dtype=torch.uint8)
for i, filename in enumerate(filenames):
    img_arr = np.array(Image.open(filename).convert("RGB").resize((256, 256)))
    img_t = torch.from_numpy(img_arr).permute(2, 0, 1)
    img_t = img_t[:3]             # keep only RGB (some PNGs have a 4th alpha channel)
    batch[i] = img_t
print("batch         :", tuple(batch.shape), batch.dtype)

# 4.1.4 Normalizing the data ---------------------------------------------------------------------
# Option 1: scale 0..255 -> 0..1
batch = batch.float()
batch /= 255.0
print("scaled to 0..1: min", batch.min().item(), "max", batch.max().item())

# Option 2: zero mean, unit standard deviation per channel
n_channels = batch.shape[1]
for c in range(n_channels):
    mean = torch.mean(batch[:, c])
    std = torch.std(batch[:, c])
    batch[:, c] = (batch[:, c] - mean) / std
print("per-channel mean after standardising:", [round(batch[:, c].mean().item(), 4) for c in range(3)])
print("per-channel std  after standardising:", [round(batch[:, c].std().item(), 4) for c in range(3)])
