"""
Chapter 13 — Using segmentation to find suspected nodules
Topic 3: Augmenting on the GPU and the Dice loss (book sections 13.5.7, 13.6.3)

GPU augmentation: an nn.Module that applies the SAME random 2D affine transform to a
whole batch of images and their masks, on the GPU (no work for the data loader).

Dice loss: for segmentation, most pixels are background, so per-pixel accuracy is
useless (predict "background" everywhere = 99.9% correct). The Dice coefficient
measures overlap instead:

    Dice = 2 * |prediction AND label| / (|prediction| + |label|)      (= F1 score per pixel)
    loss = 1 - Dice

The book trains with  diceLoss(pred, label) + 8 * diceLoss(pred * label, label):
the second term only looks at nodule pixels (recall), so missing a nodule pixel costs
8x more than a false alarm. We want to find every nodule; Chapter 14 filters false alarms.

Run:
    python 03_gpu_augmentation_and_dice_loss.py
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from common import get_device, outputs_dir
from common.luna_dsets import TrainingLuna2dSegmentationDataset
from common.luna_training import overlay_image

OUT = outputs_dir(__file__)
device = get_device()


class SegmentationAugmentation(nn.Module):
    def __init__(self, flip=None, offset=None, scale=None, rotate=None, noise=None):
        super().__init__()
        self.flip, self.offset, self.scale, self.rotate, self.noise = flip, offset, scale, rotate, noise

    def forward(self, input_g, label_g):
        transform_t = self._build2dTransformMatrix()
        transform_t = transform_t.expand(input_g.shape[0], -1, -1)     # same transform for the batch
        transform_t = transform_t.to(input_g.device, torch.float32)
        affine_t = F.affine_grid(transform_t[:, :2], list(input_g.size()), align_corners=False)

        augmented_input_g = F.grid_sample(input_g, affine_t, padding_mode="border", align_corners=False)
        augmented_label_g = F.grid_sample(label_g.to(torch.float32), affine_t,
                                          padding_mode="border", align_corners=False)
        if self.noise:
            noise_t = torch.randn_like(augmented_input_g)
            noise_t *= self.noise
            augmented_input_g += noise_t
        return augmented_input_g, augmented_label_g > 0.5    # interpolated mask -> boolean again

    def _build2dTransformMatrix(self):
        transform_t = torch.eye(3)                             # 2D: a 3x3 matrix
        for i in range(2):
            if self.flip and random.random() > 0.5:
                transform_t[i, i] *= -1
            if self.offset:
                transform_t[i, 2] = self.offset * (random.random() * 2 - 1)
            if self.scale:
                transform_t[i, i] *= 1.0 + self.scale * (random.random() * 2 - 1)
        if self.rotate:
            angle_rad = random.random() * math.pi * 2
            s, c = math.sin(angle_rad), math.cos(angle_rad)
            rotation_t = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            transform_t @= rotation_t
        return transform_t


def diceLoss(prediction_g, label_g, epsilon=1):
    diceLabel_g = label_g.sum(dim=[1, 2, 3])                   # per sample: |label|
    dicePrediction_g = prediction_g.sum(dim=[1, 2, 3])         # |prediction| (soft: sum of probs)
    diceCorrect_g = (prediction_g * label_g).sum(dim=[1, 2, 3])   # |overlap|
    diceRatio_g = (2 * diceCorrect_g + epsilon) / (dicePrediction_g + diceLabel_g + epsilon)
    return 1 - diceRatio_g


if __name__ == "__main__":
    random.seed(1)
    torch.manual_seed(1)

    # GPU augmentation on a batch of 6 training crops ---------------------------------------------
    ds = TrainingLuna2dSegmentationDataset(val_stride=10, isValSet_bool=False)
    batch = [ds[i] for i in range(6)]
    input_g = torch.stack([b[0] for b in batch]).to(device)
    label_g = torch.stack([b[1] for b in batch]).to(device)
    aug = SegmentationAugmentation(flip=True, offset=0.03, scale=0.2, rotate=True, noise=25.0).to(device)
    aug_input_g, aug_label_g = aug(input_g, label_g)
    print("augmented on", device, ":", tuple(aug_input_g.shape), aug_label_g.dtype)

    rows = []
    for inp, lbl in ((input_g, label_g), (aug_input_g, aug_label_g)):
        tiles = [overlay_image(inp[i, 3].cpu().numpy(), lbl[i, 0].cpu().numpy(), lbl[i, 0].cpu().numpy())
                 for i in range(6)]
        rows.append(np.concatenate(tiles, axis=1))
    grid = np.concatenate(rows, axis=0)
    Image.fromarray(grid).resize((grid.shape[1] * 3, grid.shape[0] * 3), Image.NEAREST).save(
        OUT / "gpu_augmentation.png")
    print("Saved originals (top) and augmented (bottom) ->", OUT / "gpu_augmentation.png")

    # Dice loss on toy masks ------------------------------------------------------------------------
    label = torch.zeros(1, 1, 10, 10)
    label[..., 3:7, 3:7] = 1                                    # a 4x4 "nodule" (16 pixels)
    cases = {
        "perfect": label.clone(),
        "all background": torch.zeros_like(label),
        "half the nodule": label * (torch.arange(10) < 5).float(),
        "nodule + border": F.max_pool2d(label, 3, stride=1, padding=1),   # 6x6: 20 false positives
        "everything": torch.ones_like(label),
    }
    print(f"\n{'prediction':16s} {'pixel acc':>9s} {'dice loss':>9s} {'FN-weighted':>11s} {'total':>7s}")
    for name, pred in cases.items():
        acc = ((pred > 0.5) == (label > 0.5)).float().mean().item()
        d = diceLoss(pred, label).item()
        fn = diceLoss(pred * label, label).item()
        print(f"{name:16s} {acc:9.2f} {d:9.3f} {fn:11.3f} {d + 8 * fn:7.3f}")
    print("\n'all background' scores 84% pixel accuracy but the worst Dice loss.")
    print("'nodule + border' (extra false positives) is punished far less than missing pixels.")
