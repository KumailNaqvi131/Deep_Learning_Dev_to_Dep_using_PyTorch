"""
Chapter 13 — Using segmentation to find suspected nodules
Topic 1: Semantic segmentation and the U-Net architecture (book sections 13.1-13.4)

Classification answers "is this crop a nodule?". Segmentation answers, for EVERY pixel,
"is this pixel part of a nodule?". The output is an image the same size as the input.

U-Net:
  * down path: conv blocks + max pooling   (what is in the image: more channels, less detail)
  * up path:   upsampling + conv blocks    (back to full resolution)
  * skip connections: the up path also gets the down path's feature maps at the same
    resolution, so fine detail (exact edges) is not lost

Our model wraps the U-Net (book listing 13.1): BatchNorm on the 7 input slices,
the U-Net, and a sigmoid so each output pixel is a probability.

Run:
    python 01_unet_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from common import count_parameters
from common.luna_models import UNet


class UNetWrapper(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.input_batchnorm = nn.BatchNorm2d(kwargs["in_channels"])   # HU values -> ~N(0, 1)
        self.unet = UNet(**kwargs)
        self.final = nn.Sigmoid()                                      # per-pixel probability
        self._init_weights()

    def _init_weights(self):
        init_set = {nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d, nn.Linear}
        for m in self.modules():
            if type(m) in init_set:
                nn.init.kaiming_normal_(m.weight.data, mode="fan_out", nonlinearity="relu", a=0)
                if m.bias is not None:
                    _fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(m.weight.data)
                    bound = 1 / fan_out ** 0.5
                    nn.init.normal_(m.bias, -bound, bound)

    def forward(self, input_batch):
        bn_output = self.input_batchnorm(input_batch)
        un_output = self.unet(bn_output)
        fn_output = self.final(un_output)
        return fn_output


if __name__ == "__main__":
    # 13.4.1 Adapting an off-the-shelf model: the book's configuration
    model = UNetWrapper(in_channels=7,      # the slice + 3 slices above + 3 below (context)
                        n_classes=1,        # one output channel: "nodule" probability
                        depth=3,            # 3 resolution levels (the original U-Net has 5)
                        wf=4,               # 2**4 = 16 channels in the first level
                        padding=True,       # output size == input size
                        batch_norm=True,
                        up_mode="upconv")   # learned (transposed-convolution) upsampling
    print(model)
    print(f"\nparameters: {count_parameters(model):,}")

    x = torch.randn(2, 7, 64, 64) * 500 - 300   # 2 training crops, 7 slices of 64x64, in HU
    print("\nshapes (batch of 2 crops, 7 context slices each):")
    skips = []
    out = model.input_batchnorm(x)
    print(f"  input             {tuple(x.shape)}")
    for i, down in enumerate(model.unet.down_path):
        out = down(out)
        print(f"  down level {i}      {tuple(out.shape)}")
        if i != len(model.unet.down_path) - 1:
            skips.append(out)
            out = torch.nn.functional.max_pool2d(out, 2)
    for i, up in enumerate(model.unet.up_path):
        out = up(out, skips[-i - 1])
        print(f"  up + skip {i}       {tuple(out.shape)}   (concatenated with {tuple(skips[-i - 1].shape)})")
    out = model.final(model.unet.last(out))
    print(f"  1x1 conv + sigmoid {tuple(out.shape)}  values in [{out.min():.2f}, {out.max():.2f}]")

    # Works on full CT slices too (any size divisible by 2**(depth-1) = 4)
    print("\nfull 160x160 slice ->", tuple(model(torch.randn(1, 7, 160, 160)).shape))
