"""
Chapter 2 — Pretrained networks
Topic 3: A pretrained model that fakes it: CycleGAN turns horses into zebras
         (book section 2.2, "The GAN game", "CycleGAN", "A network that turns horses into zebras")

A GAN has two networks: a *generator* that makes fake images and a *discriminator*
that tries to tell fakes from real images. CycleGAN trains two generators
(horse->zebra and zebra->horse) and requires that going there and back gives the
original image (the "cycle consistency"), so it can learn from unpaired photos.

Here we only use the trained horse->zebra generator: a ResNet-style network that maps
an image to an image of the same size.

Run:
    python 03_cyclegan_horse_to_zebra.py                         # random weights (output = noise)
    python 03_cyclegan_horse_to_zebra.py --download              # get the book's trained weights (~45 MB)
    python 03_cyclegan_horse_to_zebra.py --download --image horse.jpg

ResNetBlock and ResNetGenerator: Copyright (c) 2017, Jun-Yan Zhu and Taesung Park
(https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix), BSD license; the full
license text is in the NOTICE file at the root of this repository.
"""

import argparse
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from common import DATA_ROOT, count_parameters, outputs_dir
from common.cifar import draw_cartoon

OUT = outputs_dir(__file__)
WEIGHTS_URL = ("https://github.com/deep-learning-with-pytorch/dlwpt-code/raw/master/"
               "data/p1ch2/horse2zebra_0.4.0.pth")
WEIGHTS_PATH = DATA_ROOT / "p1ch2" / "horse2zebra_0.4.0.pth"


class ResNetBlock(nn.Module):
    """conv -> norm -> relu -> conv -> norm, plus the input (a residual connection)."""

    def __init__(self, dim):
        super().__init__()
        self.conv_block = self.build_conv_block(dim)

    def build_conv_block(self, dim):
        conv_block = []
        conv_block += [nn.ReflectionPad2d(1)]
        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=0, bias=True),
                       nn.InstanceNorm2d(dim),
                       nn.ReLU(True)]
        conv_block += [nn.ReflectionPad2d(1)]
        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=0, bias=True),
                       nn.InstanceNorm2d(dim)]
        return nn.Sequential(*conv_block)

    def forward(self, x):
        return x + self.conv_block(x)


class ResNetGenerator(nn.Module):
    """Downsample twice -> 9 residual blocks -> upsample twice -> Tanh (pixels in -1..1)."""

    def __init__(self, input_nc=3, output_nc=3, ngf=64, n_blocks=9):
        assert n_blocks >= 0
        super().__init__()
        self.input_nc, self.output_nc, self.ngf = input_nc, output_nc, ngf

        model = [nn.ReflectionPad2d(3),
                 nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0, bias=True),
                 nn.InstanceNorm2d(ngf),
                 nn.ReLU(True)]

        n_downsampling = 2
        for i in range(n_downsampling):
            mult = 2 ** i
            model += [nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1, bias=True),
                      nn.InstanceNorm2d(ngf * mult * 2),
                      nn.ReLU(True)]

        mult = 2 ** n_downsampling
        for i in range(n_blocks):
            model += [ResNetBlock(ngf * mult)]

        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            model += [nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2), kernel_size=3, stride=2,
                                         padding=1, output_padding=1, bias=True),
                      nn.InstanceNorm2d(int(ngf * mult / 2)),
                      nn.ReLU(True)]

        model += [nn.ReflectionPad2d(3)]
        model += [nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0)]
        model += [nn.Tanh()]
        self.model = nn.Sequential(*model)

    def forward(self, input):
        return self.model(input)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="a photo of a horse (default: a generated cartoon horse)")
    parser.add_argument("--download", action="store_true", help="download the trained weights")
    args = parser.parse_args()

    netG = ResNetGenerator()
    print(f"ResNetGenerator: {count_parameters(netG):,} parameters")

    if args.download and not WEIGHTS_PATH.exists():
        WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading", WEIGHTS_URL)
        urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS_PATH)
    if WEIGHTS_PATH.exists():
        netG.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
        print("Loaded trained weights from", WEIGHTS_PATH)
    else:
        print("[note] Random weights: the output will be noise. Use --download for the real model.")

    netG.eval()      # we only run inference

    if args.image:
        img = Image.open(args.image).convert("RGB")
    else:
        img = Image.fromarray(draw_cartoon(7, np.random.default_rng(0))).resize((256, 256), Image.BILINEAR)

    preprocess = transforms.Compose([transforms.Resize(256), transforms.ToTensor()])
    batch_t = preprocess(img).unsqueeze(0)

    with torch.no_grad():
        batch_out = netG(batch_t)                       # values in -1..1

    out_t = (batch_out.data.squeeze() + 1.0) / 2.0      # back to 0..1
    out_img = transforms.ToPILImage()(out_t)
    img.resize(out_img.size).save(OUT / "horse_input.png")
    out_img.save(OUT / "zebra_output.png")
    print("Saved", OUT / "horse_input.png", "and", OUT / "zebra_output.png")
