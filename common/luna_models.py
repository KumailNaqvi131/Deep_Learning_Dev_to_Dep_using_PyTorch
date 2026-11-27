"""Part 2 models: the nodule classifier (Ch. 11), the U-Net segmenter and GPU augmentation (Ch. 13)."""

import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# Chapter 11: classification model
# ===========================================================================
class LunaBlock(nn.Module):
    """Two 3x3x3 convolutions + ReLU, then 2x2x2 max pooling (halves every spatial size)."""

    def __init__(self, in_channels, conv_channels):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, conv_channels, kernel_size=3, padding=1, bias=True)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(conv_channels, conv_channels, kernel_size=3, padding=1, bias=True)
        self.relu2 = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(2, 2)

    def forward(self, input_batch):
        block_out = self.relu1(self.conv1(input_batch))
        block_out = self.relu2(self.conv2(block_out))
        return self.maxpool(block_out)


class LunaModel(nn.Module):
    """Tail (BatchNorm) -> backbone (4 LunaBlocks) -> head (Linear + Softmax).

    Input  [N, 1, 32, 48, 48] (a CT crop in HU)
    Output (logits [N, 2], probabilities [N, 2])  -- class 1 = "nodule" (or "malignant")
    """

    def __init__(self, in_channels=1, conv_channels=8):
        super().__init__()
        self.tail_batchnorm = nn.BatchNorm3d(1)          # normalises the raw HU values

        self.block1 = LunaBlock(in_channels, conv_channels)
        self.block2 = LunaBlock(conv_channels, conv_channels * 2)
        self.block3 = LunaBlock(conv_channels * 2, conv_channels * 4)
        self.block4 = LunaBlock(conv_channels * 4, conv_channels * 8)

        # 32x48x48 halved four times -> 2x3x3, with 64 channels -> 64*2*3*3 = 1152
        self.head_linear = nn.Linear(1152, 2)
        self.head_softmax = nn.Softmax(dim=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if type(m) in {nn.Linear, nn.Conv3d, nn.Conv2d, nn.ConvTranspose2d, nn.ConvTranspose3d}:
                nn.init.kaiming_normal_(m.weight.data, a=0, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    _fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(m.weight.data)
                    bound = 1 / math.sqrt(fan_out)
                    nn.init.normal_(m.bias, -bound, bound)

    def forward(self, input_batch):
        bn_output = self.tail_batchnorm(input_batch)
        block_out = self.block1(bn_output)
        block_out = self.block2(block_out)
        block_out = self.block3(block_out)
        block_out = self.block4(block_out)
        conv_flat = block_out.view(block_out.size(0), -1)   # flatten everything but the batch
        linear_output = self.head_linear(conv_flat)
        return linear_output, self.head_softmax(linear_output)


# ===========================================================================
# Chapter 13: U-Net for segmentation
# ===========================================================================
class UNetConvBlock(nn.Module):
    """conv3x3 -> ReLU (-> BatchNorm), twice."""

    def __init__(self, in_size, out_size, padding, batch_norm):
        super().__init__()
        layers = []
        for i in range(2):
            layers += [nn.Conv2d(in_size if i == 0 else out_size, out_size, kernel_size=3,
                                 padding=int(padding)), nn.ReLU()]
            if batch_norm:
                layers.append(nn.BatchNorm2d(out_size))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class UNetUpBlock(nn.Module):
    """Upsample, concatenate the skip connection from the down path, then UNetConvBlock."""

    def __init__(self, in_size, out_size, up_mode, padding, batch_norm):
        super().__init__()
        if up_mode == "upconv":
            self.up = nn.ConvTranspose2d(in_size, out_size, kernel_size=2, stride=2)
        elif up_mode == "upsample":
            self.up = nn.Sequential(nn.Upsample(mode="bilinear", scale_factor=2),
                                    nn.Conv2d(in_size, out_size, kernel_size=1))
        else:
            raise ValueError(up_mode)
        self.conv_block = UNetConvBlock(in_size, out_size, padding, batch_norm)

    @staticmethod
    def center_crop(layer, target_size):
        _, _, h, w = layer.size()
        dy, dx = (h - target_size[0]) // 2, (w - target_size[1]) // 2
        return layer[:, :, dy:dy + target_size[0], dx:dx + target_size[1]]

    def forward(self, x, bridge):
        up = self.up(x)
        crop = self.center_crop(bridge, up.shape[2:])   # no-op when padding=True
        return self.conv_block(torch.cat([up, crop], 1))


class UNet(nn.Module):
    """U-Net (Ronneberger et al., 2015), with the options used by the book.

    depth       number of resolution levels (each level halves the image size)
    wf          the first level has 2**wf channels; each deeper level doubles it
    padding     True keeps the output the same size as the input
    batch_norm  add BatchNorm after each ReLU
    up_mode     'upconv' (transposed convolution) or 'upsample' (bilinear + 1x1 conv)
    """

    def __init__(self, in_channels=1, n_classes=2, depth=5, wf=6, padding=False,
                 batch_norm=False, up_mode="upconv"):
        super().__init__()
        self.down_path = nn.ModuleList()
        prev_channels = in_channels
        for i in range(depth):
            self.down_path.append(UNetConvBlock(prev_channels, 2 ** (wf + i), padding, batch_norm))
            prev_channels = 2 ** (wf + i)

        self.up_path = nn.ModuleList()
        for i in reversed(range(depth - 1)):
            self.up_path.append(UNetUpBlock(prev_channels, 2 ** (wf + i), up_mode, padding, batch_norm))
            prev_channels = 2 ** (wf + i)

        self.last = nn.Conv2d(prev_channels, n_classes, kernel_size=1)

    def forward(self, x):
        skips = []
        for i, down in enumerate(self.down_path):
            x = down(x)
            if i != len(self.down_path) - 1:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for i, up in enumerate(self.up_path):
            x = up(x, skips[-i - 1])
        return self.last(x)


class UNetWrapper(nn.Module):
    """Book listing 13.1: BatchNorm on the input, the U-Net, and a sigmoid on the output."""

    def __init__(self, **kwargs):
        super().__init__()
        self.input_batchnorm = nn.BatchNorm2d(kwargs["in_channels"])
        self.unet = UNet(**kwargs)
        self.final = nn.Sigmoid()
        self._init_weights()

    _init_weights = LunaModel._init_weights

    def forward(self, input_batch):
        bn_output = self.input_batchnorm(input_batch)
        un_output = self.unet(bn_output)
        return self.final(un_output)       # per-pixel probability of "nodule"


class SegmentationAugmentation(nn.Module):
    """Random 2D flip / offset / scale / rotation / noise, applied on the GPU (book 13.5.7).

    Image and mask get the *same* geometric transform, so they stay aligned.
    """

    def __init__(self, flip=None, offset=None, scale=None, rotate=None, noise=None):
        super().__init__()
        self.flip, self.offset, self.scale, self.rotate, self.noise = flip, offset, scale, rotate, noise

    def forward(self, input_g, label_g):
        transform_t = self._build2dTransformMatrix()
        transform_t = transform_t.expand(input_g.shape[0], -1, -1).to(input_g.device, torch.float32)
        affine_t = F.affine_grid(transform_t[:, :2], list(input_g.size()), align_corners=False)

        augmented_input_g = F.grid_sample(input_g, affine_t, padding_mode="border", align_corners=False)
        augmented_label_g = F.grid_sample(label_g.to(torch.float32), affine_t,
                                          padding_mode="border", align_corners=False)
        if self.noise:
            augmented_input_g = augmented_input_g + torch.randn_like(augmented_input_g) * self.noise
        return augmented_input_g, augmented_label_g > 0.5     # back to a boolean mask

    def _build2dTransformMatrix(self):
        transform_t = torch.eye(3)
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
            transform_t @= torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        return transform_t


def build_segmentation_model():
    """The configuration used in the book: 7 input slices, 1 output channel, depth 3."""
    return UNetWrapper(in_channels=7, n_classes=1, depth=3, wf=4, padding=True,
                       batch_norm=True, up_mode="upconv")
