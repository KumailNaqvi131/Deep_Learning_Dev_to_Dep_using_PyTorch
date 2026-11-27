"""
Chapter 2 — Pretrained networks
Topic 2: Classify an image with a pretrained ResNet (book sections 2.1.4 "Ready, set,
         almost run" and 2.1.5 "Run!")

Steps:
  1. preprocess: resize -> center crop 224 -> tensor -> normalize with ImageNet mean/std
  2. put the model in eval mode (dropout off, batch norm uses its stored statistics)
  3. forward pass -> 1000 scores -> softmax -> top-5 classes

Run:
    python 02_resnet_classify_image.py                         # offline: random weights (meaningless output)
    python 02_resnet_classify_image.py --pretrained            # downloads ResNet-101 weights (~170 MB)
    python 02_resnet_classify_image.py --pretrained --image my_dog.jpg
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from PIL import Image
from torchvision import models, transforms

from common import outputs_dir
from common.cifar import draw_cartoon

OUT = outputs_dir(__file__)

parser = argparse.ArgumentParser()
parser.add_argument("--image", help="path to a .jpg/.png image (default: a generated cartoon)")
parser.add_argument("--pretrained", action="store_true", help="download ImageNet weights")
parser.add_argument("--arch", default="resnet101", help="any torchvision model name, e.g. resnet18")
args = parser.parse_args()

# The image ---------------------------------------------------------------------
if args.image:
    img = Image.open(args.image).convert("RGB")
else:
    import numpy as np
    img = Image.fromarray(draw_cartoon(5, np.random.default_rng(3))).resize((256, 256), Image.NEAREST)
    img.save(OUT / "cartoon_dog.png")
    print("No --image given: using a generated cartoon dog ->", OUT / "cartoon_dog.png")

# 1. Preprocessing: must match what the network saw during training -------------------
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),                                      # [3, H, W], values 0..1
    transforms.Normalize(mean=[0.485, 0.456, 0.406],            # ImageNet statistics
                         std=[0.229, 0.224, 0.225]),
])
img_t = preprocess(img)
batch_t = torch.unsqueeze(img_t, 0)          # networks expect a batch: [1, 3, 224, 224]
print("Input batch shape:", tuple(batch_t.shape))

# 2. The model ---------------------------------------------------------------------
weights = "DEFAULT" if args.pretrained else None
model = models.get_model(args.arch, weights=weights)
model.eval()

if args.pretrained:
    categories = models.get_model_weights(args.arch).DEFAULT.meta["categories"]
else:
    categories = [f"class_{i}" for i in range(1000)]
    print("\n[note] Random weights: the predictions below are meaningless.\n"
          "       Run with --pretrained to download real ImageNet weights.\n")

# 3. Inference -------------------------------------------------------------------------
with torch.no_grad():
    out = model(batch_t)                      # [1, 1000] raw scores ("logits")

percentage = torch.nn.functional.softmax(out, dim=1)[0] * 100
_, indices = torch.sort(out, descending=True)
print("Top-5 predictions:")
for idx in indices[0][:5]:
    print(f"  {categories[idx]:30s} {percentage[idx].item():6.2f}%")
