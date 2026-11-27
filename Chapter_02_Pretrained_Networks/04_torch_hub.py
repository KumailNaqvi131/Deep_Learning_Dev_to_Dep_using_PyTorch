"""
Chapter 2 — Pretrained networks
Topic 4: Torch Hub (book section 2.4)

Torch Hub loads models published by anyone, straight from a GitHub repository, as
long as the repo has a `hubconf.py` file. We show both sides:
  * publishing: ./hub_repo/hubconf.py is a tiny "repository" with one entry point
  * consuming:  torch.hub.list / help / load, here with source="local" (works offline)

Run:
    python 04_torch_hub.py
    python 04_torch_hub.py --remote     # also load ResNet-18 from github.com/pytorch/vision (download)
"""

import argparse
from pathlib import Path

import torch

HUB_REPO = Path(__file__).resolve().parent / "hub_repo"

parser = argparse.ArgumentParser()
parser.add_argument("--remote", action="store_true")
args = parser.parse_args()

# What does the repo offer? torch.hub.list / torch.hub.help only take GitHub repos
# ("owner/repo"), so for a local folder we do what they do: import hubconf.py and list
# its public functions.
import importlib.util

spec = importlib.util.spec_from_file_location("hubconf", HUB_REPO / "hubconf.py")
hubconf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hubconf)
entry_points = [name for name in dir(hubconf)
                if callable(getattr(hubconf, name)) and not name.startswith("_")
                and not isinstance(getattr(hubconf, name), type)]
print("Entry points:", entry_points)
print("Docstring of 'tiny_classifier':", hubconf.tiny_classifier.__doc__)
# With a GitHub repo you would write:
#   torch.hub.list("pytorch/vision")
#   torch.hub.help("pytorch/vision", "resnet18")

# Load a model through its entry point (extra keyword arguments are passed on)
model = torch.hub.load(str(HUB_REPO), "tiny_classifier", source="local", num_classes=5)
print(model)
print("Output for a random image:", model(torch.rand(1, 3, 32, 32)).shape)

if args.remote:
    # This is the call from the book (with the current torchvision weight API).
    # Downloads the repo into ~/.cache/torch/hub and the weights (~45 MB).
    resnet18 = torch.hub.load("pytorch/vision", "resnet18", weights="DEFAULT")
    print("Loaded ResNet-18 from GitHub with", sum(p.numel() for p in resnet18.parameters()), "parameters")
else:
    print("\n(Use --remote to load ResNet-18 from github.com/pytorch/vision.)")
print("Downloaded hub repos are cached in", torch.hub.get_dir())
