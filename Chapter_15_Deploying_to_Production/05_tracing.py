"""
Chapter 15 — Deploying to production
Topic 5: PyTorch's own export: tracing (book sections 15.2.2-15.2.3)

torch.jit.trace runs the model once on an example input and records the tensor
operations it executes. The result is a TorchScript module that:
  * can be saved to one file and loaded WITHOUT the Python class definitions
  * can run from C++ (LibTorch, 07_libtorch/) or on mobile

Limitation: only the operations that ran are recorded; Python control flow that depends
on the data is frozen (see 06_torchscript_scripting.py).

Run:
    python 05_tracing.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from common import outputs_dir
from common.luna_pretrained import load_cls_model, load_seg_model

OUT = outputs_dir(__file__)

seg_model = load_seg_model("cpu")
for p in seg_model.parameters():
    p.requires_grad_(False)               # we only want inference: no autograd bookkeeping

dummy_input = torch.randn(1, 7, 160, 160)
traced_seg_model = torch.jit.trace(seg_model, dummy_input)
torch.jit.save(traced_seg_model, OUT / "traced_seg_model.pt")
print("Saved", OUT / "traced_seg_model.pt")

# Load it back: no UNetWrapper class needed
loaded = torch.jit.load(OUT / "traced_seg_model.pt")
x = torch.randn(2, 7, 160, 160)
with torch.no_grad():
    diff = (loaded(x) - seg_model(x)).abs().max().item()
print(f"traced vs eager output: max difference {diff:.2e}")
print("\nThe recorded TorchScript code (first lines):")
print("\n".join(loaded.code.splitlines()[:12]), "\n...")

# 15.2.3 Our server with a traced model: the classifier the Flask server uses
cls_model = load_cls_model("cpu")
traced_cls = torch.jit.trace(cls_model, torch.randn(1, 1, 32, 48, 48))
traced_cls.save(OUT / "traced_cls_model.pt")
print("\nSaved", OUT / "traced_cls_model.pt", "-> the Flask server could load this with torch.jit.load")

# Speed: TorchScript can skip some Python overhead
with torch.no_grad():
    for name, m in (("eager", seg_model), ("traced", loaded)):
        m(x)
        t0 = time.perf_counter()
        for _ in range(5):
            m(x)
        print(f"{name:7s} {(time.perf_counter() - t0) / 5 * 1000:6.1f} ms per batch of 2 (CPU)")
