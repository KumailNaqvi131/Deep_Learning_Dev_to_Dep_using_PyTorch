"""
Chapter 15 — Deploying to production
Topic 8: Going mobile: model design and quantization (book section 15.5)

On phones, memory, battery and speed matter. Three tools:
  1. model design: cheaper layers, e.g. depthwise-separable convolutions (MobileNet)
  2. quantization: store weights (and compute) in 8-bit integers instead of 32-bit floats
  3. export for the mobile runtime: optimize_for_mobile + the lite interpreter format

Run:
    python 08_mobile_and_quantization.py
"""

import io
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from common import outputs_dir
from common.luna_pretrained import load_cls_model

OUT = outputs_dir(__file__)
warnings.filterwarnings("ignore")


def size_mb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


# 1. Model design: a 3x3 conv vs a depthwise-separable 3x3 conv --------------------------------
cin, cout = 64, 128
regular = nn.Conv2d(cin, cout, 3, padding=1)
separable = nn.Sequential(nn.Conv2d(cin, cin, 3, padding=1, groups=cin),   # one filter per channel
                          nn.Conv2d(cin, cout, 1))                          # then mix channels
count = lambda m: sum(p.numel() for p in m.parameters())
print(f"3x3 conv {cin}->{cout}: {count(regular):,} parameters; "
      f"depthwise-separable: {count(separable):,} ({count(regular) / count(separable):.1f}x fewer)")

# 2a. Dynamic quantization: Linear (and LSTM) weights stored as int8 ------------------------------
mlp = nn.Sequential(nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 10))
qmlp = torch.ao.quantization.quantize_dynamic(mlp, {nn.Linear}, dtype=torch.qint8)
x = torch.randn(64, 1024)
with torch.no_grad():
    err = (mlp(x) - qmlp(x)).abs().max().item()
    timings = {}
    for name, m in (("float32", mlp), ("int8", qmlp)):
        m(x)
        t0 = time.perf_counter()
        for _ in range(50):
            m(x)
        timings[name] = (time.perf_counter() - t0) / 50 * 1000
print(f"\nMLP dynamic quantization: {size_mb(mlp):.1f} MB -> {size_mb(qmlp):.1f} MB, "
      f"{timings['float32']:.2f} ms -> {timings['int8']:.2f} ms per batch, max output change {err:.3f}")

# 2b. The LunaModel classifier: mostly convolutions, so dynamic quantization only shrinks the head
cls_model = load_cls_model("cpu")
q_cls = torch.ao.quantization.quantize_dynamic(cls_model, {nn.Linear}, dtype=torch.qint8)
crop = torch.randn(4, 1, 32, 48, 48) * 300 - 600
with torch.no_grad():
    diff = (cls_model(crop)[1] - q_cls(crop)[1]).abs().max().item()
print(f"LunaModel: {size_mb(cls_model):.2f} MB -> {size_mb(q_cls):.2f} MB with a quantized head "
      f"(probabilities change by at most {diff:.4f})")
# Half precision is the simplest option on GPUs / phones that support it
print(f"LunaModel in float16: {size_mb(cls_model.half()):.2f} MB")
cls_model.float()

# 3. Export for the mobile runtime -------------------------------------------------------------------
try:
    from torch.utils.mobile_optimizer import optimize_for_mobile
    scripted = torch.jit.script(cls_model)
    mobile = optimize_for_mobile(scripted)            # fuses ops, removes training-only parts
    path = OUT / "luna_cls_mobile.ptl"
    mobile._save_for_lite_interpreter(str(path))
    print(f"\nSaved {path} ({path.stat().st_size / 1e6:.2f} MB) for the PyTorch Mobile lite interpreter")
except Exception as e:                                 # the mobile runtime is being phased out
    print("\nMobile export not available in this PyTorch build:", str(e).splitlines()[0])
print("(For new mobile apps PyTorch recommends ExecuTorch, which starts from torch.export.)")
