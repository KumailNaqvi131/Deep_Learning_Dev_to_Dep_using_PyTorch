"""
Chapter 15 — Deploying to production
Topic 7: LibTorch: PyTorch in C++ (book section 15.4)

Prepares everything the C++ programs in libtorch/ need:
  * outputs/traced_seg_model.pt  (TorchScript, the U-Net traced on the CPU)
  * outputs/cpp_input.raw        (one real CT slice + context, raw float32, 1x7x160x160)
and prints the Python result for that input so you can compare it with the C++ output.

Then build and run the C++ code (needs LibTorch and CMake, see libtorch/CMakeLists.txt):

    cd libtorch && mkdir build && cd build
    cmake -DCMAKE_PREFIX_PATH=/path/to/libtorch ..
    cmake --build . --config Release
    ./run_traced_model ../../outputs/traced_seg_model.pt ../../outputs/cpp_input.raw
    ./cpp_api_model

Run:
    python 07_export_for_cpp.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from common import outputs_dir
from common.luna_dsets import Luna2dSegmentationDataset
from common.luna_pretrained import load_seg_model

OUT = outputs_dir(__file__)

seg_model = load_seg_model("cpu")
traced = torch.jit.trace(seg_model, torch.randn(1, 7, 160, 160))
traced.save(OUT / "traced_seg_model.pt")

ds = Luna2dSegmentationDataset(val_stride=10, isValSet_bool=True)
ct_t, mask_t, series_uid, slice_ndx = ds[len(ds) // 2]
ct_t.unsqueeze(0).numpy().astype(np.float32).tofile(OUT / "cpp_input.raw")

with torch.no_grad():
    out = traced(ct_t.unsqueeze(0))
print("Saved", OUT / "traced_seg_model.pt")
print("Saved", OUT / "cpp_input.raw", f"(CT ...{series_uid[-8:]}, slice {slice_ndx})")
print("\nPython result for this input (the C++ program should print the same):")
print("  output shape:", list(out.shape))
print("  pixels with nodule probability > 0.5:", int((out > 0.5).sum()))
print("  (true nodule pixels in this slice:", int(mask_t.sum()), ")")
