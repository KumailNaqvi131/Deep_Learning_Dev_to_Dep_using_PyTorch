"""
Chapter 15 — Deploying to production
Topic 4: Interoperability beyond PyTorch with ONNX (book section 15.2.1)

ONNX is an open file format for neural networks. Export once, then run the model with
other tools: ONNX Runtime (CPU/GPU, many languages), TensorRT, OpenVINO, phones,
browsers... We export the segmentation U-Net and check ONNX Runtime gives the same output.

Run:
    python 04_onnx_export.py

Needs:  pip install onnx onnxscript onnxruntime      (the script tells you what is missing)
"""

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from common import outputs_dir
from common.luna_pretrained import load_seg_model

OUT = outputs_dir(__file__)
missing = [m for m in ("onnx", "onnxscript") if importlib.util.find_spec(m) is None]
if missing:
    print(f"ONNX export needs: pip install {' '.join(missing)}  (skipping)")
    sys.exit(0)

seg_model = load_seg_model("cpu")
dummy_input = torch.randn(1, 7, 160, 160)          # the exporter runs the model on this input

onnx_path = OUT / "seg_model.onnx"
torch.onnx.export(
    seg_model, (dummy_input,), str(onnx_path),
    input_names=["input_batch"], output_names=["probabilities"],
    dynamic_shapes={"input_batch": {0: torch.export.Dim("batch", max=1024)}},   # any batch size
)
print("Exported", onnx_path, f"({onnx_path.stat().st_size / 1e6:.1f} MB)")

import onnx
model_proto = onnx.load(str(onnx_path))
onnx.checker.check_model(model_proto)
print("ONNX graph check passed; operators used:",
      sorted({node.op_type for node in model_proto.graph.node})[:12], "...")

if importlib.util.find_spec("onnxruntime") is None:
    print("Install onnxruntime to run the exported model: pip install onnxruntime")
    sys.exit(0)

import onnxruntime
sess = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
input_name = sess.get_inputs()[0].name
batch = torch.randn(3, 7, 160, 160)                 # a different batch size than at export time
(ort_out,) = sess.run(None, {input_name: batch.numpy()})
with torch.no_grad():
    torch_out = seg_model(batch).numpy()
print(f"ONNX Runtime output {ort_out.shape}, max difference to PyTorch: "
      f"{np.abs(ort_out - torch_out).max():.2e}")
