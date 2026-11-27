"""
Chapter 1 — Introducing deep learning and the PyTorch library
Topic 1: Check your installation (book section 1.5, "Hardware and software requirements")

Prints the versions of Python, PyTorch and the optional libraries used in this repo,
checks for a GPU, and runs a tiny computation on it.

Run:
    python 01_check_setup.py
"""

import importlib
import platform
import sys

import torch

print(f"Python      {platform.python_version()}  ({sys.executable})")
print(f"PyTorch     {torch.__version__}")

# Optional libraries: the chapter that needs each one is in brackets
optional = {
    "torchvision": "Ch. 2, 7, 8 (models, datasets, transforms)",
    "numpy": "everywhere",
    "PIL": "Ch. 2, 4 (images)",
    "matplotlib": "plots (optional)",
    "pandas": "Ch. 4 (optional)",
    "h5py": "Ch. 3 HDF5 (optional)",
    "tensorboard": "Ch. 11-14 training curves (optional)",
    "scipy": "Ch. 14 (optional)",
    "SimpleITK": "Ch. 10-14 .mhd reading (optional)",
    "flask": "Ch. 15 web server (optional)",
    "onnx": "Ch. 15 ONNX export (optional)",
    "onnxruntime": "Ch. 15 ONNX inference (optional)",
}
print("\nLibraries:")
for name, used_for in optional.items():
    try:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", "installed")
        print(f"  [x] {name:12s} {version:14s} {used_for}")
    except ImportError:
        print(f"  [ ] {name:12s} {'missing':14s} {used_for}")

# Hardware -----------------------------------------------------------------
print("\nHardware:")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"  CUDA GPU {i}: {props.name}, {props.total_memory / 2**30:.1f} GB")
    device = torch.device("cuda")
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    print("  Apple GPU (MPS) available")
    device = torch.device("mps")
else:
    print("  No GPU found: everything will run on the CPU (fine for this book, just slower).")
    device = torch.device("cpu")
print(f"  CPU threads used by PyTorch: {torch.get_num_threads()}")

# A tiny computation on the chosen device
a = torch.rand(1000, 1000, device=device)
b = a @ a.T
print(f"\nMatrix multiply on {device}: result shape {tuple(b.shape)}, sum {b.sum().item():.1f}")
print("Setup OK!")
