"""
Chapter 3 — It starts with a tensor
Topic 10: Generalized tensors and serializing tensors (book sections 3.11-3.12)

* torch.save / torch.load: PyTorch's own format (pickle based), fast and simple
* HDF5 via h5py: a portable format other tools can read, with lazy (partial) loading
* "Generalized tensors": sparse tensors and others share the tensor API

Run:
    python 10_serializing_tensors.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from common import outputs_dir

OUT = outputs_dir(__file__)
points = torch.tensor([[4.0, 1.0], [5.0, 3.0], [2.0, 1.0]])

# 3.12 torch.save / torch.load ----------------------------------------------------------
torch.save(points, OUT / "ourpoints.t")
with open(OUT / "ourpoints.t", "wb") as f:      # also works with a file object
    torch.save(points, f)
points_loaded = torch.load(OUT / "ourpoints.t")
print("torch.load:", points_loaded.tolist())

# Save several things at once in a dict (the usual way to save checkpoints)
torch.save({"points": points, "note": "triangle"}, OUT / "bundle.pt")
print("dict load :", torch.load(OUT / "bundle.pt")["note"])

# 3.12.1 HDF5 with h5py ----------------------------------------------------------------------
try:
    import h5py

    with h5py.File(OUT / "ourpoints.hdf5", "w") as f:
        f.create_dataset("coords", data=points.numpy())    # stored under the key "coords"

    with h5py.File(OUT / "ourpoints.hdf5", "r") as f:
        dset = f["coords"]                  # nothing loaded yet
        last_points = dset[-2:]             # only these rows are read from disk
        print("h5py      : last two points", torch.from_numpy(last_points).tolist())
except ImportError:
    print("h5py not installed -> skipping the HDF5 part (pip install h5py)")

# 3.11 Generalized tensors: e.g. a sparse tensor uses the same API ---------------------------
dense = torch.tensor([[0.0, 0.0, 3.0], [4.0, 0.0, 0.0]])
sparse = dense.to_sparse()
print("\nsparse tensor stores only non-zeros:", sparse.indices().tolist(), sparse.values().tolist())
print("sparse @ vector:", (sparse @ torch.ones(3)).tolist(), "== dense result", (dense @ torch.ones(3)).tolist())
