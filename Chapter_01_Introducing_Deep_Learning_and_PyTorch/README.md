# Chapter 1: Introducing deep learning and the PyTorch library

This chapter explains what deep learning is, why the book uses PyTorch, and which pieces make up a PyTorch project. It contains almost no code, so this folder has two scripts: a setup check, and a small pipeline that touches every box of figure 1.2 once.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | Check Python, PyTorch, the optional libraries and the GPU | 1.5 Hardware and software requirements | `01_check_setup.py` |
| 2 | The full project pipeline: Dataset, DataLoader, model, training loop, TorchScript export, loading in "production" | 1.4 An overview of how PyTorch supports deep learning projects | `02_pytorch_project_overview.py` |

## Run

```bash
cd Chapter_01_Introducing_Deep_Learning_and_PyTorch
python 01_check_setup.py
python 02_pytorch_project_overview.py
```

## Key takeaways
- Deep learning learns features from data instead of relying on hand-crafted ones.
- PyTorch has three core pieces: **tensors** (arrays that can run on the GPU), **autograd** (automatic gradients) and **`torch.nn`** (layers and losses).
- A project always follows the same path: data → `Dataset` → `DataLoader` → model → training loop → trained model → export (TorchScript/ONNX) → production.
- The book uses Jupyter notebooks. Here every example is a plain `.py` file you run with `python`.
