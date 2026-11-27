# Chapter 3: It starts with a tensor

Tensors are PyTorch's basic data structure. This chapter covers creating them, indexing, data types, the API, how they are stored in memory (storage, offset, stride), GPUs, NumPy and saving to disk.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | Python lists vs tensors, first tensors, 2D points, speed | 3.1-3.2 | `01_python_lists_vs_tensors.py` |
| 2 | Range indexing, `None`, masks | 3.3 | `02_indexing_tensors.py` |
| 3 | Named tensors, plus `einsum` and broadcasting as alternatives | 3.4 | `03_named_tensors.py` |
| 4 | `dtype`: specifying, converting, type promotion, memory per element | 3.5 | `04_tensor_dtypes.py` |
| 5 | The tensor API: functions vs methods, creation, math, random | 3.6 | `05_tensor_api.py` |
| 6 | Storage and in-place operations | 3.7 | `06_tensor_storage.py` |
| 7 | Size, offset, stride, views, transpose, `contiguous()` | 3.8 | `07_size_offset_stride.py` |
| 8 | Moving tensors to the GPU, with a speed comparison | 3.9 | `08_tensors_on_gpu.py` |
| 9 | NumPy interoperability with shared memory | 3.10 | `09_numpy_interop.py` |
| 10 | `torch.save`/`load`, HDF5 with h5py, sparse tensors | 3.11-3.12 | `10_serializing_tensors.py` |

## Run

```bash
cd Chapter_03_Tensors
python 01_python_lists_vs_tensors.py     # ... and so on, in order
```

## Changes from the book
- `tensor.storage()` is deprecated. `07` and `06` use `untyped_storage()` instead.
- Named tensors are still a prototype feature, so a warning is filtered out.

## Key takeaways
- A tensor is a view (size, offset, stride) on a 1D storage, so slicing and transposing don't copy data.
- Methods ending in `_` modify the tensor in place.
- `view()` needs contiguous memory. `reshape()` copies when it has to.
- `numpy()` and `from_numpy()` share memory with the original. `torch.tensor(array)` makes a copy.
