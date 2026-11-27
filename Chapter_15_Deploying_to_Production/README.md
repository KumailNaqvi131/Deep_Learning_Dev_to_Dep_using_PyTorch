# Chapter 15: Deploying to production

How to get a trained model out of a training script and into an application: a web service, request batching, ONNX, TorchScript (tracing and scripting), C++ with LibTorch, and smaller models for mobile.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | The nodule classifier behind a Flask web server (`/predict`) | 15.1.1 | `01_flask_server.py` |
| 2 | A client that posts a CT crop as multipart data (the book uses `curl`) | 15.1.1 | `02_flask_client.py` |
| 3 | What we want from deployment, and request batching with an asyncio `ModelRunner` | 15.1.2-15.1.3 | `03_request_batching.py` |
| 4 | Exporting to ONNX and running with ONNX Runtime | 15.2.1 | `04_onnx_export.py` |
| 5 | Tracing with `torch.jit.trace`, saving and loading without the Python class | 15.2.2-15.2.3 | `05_tracing.py` |
| 6 | The JIT, TorchScript, `torch.jit.script`, and scripting the gaps of traceability | 15.3 | `06_torchscript_scripting.py` |
| 7 | LibTorch: running the traced model from C++, and the C++ API | 15.4 | `07_export_for_cpp.py`, `libtorch/` |
| 8 | Going mobile: efficient design (depthwise-separable convs), quantization, `optimize_for_mobile` | 15.5 | `08_mobile_and_quantization.py` |

All scripts use the models trained in Chapters 12 and 13, and train quick ones if those are missing.

## Run

```bash
cd Chapter_15_Deploying_to_Production
python 01_flask_server.py --selftest   # calls the endpoint in-process, no server left running
python 01_flask_server.py              # real server on :8000 ...
python 02_flask_client.py              # ... queried from a second terminal
python 03_request_batching.py
python 04_onnx_export.py               # needs: pip install onnx onnxscript onnxruntime
python 05_tracing.py
python 06_torchscript_scripting.py
python 07_export_for_cpp.py            # then build libtorch/ with CMake (see the script's docstring)
python 08_mobile_and_quantization.py
```

## Changes from the book
- **Request batching**: the book wraps `ModelRunner` in a Sanic web server. The batching logic only needs `asyncio`, so `03` simulates many concurrent clients directly and compares batch size 1 with batching. No extra web framework is needed.
- **ONNX**: PyTorch 2.5+ exports through `torch.export` (`dynamic_shapes=` instead of `dynamic_axes=`) and needs the `onnxscript` package.
- **TorchScript and PyTorch Mobile** still work but are in maintenance mode. For new projects PyTorch recommends `torch.export`/`torch.compile`, and ExecuTorch for mobile. The concepts in this chapter carry over.
- **LibTorch**: `run_traced_model.cpp` reads a raw float file written by `07_export_for_cpp.py`, so OpenCV or CImg isn't needed. `cpp_api_model.cpp` shows the C++ frontend with a small LunaBlock-style network. These need a LibTorch download and a C++ compiler, and were not compiled as part of testing this repo.
- Enterprise serving (15.6: TorchServe and similar) has no code here.

## Key takeaways
- Load the model once, put it in `eval()` mode, and run requests under `torch.no_grad()`.
- Batching requests uses the GPU far better, at the cost of a short wait.
- Export formats decouple the model from your Python code: ONNX for other runtimes, TorchScript for LibTorch and mobile.
- Tracing records one execution path. Data-dependent `if`/`for` needs scripting.
- Quantization (int8) and efficient layers shrink models for phones and edge devices.
