"""
Chapter 3 — It starts with a tensor
Topic 8: Moving tensors to the GPU (book section 3.9)

Every tensor has a `device` (cpu, cuda, cuda:1, mps...). Operations run on the device
where their tensors live, and all tensors in one operation must be on the same device.

Run:
    python 08_tensors_on_gpu.py
"""

import time

import torch

if torch.cuda.is_available():
    device = "cuda"
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    device = "mps"
else:
    device = None
    print("No GPU found: showing the CPU-only parts.")

points = torch.tensor([[4.0, 1.0], [5.0, 3.0], [2.0, 1.0]])
print("points.device:", points.device)

if device:
    # Create directly on the GPU, or copy with .to()
    points_gpu = torch.tensor([[4.0, 1.0], [5.0, 3.0], [2.0, 1.0]], device=device)
    points_gpu = points.to(device=device)             # or points.cuda()
    print("points_gpu.device:", points_gpu.device)

    # Maths happens on the GPU; the result stays there
    points_gpu = 2 * points_gpu
    print("2 * points_gpu  :", points_gpu.device)

    # Copy back to the CPU (needed for printing values, NumPy, saving...)
    points_cpu = points_gpu.to(device="cpu")          # or points_gpu.cpu()
    print("back on the CPU :", points_cpu.tolist())

    # Mixing devices is an error
    try:
        points + points_gpu
    except RuntimeError as e:
        print("cpu + gpu error :", str(e).splitlines()[0][:80])

    # Speed comparison on a big matrix multiply
    def bench(dev):
        a = torch.rand(2048, 2048, device=dev)
        (a @ a).sum().item()                          # warm-up
        t0 = time.perf_counter()
        for _ in range(5):
            (a @ a).sum().item()                      # .item() waits for the GPU to finish
        return (time.perf_counter() - t0) / 5
    t_cpu, t_gpu = bench("cpu"), bench(device)
    print(f"\n2048x2048 matmul: CPU {t_cpu * 1000:.1f} ms, {device} {t_gpu * 1000:.1f} ms "
          f"(~{t_cpu / t_gpu:.0f}x)")
