"""
Chapter 15 — Deploying to production
Topic 6: Interacting with the PyTorch JIT: TorchScript and scripting the gaps of
         traceability (book section 15.3)

Two ways to get TorchScript:
  * torch.jit.trace  - records the operations run on one example input (05_tracing.py)
  * torch.jit.script - compiles the Python source code, so `if` / `for` that depend on
                       the data are kept

Typical recipe: trace the model, but script the few functions with data-dependent
control flow ("scripting the gaps"). Scripted functions called from a traced model stay
scripted.

Run:
    python 06_torchscript_scripting.py
"""

import warnings

import torch
import torch.nn as nn


def clip_or_scale(x):
    """Data-dependent control flow: the branch depends on the VALUES in x."""
    if x.max() > 1.0:
        return x / x.max()
    return x


class Model(nn.Module):
    def __init__(self, normalize):
        super().__init__()
        self.linear = nn.Linear(4, 2)
        self.normalize = normalize

    def forward(self, x):
        return self.linear(self.normalize(x))


small = torch.full((1, 4), 0.5)      # max 0.5  -> no scaling
big = torch.full((1, 4), 10.0)       # max 10   -> scaled down to 1.0

# 1. Tracing records only the branch taken for the example input -----------------------------
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    traced_fn = torch.jit.trace(clip_or_scale, small)
print("trace warning:", caught[0].message.args[0][:95] + "..." if caught else "none")
print("traced  clip_or_scale(big):", traced_fn(big).tolist(), "<- wrong, should be 1.0")

# 2. Scripting compiles the source, keeping the if --------------------------------------------
scripted_fn = torch.jit.script(clip_or_scale)
print("scripted clip_or_scale(big):", scripted_fn(big).tolist())
print("\nscripted code:\n", scripted_fn.code)

# 3. The TorchScript graph: the intermediate representation the JIT optimises ------------------
print("graph (first lines):\n", "\n".join(str(scripted_fn.graph).splitlines()[:6]), "\n ...")

# 4. Scripting the gaps: trace the model, with the tricky function scripted ----------------------
torch.manual_seed(0)
eager = Model(clip_or_scale)
mixed = Model(scripted_fn)                     # same weights below, scripted normalizer
mixed.load_state_dict(eager.state_dict())
traced_model = torch.jit.trace(mixed, small)   # the scripted part stays scripted
print("eager model(big)       :", eager(big).tolist())
print("traced + scripted (big):", traced_model(big).tolist(), "<- correct")

# 5. A whole module can be scripted too (type annotations help the compiler)
@torch.jit.script
def count_positive(x: torch.Tensor, threshold: float = 0.0) -> int:
    n = 0
    for v in x.flatten():
        if bool(v > threshold):
            n += 1
    return n

print("\nscripted loop: count_positive =", count_positive(torch.tensor([-1.0, 2.0, 3.0])))
print("\nNote: TorchScript is in maintenance mode; for new projects PyTorch recommends")
print("torch.export (graph capture) and torch.compile (speed). The ideas are the same.")
