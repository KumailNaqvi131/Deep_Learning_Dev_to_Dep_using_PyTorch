"""Small utilities shared by every chapter: device, seeding, output folders, logging."""

import datetime
import logging
import random
import time
from pathlib import Path

import numpy as np
import torch

# Folder layout -------------------------------------------------------------
BOOK_ROOT = Path(__file__).resolve().parents[1]   # .../Deep_Learning_with_PyTorch
DATA_ROOT = BOOK_ROOT / "data"                     # downloaded / generated datasets live here


def outputs_dir(script_file: str) -> Path:
    """Return `<chapter folder>/outputs/`, creating it if needed.

    Usage inside a script:  OUT = outputs_dir(__file__)
    """
    out = Path(script_file).resolve().parent / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out


def chapter_outputs(chapter_number: int) -> Path:
    """`outputs/` folder of another chapter (used to reuse models trained earlier)."""
    matches = sorted(BOOK_ROOT.glob(f"Chapter_{chapter_number:02d}_*"))
    out = matches[0] / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out


def get_device() -> torch.device:
    """Pick the best available device: NVIDIA GPU > Apple GPU > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    """Make runs repeatable (same random numbers every time)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module, trainable_only: bool = False) -> int:
    """Number of (trainable) parameters in a model."""
    return sum(p.numel() for p in model.parameters()
               if p.requires_grad or not trainable_only)


def try_import_matplotlib():
    """Return matplotlib.pyplot if installed, else None (plots become optional)."""
    try:
        import matplotlib
        matplotlib.use("Agg")          # draw to files, no window needed
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("[info] matplotlib not installed -> skipping plot. "
              "Install with: pip install matplotlib")
        return None


def try_summary_writer(log_dir):
    """Return a TensorBoard SummaryWriter, or None if tensorboard isn't installed."""
    try:
        from torch.utils.tensorboard import SummaryWriter
        return SummaryWriter(log_dir=str(log_dir))
    except ImportError:
        return None


def get_logger(name: str) -> logging.Logger:
    """A logger that prints `time LEVEL message`, like the book's Part 2 code."""
    logging.basicConfig(format="%(asctime)s %(levelname)-5s %(message)s",
                        datefmt="%H:%M:%S", level=logging.INFO)
    return logging.getLogger(name)


def enumerateWithEstimate(iter, desc_str, start_ndx=0, print_ndx=4, backoff=None,
                          iter_len=None, log=None):
    """Like `enumerate`, but logs progress and an estimated finish time (book listing 11.20).

    It reports at iterations 4, 16, 64, 256, ... (each report `backoff` times later
    than the last), so long loops print a handful of lines rather than thousands.
    The first `start_ndx` iterations are excluded from the timing because they are
    usually slower (data loader workers starting, caches filling up).
    """
    log = log or get_logger(__name__)
    if iter_len is None:
        iter_len = len(iter)
    if backoff is None:
        backoff = 2
        while backoff ** 7 < iter_len:
            backoff *= 2
    assert backoff >= 2
    while print_ndx < start_ndx * backoff:
        print_ndx *= backoff

    log.info(f"{desc_str} ----/{iter_len}, starting")
    start_ts = time.time()
    for current_ndx, item in enumerate(iter):
        yield current_ndx, item
        if current_ndx == print_ndx:
            # linear estimate: time per item so far * total items
            duration_sec = ((time.time() - start_ts) / (current_ndx - start_ndx + 1)
                            * (iter_len - start_ndx))
            done_dt = datetime.datetime.fromtimestamp(start_ts + duration_sec)
            done_td = datetime.timedelta(seconds=duration_sec)
            log.info(f"{desc_str} {current_ndx:-4}/{iter_len}, "
                     f"done at {str(done_dt).rsplit('.', 1)[0]}, {str(done_td).rsplit('.', 1)[0]}")
            print_ndx *= backoff
        if current_ndx + 1 == start_ndx:
            start_ts = time.time()

    log.info(f"{desc_str} ----/{iter_len}, done at "
             f"{str(datetime.datetime.now()).rsplit('.', 1)[0]}")
