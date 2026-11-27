"""
Chapter 11 — Training a classification model to detect suspected tumors
Topic 2: Interlude: the enumerateWithEstimate function (book section 11.7.2)

Training runs for minutes or hours. enumerateWithEstimate wraps any iterable like
`enumerate`, and logs an estimated finish time at iterations 4, 16, 64, 256, ...
(each report comes `backoff` times later than the previous one, so the log stays short).

The function lives in common/utils.py; this script shows it in action.

Run:
    python 02_enumerate_with_estimate.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import enumerateWithEstimate

work = range(300)
total = 0
for i, item in enumerateWithEstimate(work, "Fake training", start_ndx=2):
    time.sleep(0.005)          # pretend each batch takes 5 ms
    total += item
print("done, total =", total)
print("\nThe first `start_ndx` iterations are excluded from the timing: with DataLoader workers,")
print("the first batches are slow because the worker processes are still starting up.")
