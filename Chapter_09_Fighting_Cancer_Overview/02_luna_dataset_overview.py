"""
Chapter 9 — Using PyTorch to fight cancer
Topic 2: Our data source: the LUNA Grand Challenge (book sections 9.4.3-9.4.4)

The LUNA 2016 data has 888 CT scans in 10 subsets (~120 GB) plus two CSV files:
    candidates.csv   every *candidate* location (from automatic detectors): mostly not nodules
    annotations.csv  the real nodules, with their diameters

Downloading it takes a long time, so this repo generates a small synthetic dataset in
exactly the same format (data/luna/). Everything in Chapters 10-15 works with either.

To use the real data: download subset0..subset9 + the CSVs from https://luna16.grand-challenge.org,
unzip into one folder, and set the environment variable LUNA_DIR to that folder.

Run:
    python 02_luna_dataset_overview.py
    python 02_luna_dataset_overview.py --regenerate --series 40    # a bigger synthetic set
"""

import argparse
import csv
import glob
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.luna_util import LUNA_DIR, ensure_luna_data

parser = argparse.ArgumentParser()
parser.add_argument("--regenerate", action="store_true")
parser.add_argument("--series", type=int, default=30)
args = parser.parse_args()

if args.regenerate:
    from common.luna_synthetic import generate_dataset
    generate_dataset(LUNA_DIR, n_series=args.series)
ensure_luna_data()

print("LUNA folder:", LUNA_DIR)
for sub in sorted(LUNA_DIR.glob("subset*")):
    n = len(list(sub.glob("*.mhd")))
    size = sum(p.stat().st_size for p in sub.iterdir()) / 2 ** 20
    print(f"  {sub.name}: {n} CT scans ({size:.0f} MB)")

with open(LUNA_DIR / "candidates.csv") as f:
    rows = list(csv.reader(f))
print("\ncandidates.csv header:", rows[0])
print("first rows:")
for row in rows[1:4]:
    print("  ", row[0][-12:], row[1:])
classes = Counter(row[4] for row in rows[1:])
print(f"{len(rows) - 1} candidates: {classes['1']} nodules (class 1), {classes['0']} non-nodules (class 0)")
print(f"-> {classes['0'] / max(classes['1'], 1):.0f} negatives for every positive "
      "(real LUNA: ~551,000 candidates, 1,351 nodules)")

with open(LUNA_DIR / "annotations.csv") as f:
    ann = list(csv.reader(f))
print("\nannotations.csv header:", ann[0])
print("first rows:")
for row in ann[1:4]:
    print("  ", row[0][-12:], row[1:])
diameters = sorted(float(r[4]) for r in ann[1:])
print(f"{len(ann) - 1} annotated nodules, diameters {diameters[0]:.1f} mm to {diameters[-1]:.1f} mm")

mhd = sorted(glob.glob(str(LUNA_DIR / "subset*" / "*.mhd")))[0]
print(f"\nA .mhd file is a small text header; the voxels are in the matching .raw file:\n")
print(Path(mhd).read_text())
