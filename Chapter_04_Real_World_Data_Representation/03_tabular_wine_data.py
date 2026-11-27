"""
Chapter 4 — Real-world data representation using tensors
Topic 3: Representing tabular data: the wine quality dataset (book section 4.3)

Each row is a wine: 11 chemical measurements + a quality score from 0 to 10.
We load it into a tensor, look at three ways to represent the score (a number,
one-hot, a category), normalise the features, and find a simple threshold rule.

By default a synthetic file in the UCI format is generated. To use the real data,
download winequality-white.csv from https://archive.ics.uci.edu/dataset/186/wine+quality
and pass --csv path/to/winequality-white.csv

Run:
    python 03_tabular_wine_data.py
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from common.datasets_p1 import get_wine_csv

torch.set_printoptions(edgeitems=2, precision=2, linewidth=75)

parser = argparse.ArgumentParser()
parser.add_argument("--csv", default=None)
args = parser.parse_args()
wine_path = args.csv or get_wine_csv()

# 4.3.2 Loading a wine data tensor -----------------------------------------------------------
wineq_numpy = np.loadtxt(wine_path, dtype=np.float32, delimiter=";", skiprows=1)
col_list = next(csv.reader(open(wine_path), delimiter=";"))
print("columns:", col_list)
print("numpy  :", wineq_numpy.shape)

wineq = torch.from_numpy(wineq_numpy)
print("tensor :", wineq.shape, wineq.dtype)

# 4.3.3 Representing scores -------------------------------------------------------------------
data = wineq[:, :-1]             # all rows, all columns but the last -> the 11 features
target = wineq[:, -1]            # the quality score
print("\ndata", tuple(data.shape), "| target", tuple(target.shape))

target = wineq[:, -1].long()     # treat the score as an integer label
print("target as integer labels:", target)

# 4.3.4 One-hot encoding ---------------------------------------------------------------------------
target_onehot = torch.zeros(target.shape[0], 10)
target_onehot.scatter_(1, target.unsqueeze(1), 1.0)   # put a 1 in column `target` of each row
print("\none-hot (first 3 rows):\n", target_onehot[:3])
print("target.unsqueeze(1):", tuple(target.unsqueeze(1).shape), "(scatter_ needs the same number of dims)")

# Normalising the features: zero mean, unit variance per column
data_mean = torch.mean(data, dim=0)
data_var = torch.var(data, dim=0)
data_normalized = (data - data_mean) / torch.sqrt(data_var)
print("\ncolumn means    :", data_mean)
print("normalized means:", data_normalized.mean(0))

# 4.3.6 Finding thresholds ---------------------------------------------------------------------------
bad_indexes = target <= 3                # a boolean mask, one entry per wine
print("\nbad wines (score <= 3):", bad_indexes.sum().item())
bad_data = data[bad_indexes]
print("bad_data:", tuple(bad_data.shape))

bad_data = data[target <= 3]
mid_data = data[(target > 3) & (target < 7)]     # & = element-wise "and"
good_data = data[target >= 7]
bad_mean, mid_mean, good_mean = (torch.mean(d, dim=0) for d in (bad_data, mid_data, good_data))

print(f"\n{'':4s} {'column':22s} {'bad':>7s} {'mid':>7s} {'good':>7s}")
for i, args_ in enumerate(zip(col_list, bad_mean, mid_mean, good_mean)):
    print("{:2} {:22s} {:7.2f} {:7.2f} {:7.2f}".format(i, *args_))

# Bad wines have more total sulfur dioxide. Use the mid-quality mean as a crude threshold.
total_sulfur_threshold = mid_mean[6].item()
total_sulfur_data = data[:, 6]
predicted_indexes = torch.lt(total_sulfur_data, total_sulfur_threshold)   # predict "good"
print(f"\nrule: good if total sulfur dioxide < {total_sulfur_threshold:.2f}")
print("predicted good:", predicted_indexes.sum().item())

actual_indexes = target > 5
print("actually good :", actual_indexes.sum().item())

n_matches = torch.sum(actual_indexes & predicted_indexes).item()
n_predicted = torch.sum(predicted_indexes).item()
n_actual = torch.sum(actual_indexes).item()
print(f"matches {n_matches}, precision {n_matches / n_predicted:.2f}, recall {n_matches / n_actual:.2f}")
print(f"guessing 'good' for every wine would give precision {n_actual / len(target):.2f}")
print("-> only a bit better than chance: one threshold on one column is not enough.\n"
      "   A model that combines all the columns can do better (Chapters 5-6).")
