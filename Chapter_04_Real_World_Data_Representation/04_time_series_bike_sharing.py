"""
Chapter 4 — Real-world data representation using tensors
Topic 4: Working with time series: bike sharing (book section 4.4)

Each row of the hourly bike-sharing data is one hour. We reshape the flat table into
days x 24 hours, transpose to N x C x L (what 1D convolutions expect), one-hot encode
the weather and rescale the temperature.

By default a synthetic file in the UCI format is generated. To use the real data,
get hour-fixed.csv from the book's repository (data/p1ch4/bike-sharing-dataset) or the
UCI "Bike Sharing Dataset", and pass --csv path/to/hour-fixed.csv

Run:
    python 04_time_series_bike_sharing.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from common.datasets_p1 import get_bikes_csv

torch.set_printoptions(edgeitems=2, threshold=50, linewidth=75)
parser = argparse.ArgumentParser()
parser.add_argument("--csv", default=None)
args = parser.parse_args()

# 4.4.1 Adding a time dimension --------------------------------------------------------------
# Column 1 is a date string like "2011-01-07": keep just the day of the month as a number.
bikes_numpy = np.loadtxt(args.csv or get_bikes_csv(), dtype=np.float32, delimiter=",", skiprows=1,
                         converters={1: lambda x: float(x[8:10])})
bikes = torch.from_numpy(bikes_numpy)
print("bikes:", tuple(bikes.shape), "stride", bikes.stride(), "(one row per hour)")
# columns: instant, day, season, yr, mnth, hr, holiday, weekday, workingday,
#          weathersit, temp, atemp, hum, windspeed, casual, registered, cnt

# 4.4.2 Shaping the data by time period -------------------------------------------------------
daily_bikes = bikes.view(-1, 24, bikes.shape[1])     # days x hours x columns (a free view)
print("daily_bikes:", tuple(daily_bikes.shape), "stride", daily_bikes.stride())
daily_bikes = daily_bikes.transpose(1, 2)            # days x columns x hours = N x C x L
print("transposed :", tuple(daily_bikes.shape), "stride", daily_bikes.stride())

# 4.4.3 Ready for training: one-hot encode the weather (1 = clear ... 4 = heavy rain) ----------------
first_day = bikes[:24].long()
weather_onehot = torch.zeros(first_day.shape[0], 4)
print("\nfirst day's weather:", first_day[:, 9])
weather_onehot.scatter_(dim=1, index=first_day[:, 9].unsqueeze(1).long() - 1, value=1.0)
print("one-hot weather (first 3 hours):\n", weather_onehot[:3])
print("concatenated with the hour data:", tuple(torch.cat((bikes[:24], weather_onehot), 1).shape))

# Same thing for the whole daily tensor (weather becomes 4 channels)
daily_weather_onehot = torch.zeros(daily_bikes.shape[0], 4, daily_bikes.shape[2])
daily_weather_onehot.scatter_(1, daily_bikes[:, 9, :].long().unsqueeze(1) - 1, 1.0)
daily_bikes_onehot = torch.cat((daily_bikes, daily_weather_onehot), dim=1)
print("daily with one-hot weather:", tuple(daily_bikes_onehot.shape))

# Alternative: treat weather as an ordinal value scaled to 0..1
daily_bikes[:, 9, :] = (daily_bikes[:, 9, :] - 1.0) / 3.0

# Rescaling temperature: to 0..1, or to zero mean / unit std ----------------------------------------
temp = daily_bikes[:, 10, :].clone()
temp_min, temp_max = torch.min(temp), torch.max(temp)
daily_bikes[:, 10, :] = (daily_bikes[:, 10, :] - temp_min) / (temp_max - temp_min)
print(f"\ntemperature scaled to [{daily_bikes[:, 10, :].min():.1f}, {daily_bikes[:, 10, :].max():.1f}]")
daily_bikes[:, 10, :] = (temp - torch.mean(temp)) / torch.std(temp)
print(f"or standardised: mean {daily_bikes[:, 10, :].mean():.3f}, std {daily_bikes[:, 10, :].std():.3f}")

# What the data looks like: average rides per hour, working days vs weekends
working = daily_bikes[:, 8, 0] == 1
cnt = daily_bikes[:, 16, :]
print("\nmean rides by hour (working days):", cnt[working].mean(0).round().int().tolist())
print("mean rides by hour (weekends)    :", cnt[~working].mean(0).round().int().tolist())
