"""Offline stand-ins for the small Part 1 datasets of Chapter 4.

* Wine quality (UCI, white wines): 12 semicolon-separated columns, 4,898 rows
* Bike sharing (UCI, hourly):       17 columns, one row per hour for two years
* Pride and Prejudice (Gutenberg):  a short excerpt (the book is public domain)

Each `get_*` function returns a path to a file in the same format as the original.
Pass the path of the real file (the scripts' --csv/--text options) to use it instead.
"""

import csv
import datetime

import numpy as np

from .utils import DATA_ROOT

P1CH4 = DATA_ROOT / "p1ch4"

WINE_COLUMNS = ["fixed acidity", "volatile acidity", "citric acid", "residual sugar", "chlorides",
                "free sulfur dioxide", "total sulfur dioxide", "density", "pH", "sulphates",
                "alcohol", "quality"]


def get_wine_csv(n=4898, seed=0):
    path = P1CH4 / "tabular-wine" / "winequality-white.csv"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 11))
    z[:, 7] = -0.75 * z[:, 10] + 0.66 * z[:, 7]          # density falls with alcohol
    z[:, 6] = 0.6 * z[:, 5] + 0.8 * z[:, 6]              # total SO2 rises with free SO2
    mean = np.array([6.85, 0.278, 0.334, 6.39, 0.0458, 35.3, 138.4, 0.99403, 3.188, 0.49, 10.51])
    std = np.array([0.84, 0.10, 0.12, 5.07, 0.022, 17.0, 42.5, 0.003, 0.151, 0.114, 1.23])
    X = np.abs(mean + z * std)
    # quality: better with alcohol, worse with volatile acidity, sulfur dioxide, chlorides
    score = 0.9 * z[:, 10] - 0.45 * z[:, 1] - 0.35 * z[:, 6] - 0.2 * z[:, 4] + rng.normal(0, 0.8, n)
    counts = np.array([20, 163, 1457, 2198, 880, 175, 5]) * n / 4898
    edges = np.quantile(score, np.cumsum(counts)[:-1] / n)
    quality = 3 + np.searchsorted(edges, score)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow([f'"{c}"' for c in WINE_COLUMNS])
        for row, q in zip(X, quality):
            w.writerow([f"{v:.4g}" for v in row] + [int(q)])
    # csv.writer quoted our quotes; rewrite the header the way the UCI file has it
    lines = path.read_text().splitlines()
    lines[0] = ";".join(f'"{c}"' for c in WINE_COLUMNS)
    path.write_text("\n".join(lines) + "\n")
    return path


BIKE_COLUMNS = ["instant", "dteday", "season", "yr", "mnth", "hr", "holiday", "weekday",
                "workingday", "weathersit", "temp", "atemp", "hum", "windspeed",
                "casual", "registered", "cnt"]


def get_bikes_csv(days=730, seed=0):
    path = P1CH4 / "bike-sharing-dataset" / "hour-fixed.csv"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    start = datetime.date(2011, 1, 1)
    holidays = {(1, 1), (1, 17), (2, 21), (4, 15), (5, 30), (7, 4), (9, 5), (10, 10),
                (11, 11), (11, 24), (12, 26)}
    rows, instant = [], 1
    for day in range(days):
        date = start + datetime.timedelta(days=day)
        season = (date.month % 12) // 3 + 1                       # 1 winter ... 4 fall (approx)
        yr = date.year - 2011
        weekday = (date.weekday() + 1) % 7                         # 0 = Sunday, like the dataset
        holiday = int((date.month, date.day) in holidays)
        workingday = int(weekday not in (0, 6) and not holiday)
        seasonal = 0.5 - 0.3 * np.cos(2 * np.pi * (date.timetuple().tm_yday - 20) / 365)
        weather_today = rng.choice([1, 2, 3], p=[0.65, 0.28, 0.07])
        for hr in range(24):
            weathersit = int(np.clip(weather_today + rng.choice([-1, 0, 0, 0, 1]), 1, 4))
            temp = np.clip(seasonal + 0.08 * np.sin(2 * np.pi * (hr - 9) / 24) + rng.normal(0, 0.03), 0.02, 1)
            atemp = np.clip(temp * 0.95 + rng.normal(0, 0.02), 0, 1)
            hum = np.clip(0.6 + 0.1 * weathersit - 0.2 * temp + rng.normal(0, 0.08), 0, 1)
            wind = np.clip(abs(rng.normal(0.19, 0.12)), 0, 0.85)
            if workingday:
                shape = 0.1 + 3.5 * np.exp(-((hr - 8) ** 2) / 2) + 3.0 * np.exp(-((hr - 17.5) ** 2) / 3) \
                    + 1.0 * np.exp(-((hr - 13) ** 2) / 8)
            else:
                shape = 0.1 + 2.4 * np.exp(-((hr - 14) ** 2) / 12)
            shape *= 0.3 if hr < 6 else 1.0
            level = 70 * (1 + 0.6 * yr) * (0.4 + 1.2 * temp) * [1.0, 0.85, 0.45, 0.15][weathersit - 1]
            cnt = rng.poisson(max(level * shape, 0.5))
            casual = rng.binomial(cnt, 0.12 if workingday else 0.35)
            rows.append([instant, date.isoformat(), season, yr, date.month, hr, holiday, weekday,
                         workingday, weathersit, f"{temp:.2f}", f"{atemp:.4f}", f"{hum:.2f}",
                         f"{wind:.4f}", casual, cnt - casual, cnt])
            instant += 1
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(BIKE_COLUMNS)
        w.writerows(rows)
    return path


# A few lines from the beginning of Pride and Prejudice (Jane Austen, 1813, public domain),
# plus the line the book uses as its example (it is line 200 of the Gutenberg file).
PRIDE_EXCERPT = """PRIDE AND PREJUDICE

By Jane Austen

Chapter 1

It is a truth universally acknowledged, that a single man in possession
of a good fortune, must be in want of a wife.

However little known the feelings or views of such a man may be on his
first entering a neighbourhood, this truth is so well fixed in the minds
of the surrounding families, that he is considered the rightful property
of some one or other of their daughters.

“My dear Mr. Bennet,” said his lady to him one day, “have you heard that
Netherfield Park is let at last?”

Mr. Bennet replied that he had not.

“But it is,” returned she; “for Mrs. Long has just been here, and she
told me all about it.”

Mr. Bennet made no answer.

“Do you not want to know who has taken it?” cried his wife impatiently.

“_You_ want to tell me, and I have no objection to hearing it.”

This was invitation enough.

“Impossible, Mr. Bennet, impossible, when I am not acquainted with him
"""


def get_pride_text():
    path = P1CH4 / "jane-austen" / "1342-0-excerpt.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(PRIDE_EXCERPT, encoding="utf8")
    return path
