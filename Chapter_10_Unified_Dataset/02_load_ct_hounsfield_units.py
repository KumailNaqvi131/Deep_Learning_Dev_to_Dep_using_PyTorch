"""
Chapter 10 — Combining data sources into a unified dataset
Topic 2: Loading individual CT scans; Hounsfield units (book section 10.3)

The Ct class loads a .mhd/.raw pair into a NumPy array and cleans it:
values below -1000 HU (outside the scanner's field of view) and above +1000 HU
(dense bone, metal) carry no information about nodules, so we clip them.
Outliers like these would also distort normalization (e.g. batch norm statistics).

Run:
    python 02_load_ct_hounsfield_units.py
"""

import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from common.luna_util import LUNA_DIR, ensure_luna_data, read_mhd


class Ct:
    def __init__(self, series_uid):
        mhd_path = glob.glob(str(LUNA_DIR / "subset*" / f"{series_uid}.mhd"))[0]
        # The book: ct_mhd = sitk.ReadImage(mhd_path); sitk.GetArrayFromImage(ct_mhd)
        # read_mhd uses SimpleITK if it is installed, otherwise a small NumPy reader.
        ct_a, origin_xyz, vxSize_xyz, direction_a = read_mhd(mhd_path)
        ct_a = np.array(ct_a, dtype=np.float32)

        raw_min, raw_max = ct_a.min(), ct_a.max()
        ct_a.clip(-1000, 1000, ct_a)            # in place: lower and upper bound

        self.series_uid = series_uid
        self.hu_a = ct_a
        self.raw_range = (raw_min, raw_max)


if __name__ == "__main__":
    ensure_luna_data()
    series_uid = Path(sorted(glob.glob(str(LUNA_DIR / "subset*" / "*.mhd")))[0]).stem
    ct = Ct(series_uid)
    print("series_uid:", series_uid)
    print("hu_a      :", ct.hu_a.shape, ct.hu_a.dtype)
    print("raw range :", ct.raw_range, "-> after clipping:", (ct.hu_a.min(), ct.hu_a.max()))

    # A text histogram of the HU values
    print("\nHU histogram (after clipping):")
    counts, edges = np.histogram(ct.hu_a, bins=10, range=(-1000, 1000))
    for c, lo, hi in zip(counts, edges[:-1], edges[1:]):
        bar = "#" * int(60 * c / counts.max())
        print(f"  {lo:6.0f} .. {hi:6.0f}  {bar}")
    print("\nThe big spike at -1000 is air (inside the lungs and around the patient);")
    print("the bump around 0..100 is soft tissue; nodules are dense, like tissue.")
