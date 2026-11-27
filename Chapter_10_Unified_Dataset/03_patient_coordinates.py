"""
Chapter 10 — Combining data sources into a unified dataset
Topic 3: Locating a nodule using the patient coordinate system (book section 10.4)

The CSV files give positions in millimetres in the *patient coordinate system* (X, Y, Z).
To slice the array we need voxel addresses (Index, Row, Column). The .mhd header has
what we need: the origin, the voxel size and the direction matrix.

  irc -> xyz:  flip to CRI, scale by voxel size, rotate by the direction matrix, add origin
  xyz -> irc:  the inverse steps in reverse order (then round to whole voxels)

Then getRawCandidate cuts a fixed-size box (32 x 48 x 48 voxels) around a candidate.

Run:
    python 03_patient_coordinates.py
"""

import collections
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from common import outputs_dir
from common.luna_util import LUNA_DIR, ensure_luna_data, read_mhd

OUT = outputs_dir(__file__)

IrcTuple = collections.namedtuple("IrcTuple", ["index", "row", "col"])
XyzTuple = collections.namedtuple("XyzTuple", ["x", "y", "z"])


def irc2xyz(coord_irc, origin_xyz, vxSize_xyz, direction_a):
    cri_a = np.array(coord_irc)[::-1]                # IRC -> CRI, to line up with XYZ
    origin_a = np.array(origin_xyz)
    vxSize_a = np.array(vxSize_xyz)
    coords_xyz = (direction_a @ (cri_a * vxSize_a)) + origin_a
    return XyzTuple(*coords_xyz)


def xyz2irc(coord_xyz, origin_xyz, vxSize_xyz, direction_a):
    origin_a = np.array(origin_xyz)
    vxSize_a = np.array(vxSize_xyz)
    coord_a = np.array(coord_xyz)
    cri_a = ((coord_a - origin_a) @ np.linalg.inv(direction_a)) / vxSize_a
    cri_a = np.round(cri_a)                          # proper rounding before int()
    return IrcTuple(int(cri_a[2]), int(cri_a[1]), int(cri_a[0]))


class Ct:
    def __init__(self, series_uid):
        mhd_path = glob.glob(str(LUNA_DIR / "subset*" / f"{series_uid}.mhd"))[0]
        ct_a, origin, spacing, direction = read_mhd(mhd_path)
        ct_a = np.array(ct_a, dtype=np.float32)
        ct_a.clip(-1000, 1000, ct_a)
        self.series_uid = series_uid
        self.hu_a = ct_a
        # the metadata we need for the coordinate conversion
        self.origin_xyz = XyzTuple(*origin)
        self.vxSize_xyz = XyzTuple(*spacing)
        self.direction_a = np.array(direction).reshape(3, 3)

    def getRawCandidate(self, center_xyz, width_irc):
        center_irc = xyz2irc(center_xyz, self.origin_xyz, self.vxSize_xyz, self.direction_a)
        slice_list = []
        for axis, center_val in enumerate(center_irc):
            start_ndx = int(round(center_val - width_irc[axis] / 2))
            end_ndx = int(start_ndx + width_irc[axis])
            assert 0 <= center_val < self.hu_a.shape[axis], \
                repr([self.series_uid, center_xyz, self.origin_xyz, self.vxSize_xyz, center_irc, axis])
            if start_ndx < 0:                        # crop sticks out at the start: shift it in
                start_ndx = 0
                end_ndx = int(width_irc[axis])
            if end_ndx > self.hu_a.shape[axis]:      # ... or at the end
                end_ndx = self.hu_a.shape[axis]
                start_ndx = int(self.hu_a.shape[axis] - width_irc[axis])
            slice_list.append(slice(start_ndx, end_ndx))
        ct_chunk = self.hu_a[tuple(slice_list)]
        return ct_chunk, center_irc


def to_png(a, path, scale=4):
    img = ((np.clip(a, -1000, 1000) + 1000) / 2000 * 255).astype(np.uint8)
    Image.fromarray(img).resize((a.shape[1] * scale, a.shape[0] * scale), Image.NEAREST).save(path)


if __name__ == "__main__":
    ensure_luna_data()
    from importlib import import_module
    getCandidateInfoList = import_module("01_parse_annotations").getCandidateInfoList
    nodule = next(c for c in getCandidateInfoList() if c.isNodule_bool)
    ct = Ct(nodule.series_uid)

    print("origin_xyz :", tuple(round(v, 2) for v in ct.origin_xyz))
    print("vxSize_xyz :", tuple(round(v, 3) for v in ct.vxSize_xyz))
    print("direction  :\n", ct.direction_a)

    center_irc = xyz2irc(nodule.center_xyz, ct.origin_xyz, ct.vxSize_xyz, ct.direction_a)
    back_xyz = irc2xyz(center_irc, ct.origin_xyz, ct.vxSize_xyz, ct.direction_a)
    print("\nnodule centre (mm)     :", tuple(round(v, 2) for v in nodule.center_xyz))
    print("-> voxel (I, R, C)      :", tuple(center_irc))
    print("-> back to mm           :", tuple(round(float(v), 2) for v in back_xyz),
          "(within half a voxel: we rounded)")

    ct_chunk, center_irc = ct.getRawCandidate(nodule.center_xyz, (32, 48, 48))
    print("\ncandidate crop shape   :", ct_chunk.shape, "(index, row, col)")
    mid = ct_chunk.shape[0] // 2
    to_png(ct_chunk[mid], OUT / "candidate_axial.png")              # looking down the body axis
    to_png(ct_chunk[:, ct_chunk.shape[1] // 2, :], OUT / "candidate_coronal.png")   # squashed:
    print("Saved axial and coronal views of the crop to", OUT)       # z voxels are ~3x taller
    print(f"(nodule diameter {nodule.diameter_mm:.1f} mm = "
          f"{nodule.diameter_mm / ct.vxSize_xyz.x:.0f} columns but only "
          f"{nodule.diameter_mm / ct.vxSize_xyz.z:.0f} slices: voxels are not cubes)")
