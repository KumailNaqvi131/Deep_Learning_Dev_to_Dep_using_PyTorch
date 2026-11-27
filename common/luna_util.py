"""Part 2 helpers: where the LUNA data lives, reading .mhd files, and coordinate conversion.

Coordinates (book section 10.4):
    _xyz  ->  patient coordinates in millimetres (X, Y, Z), as used in the CSV files
    _irc  ->  array coordinates in voxels (Index, Row, Column), as used to slice ct_a[i, r, c]
"""

import collections
import os
from pathlib import Path

import numpy as np

from .utils import DATA_ROOT

# The LUNA data folder. Defaults to data/luna (synthetic data is generated there on first
# use). To use the real LUNA 2016 data, point the LUNA_DIR environment variable to a folder
# containing subset0/ ... subset9/, candidates.csv and annotations.csv.
LUNA_DIR = Path(os.environ.get("LUNA_DIR", DATA_ROOT / "luna"))

IrcTuple = collections.namedtuple("IrcTuple", ["index", "row", "col"])
XyzTuple = collections.namedtuple("XyzTuple", ["x", "y", "z"])


def ensure_luna_data(quiet=False):
    """Generate the synthetic LUNA look-alike dataset if no data is present yet."""
    if (LUNA_DIR / "candidates.csv").exists():
        return LUNA_DIR
    if "LUNA_DIR" in os.environ:
        raise FileNotFoundError(f"LUNA_DIR={LUNA_DIR} has no candidates.csv")
    from .luna_synthetic import generate_dataset
    if not quiet:
        print(f"[info] No LUNA data found -> generating a small synthetic dataset in {LUNA_DIR}")
    generate_dataset(LUNA_DIR)
    return LUNA_DIR


def irc2xyz(coord_irc, origin_xyz, vxSize_xyz, direction_a):
    """Voxel address (I, R, C) -> patient coordinates in mm (book listing 10.9)."""
    cri_a = np.array(coord_irc)[::-1]          # 1. flip IRC -> CRI so it lines up with XYZ
    origin_a = np.array(origin_xyz)
    vxSize_a = np.array(vxSize_xyz)
    coords_xyz = (direction_a @ (cri_a * vxSize_a)) + origin_a   # 2. scale 3. rotate 4. shift
    return XyzTuple(*coords_xyz)


def xyz2irc(coord_xyz, origin_xyz, vxSize_xyz, direction_a):
    """Patient coordinates in mm -> voxel address (I, R, C): the inverse steps in reverse order."""
    origin_a = np.array(origin_xyz)
    vxSize_a = np.array(vxSize_xyz)
    coord_a = np.array(coord_xyz)
    cri_a = ((coord_a - origin_a) @ np.linalg.inv(direction_a)) / vxSize_a
    cri_a = np.round(cri_a)
    return IrcTuple(int(cri_a[2]), int(cri_a[1]), int(cri_a[0]))


# --------------------------------------------------------------------------
# MetaImage (.mhd + .raw) reading and writing
# --------------------------------------------------------------------------
_MET_TYPES = {"MET_SHORT": np.int16, "MET_USHORT": np.uint16, "MET_FLOAT": np.float32,
              "MET_UCHAR": np.uint8, "MET_CHAR": np.int8, "MET_INT": np.int32}


def read_mhd(mhd_path):
    """Read a MetaImage file. Returns (array [I, R, C], origin_xyz, spacing_xyz, direction 3x3).

    Uses SimpleITK (like the book) when installed, otherwise a small NumPy reader that
    understands the uncompressed .mhd files LUNA ships with.
    """
    try:
        import SimpleITK as sitk
        ct_mhd = sitk.ReadImage(str(mhd_path))
        return (sitk.GetArrayFromImage(ct_mhd), ct_mhd.GetOrigin(), ct_mhd.GetSpacing(),
                np.array(ct_mhd.GetDirection()).reshape(3, 3))
    except ImportError:
        pass

    header = {}
    for line in Path(mhd_path).read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            header[key.strip()] = value.strip()
    if header.get("CompressedData", "False").lower() == "true":
        raise RuntimeError("Compressed .mhd needs SimpleITK: pip install SimpleITK")
    dims = [int(v) for v in header["DimSize"].split()]                  # (cols, rows, slices)
    dtype = np.dtype(_MET_TYPES[header["ElementType"]])
    if header.get("BinaryDataByteOrderMSB", "False").lower() == "true":
        dtype = dtype.newbyteorder(">")
    raw_path = Path(mhd_path).with_name(header["ElementDataFile"])
    array = np.fromfile(raw_path, dtype=dtype).reshape(dims[::-1])      # -> (slices, rows, cols)
    origin = tuple(float(v) for v in header["Offset"].split())
    spacing = tuple(float(v) for v in header["ElementSpacing"].split())
    direction = np.array([float(v) for v in header["TransformMatrix"].split()]).reshape(3, 3)
    return array, origin, spacing, direction


def write_mhd(mhd_path, array_irc, origin_xyz, spacing_xyz, direction=np.eye(3)):
    """Write an int16 array [I, R, C] as .mhd + .raw (the format LUNA uses)."""
    mhd_path = Path(mhd_path)
    raw_name = mhd_path.with_suffix(".raw").name
    i, r, c = array_irc.shape
    fmt = lambda values: " ".join(f"{v:g}" for v in values)
    mhd_path.write_text("\n".join([
        "ObjectType = Image", "NDims = 3", "BinaryData = True",
        "BinaryDataByteOrderMSB = False", "CompressedData = False",
        f"TransformMatrix = {fmt(np.asarray(direction).ravel())}",
        f"Offset = {fmt(origin_xyz)}", "CenterOfRotation = 0 0 0",
        "AnatomicalOrientation = RAI", f"ElementSpacing = {fmt(spacing_xyz)}",
        f"DimSize = {c} {r} {i}", "ElementType = MET_SHORT",
        f"ElementDataFile = {raw_name}", ""]))
    array_irc.astype("<i2").tofile(mhd_path.with_suffix(".raw"))
