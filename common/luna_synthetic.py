"""A small, offline, synthetic look-alike of the LUNA 2016 lung-nodule dataset (Part 2).

The real LUNA data is ~120 GB (888 CT scans). This generator writes a few CT scans in
exactly the same *format*, so the code of Chapters 10-15 runs unchanged:

    data/luna/
    ├── subset0/<series_uid>.mhd + .raw      <- CT volumes in Hounsfield units (int16)
    ├── subset1/...
    ├── candidates.csv                       <- seriesuid,coordX,coordY,coordZ,class
    ├── annotations.csv                      <- seriesuid,coordX,coordY,coordZ,diameter_mm
    └── annotations_with_malignancy.csv      <- ... ,diameter_mm,mal_bool   (Chapter 14)

Each synthetic scan has air (-1000 HU) outside the body, a "scanner field of view"
border of -3024 HU (which is why the book clips values to -1000..1000), soft tissue,
fat, a spine, two dark lungs (~ -850 HU), blood vessels (thin bright tubes inside the
lungs) and a few nodules (bright blobs). Malignant nodules tend to be larger and
lumpier than benign ones; some benign nodules are calcified (very bright).

Like the real data, most candidates are *not* nodules (about 100 negatives per
positive), many negatives sit on vessels (hard negatives), and the candidate centres
in candidates.csv do not exactly match the centres in annotations.csv.

Run directly to (re)generate:  python -m common.luna_synthetic --series 30
"""

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np

from .luna_util import irc2xyz, write_mhd

SHAPE_IRC = (64, 160, 160)       # slices, rows, columns (real CTs: ~100-250 x 512 x 512)
UID_PREFIX = "1.3.6.1.4.1.14519.5.2.1.6279.6001."


def _ellipsoid_mask(grid, center, radii):
    ii, rr, cc = grid
    return (((ii - center[0]) / radii[0]) ** 2 + ((rr - center[1]) / radii[1]) ** 2
            + ((cc - center[2]) / radii[2]) ** 2) <= 1.0


def _draw_tube(vol, p0, p1, radius_vox, hu, rng):
    """Draw a cylinder (blood vessel) from p0 to p1 (voxel coords, anisotropic-aware)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    lo = np.maximum(np.floor(np.minimum(p0, p1) - radius_vox - 1), 0).astype(int)
    hi = np.minimum(np.ceil(np.maximum(p0, p1) + radius_vox + 2), vol.shape).astype(int)
    ii, rr, cc = np.mgrid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    pts = np.stack([ii, rr, cc], -1).astype(float)
    seg = p1 - p0
    t = np.clip(((pts - p0) @ seg) / max(seg @ seg, 1e-6), 0, 1)
    closest = p0 + t[..., None] * seg
    diff = (pts - closest) / radius_vox
    mask = (diff ** 2).sum(-1) <= 1.0
    region = vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    region[mask] = hu + rng.normal(0, 15, mask.sum())


def _make_series(rng, series_uid, out_dir):
    I, R, C = SHAPE_IRC
    vx = rng.uniform(0.7, 0.9)
    vxSize_xyz = (vx, vx, 2.5)                          # mm per voxel along x(col), y(row), z(index)
    origin_xyz = (-C * vx / 2 + rng.uniform(-15, 15),
                  -R * vx / 2 + rng.uniform(-15, 15),
                  rng.uniform(-350, -150))
    direction_a = np.eye(3)
    grid = np.mgrid[0:I, 0:R, 0:C].astype(np.float32)
    _, rr, cc = grid

    vol = np.full(SHAPE_IRC, -1000.0, np.float32)                          # air
    fov = ((rr - R / 2) ** 2 + (cc - C / 2) ** 2) > (0.49 * R) ** 2
    body_c = (I / 2, R / 2 + rng.uniform(-3, 3), C / 2 + rng.uniform(-3, 3))
    body_r = (I * 10, R * rng.uniform(0.33, 0.38), C * rng.uniform(0.42, 0.46))
    vol[_ellipsoid_mask(grid, body_c, body_r)] = -100.0                     # fat
    inner_r = (body_r[0], body_r[1] * 0.9, body_r[2] * 0.92)
    tissue = _ellipsoid_mask(grid, body_c, inner_r)
    vol[tissue] = 40.0                                                      # muscle / organs
    spine = _ellipsoid_mask(grid, (I / 2, body_c[1] + body_r[1] * 0.62, body_c[2]),
                            (I * 10, R * 0.06, R * 0.06))
    vol[spine] = 650.0                                                      # bone

    lung_masks = []
    for side in (-1, 1):
        center = (I / 2 + rng.uniform(-3, 3), body_c[1] - R * 0.03,
                  body_c[2] + side * C * rng.uniform(0.20, 0.22))
        radii = (I * rng.uniform(0.42, 0.47), R * rng.uniform(0.22, 0.25), C * rng.uniform(0.15, 0.17))
        lung_masks.append(_ellipsoid_mask(grid, center, radii))
    lungs = lung_masks[0] | lung_masks[1]
    vol[lungs] = -850.0
    vol += rng.normal(0, 18, vol.shape).astype(np.float32)                 # scanner noise

    lung_voxels = np.argwhere(lungs)

    # Blood vessels: thin tubes inside the lungs (they look a bit like nodules in cross-section)
    vessel_points = []
    for _ in range(rng.integers(20, 30)):
        p0 = lung_voxels[rng.integers(len(lung_voxels))].astype(float)
        step = rng.normal(0, 1, 3) * np.array([2.0, 10.0, 10.0])
        p1 = np.clip(p0 + step, 0, np.array(SHAPE_IRC) - 1)
        radius = rng.uniform(0.9, 1.8)
        _draw_tube(vol, p0, p1, np.array([radius * vx / 2.5, radius, radius]), -30.0, rng)
        for t in np.linspace(0, 1, 5):
            vessel_points.append(p0 + t * (p1 - p0))

    def fits_in_lung(center, radii):
        """True if the ellipsoid lies completely inside the lungs (checked on a local box)."""
        lo = np.floor(center - radii).astype(int)
        hi = np.ceil(center + radii).astype(int) + 1
        if (lo < 0).any() or (hi > np.array(SHAPE_IRC)).any():
            return False
        sub = tuple(slice(a, b) for a, b in zip(lo, hi))
        local = np.mgrid[sub].astype(np.float32)
        inside = (((local - center.reshape(3, 1, 1, 1)) / radii.reshape(3, 1, 1, 1)) ** 2).sum(0) <= 1
        return bool(lungs[sub][inside].all())

    # Nodules: kept fully inside the lungs (with a margin), so that the rough masks of
    # Chapter 13 (Ct.buildAnnotationMask) don't spill into the chest wall.
    nodules = []
    for _ in range(rng.integers(2, 6)):
        is_mal = rng.random() < 0.4
        diameter_mm = rng.uniform(7, 20) if is_mal else rng.uniform(4, 14)
        radius_mm = diameter_mm / 2
        radii_vox = np.array([radius_mm / 2.5, radius_mm / vx, radius_mm / vx])
        margin = 1.6 if is_mal else 1.25             # malignant lumps stick out further
        for _attempt in range(200):
            center_irc = lung_voxels[rng.integers(len(lung_voxels))].astype(float)
            ok = (fits_in_lung(center_irc, radii_vox * margin + 1)
                  and all(np.linalg.norm((center_irc - n["irc"]) * [2.5, vx, vx]) > 25 for n in nodules))
            if ok:
                break
        if not ok:
            continue
        blob = _ellipsoid_mask(grid, center_irc, radii_vox)
        if is_mal:   # lobulated / spiculated: add a few smaller lumps around the edge
            for _ in range(rng.integers(3, 7)):
                direction = rng.normal(0, 1, 3)
                direction /= np.linalg.norm(direction)
                lump_c = center_irc + direction * radii_vox * rng.uniform(0.6, 1.0)
                blob |= _ellipsoid_mask(grid, lump_c, radii_vox * rng.uniform(0.3, 0.55))
            hu = rng.uniform(10, 60)
        else:
            hu = rng.uniform(250, 450) if rng.random() < 0.3 else rng.uniform(0, 50)
        vol[blob] = hu + rng.normal(0, 20, blob.sum())
        nodules.append(dict(irc=center_irc, diameter_mm=diameter_mm, is_mal=is_mal, radii=radii_vox))

    vol[fov] = -3024.0                       # outside the scanner's field of view
    write_mhd(out_dir / f"{series_uid}.mhd", np.round(vol).astype(np.int16),
              origin_xyz, vxSize_xyz, direction_a)

    to_xyz = lambda irc: tuple(irc2xyz(irc, origin_xyz, vxSize_xyz, direction_a))
    annotations, candidates = [], []
    for n in nodules:
        # The annotation centre and the candidate centre differ slightly, like in LUNA
        ann_xyz = np.array(to_xyz(n["irc"])) + rng.normal(0, n["diameter_mm"] / 20, 3)
        cand_xyz = np.array(to_xyz(n["irc"])) + rng.normal(0, n["diameter_mm"] / 20, 3)
        annotations.append((series_uid, *ann_xyz, n["diameter_mm"], n["is_mal"]))
        candidates.append((series_uid, *cand_xyz, 1))

    def far_from_nodules(irc):
        return all(np.linalg.norm((irc - n["irc"]) * [2.5, vx, vx]) > n["diameter_mm"] / 2 + 4
                   for n in nodules)

    n_neg = rng.integers(350, 450)
    while sum(c[-1] == 0 for c in candidates) < n_neg:
        if rng.random() < 0.35:                                      # hard negative: on a vessel
            irc = vessel_points[rng.integers(len(vessel_points))]
        else:                                                        # easy negative: lung tissue
            irc = lung_voxels[rng.integers(len(lung_voxels))].astype(float)
        irc = irc + rng.normal(0, 0.5, 3)
        if far_from_nodules(irc):
            candidates.append((series_uid, *to_xyz(irc), 0))
    return annotations, candidates


def generate_dataset(out_dir, n_series=30, seed=0):
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    rng = np.random.default_rng(seed)
    all_ann, all_cand = [], []
    for s in range(n_series):
        series_uid = UID_PREFIX + "".join(str(d) for d in rng.integers(0, 10, 30))
        subset_dir = out_dir / f"subset{s % 2}"
        subset_dir.mkdir(parents=True, exist_ok=True)
        ann, cand = _make_series(rng, series_uid, subset_dir)
        all_ann += ann
        all_cand += cand
        print(f"  generated CT {s + 1:2d}/{n_series}: {len(ann)} nodules, {len(cand) - len(ann)} negatives")

    rng.shuffle(all_cand)
    fmt = lambda v: f"{v:.6f}" if isinstance(v, float) else str(v)
    with open(out_dir / "candidates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seriesuid", "coordX", "coordY", "coordZ", "class"])
        w.writerows([[fmt(v) for v in row] for row in all_cand])
    with open(out_dir / "annotations.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seriesuid", "coordX", "coordY", "coordZ", "diameter_mm"])
        w.writerows([[fmt(float(v)) if i else v for i, v in enumerate(row[:5])] for row in all_ann])
    with open(out_dir / "annotations_with_malignancy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seriesuid", "coordX", "coordY", "coordZ", "diameter_mm", "mal_bool"])
        w.writerows([[*[fmt(float(v)) if i else v for i, v in enumerate(row[:5])], str(bool(row[5]))]
                     for row in all_ann])
    print(f"Synthetic LUNA data written to {out_dir}: {n_series} CTs, "
          f"{len(all_ann)} nodules, {len(all_cand)} candidates")


if __name__ == "__main__":
    from .luna_util import LUNA_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--series", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    generate_dataset(LUNA_DIR, args.series, args.seed)
