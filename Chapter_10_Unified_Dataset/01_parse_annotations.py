"""
Chapter 10 — Combining data sources into a unified dataset
Topic 1: Parsing LUNA's annotation data (book section 10.2)

Two CSV files describe the same nodules, but their centres don't match exactly.
getCandidateInfoList() merges them into ONE clean list of named tuples:

    CandidateInfoTuple(isNodule_bool, diameter_mm, series_uid, center_xyz)

The rest of the project only ever sees this list, never the messy raw files.

Run:
    python 01_parse_annotations.py
"""

import csv
import functools
import glob
import os
import sys
from collections import namedtuple
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.luna_util import LUNA_DIR, ensure_luna_data

CandidateInfoTuple = namedtuple(
    "CandidateInfoTuple",
    "isNodule_bool, diameter_mm, series_uid, center_xyz",
)


@functools.lru_cache(1)                     # parsing is slow-ish: do it once, keep it in memory
def getCandidateInfoList(requireOnDisk_bool=True):
    # Which CTs do we actually have? (lets us work with a subset of the 10 LUNA subsets)
    mhd_list = glob.glob(str(LUNA_DIR / "subset*" / "*.mhd"))
    presentOnDisk_set = {os.path.split(p)[-1][:-4] for p in mhd_list}

    # Group the annotations (centre + diameter) by series_uid
    diameter_dict = {}
    with open(LUNA_DIR / "annotations.csv", "r") as f:
        for row in list(csv.reader(f))[1:]:
            series_uid = row[0]
            annotationCenter_xyz = tuple([float(x) for x in row[1:4]])
            annotationDiameter_mm = float(row[4])
            diameter_dict.setdefault(series_uid, []).append(
                (annotationCenter_xyz, annotationDiameter_mm))

    candidateInfo_list = []
    with open(LUNA_DIR / "candidates.csv", "r") as f:
        for row in list(csv.reader(f))[1:]:
            series_uid = row[0]
            if series_uid not in presentOnDisk_set and requireOnDisk_bool:
                continue                       # this CT isn't on disk: skip it
            isNodule_bool = bool(int(row[4]))
            candidateCenter_xyz = tuple([float(x) for x in row[1:4]])

            # Find the annotation for this candidate: close enough on every axis?
            candidateDiameter_mm = 0.0
            for annotation_tup in diameter_dict.get(series_uid, []):
                annotationCenter_xyz, annotationDiameter_mm = annotation_tup
                for i in range(3):
                    delta_mm = abs(candidateCenter_xyz[i] - annotationCenter_xyz[i])
                    if delta_mm > annotationDiameter_mm / 4:   # radius / 2: a bounding-box check
                        break
                else:                                          # no break: all 3 axes matched
                    candidateDiameter_mm = annotationDiameter_mm
                    break

            candidateInfo_list.append(CandidateInfoTuple(
                isNodule_bool, candidateDiameter_mm, series_uid, candidateCenter_xyz))

    # Sort: real nodules first (largest first), then non-nodules
    candidateInfo_list.sort(reverse=True)
    return candidateInfo_list


if __name__ == "__main__":
    ensure_luna_data()
    candidateInfo_list = getCandidateInfoList()
    positives = [c for c in candidateInfo_list if c.isNodule_bool]
    print(f"{len(candidateInfo_list)} candidates, {len(positives)} nodules")
    print("\nfirst entries (largest nodules first):")
    for c in candidateInfo_list[:3]:
        print("  ", c._replace(series_uid="..." + c.series_uid[-8:]))
    print("last entry (a non-nodule, diameter 0):")
    print("  ", candidateInfo_list[-1]._replace(series_uid="..." + candidateInfo_list[-1].series_uid[-8:]))

    matched = sum(c.diameter_mm > 0 for c in positives)
    print(f"\n{matched} of {len(positives)} nodule candidates matched an annotation "
          "(the rest keep diameter 0.0)")

    # Show the mismatch between the two files for one nodule
    c = positives[0]
    with open(LUNA_DIR / "annotations.csv") as f:
        ann = [r for r in csv.reader(f) if r[0] == c.series_uid]
    print("\nthe same nodule in the two files:")
    print("  candidates.csv  :", tuple(round(v, 2) for v in c.center_xyz))
    nearest = min(ann, key=lambda r: sum(abs(float(r[i + 1]) - c.center_xyz[i]) for i in range(3)))
    print("  annotations.csv :", tuple(round(float(v), 2) for v in nearest[1:4]), "diameter", nearest[4])
