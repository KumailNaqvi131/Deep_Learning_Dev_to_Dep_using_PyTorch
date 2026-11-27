"""LUNA datasets for Part 2, in their final form (built step by step in Chapters 10-14).

    getCandidateInfoList()        Ch. 10  one cleaned list of every candidate (+ Ch. 13/14 fields)
    Ct                            Ch. 10  one CT scan: HU array + coordinate metadata
      .buildAnnotationMask        Ch. 13  per-voxel "this is nodule" mask for segmentation
    getCtRawCandidate             Ch. 10  crop a fixed-size chunk around a candidate
    getCtAugmentedCandidate       Ch. 12  ... with random flip/offset/scale/rotation/noise
    LunaDataset                   Ch. 10  classification samples (+ Ch. 12 balancing, Ch. 14 split)
    MalignantLunaDataset          Ch. 14  benign vs malignant samples
    Luna2dSegmentationDataset     Ch. 13  7-slice inputs + mask for the U-Net (validation)
    TrainingLuna2dSegmentationDataset  Ch. 13  random 64x64 crops around nodules (training)

Names follow the book (camelCase, `_bool`/`_xyz`/`_irc` suffixes) so you can compare
this file with the listings line by line.
"""

import copy
import csv
import functools
import glob
import math
import os
import random
from collections import namedtuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .luna_util import LUNA_DIR, IrcTuple, ensure_luna_data, read_mhd, xyz2irc
from .utils import get_logger

log = get_logger(__name__)

# How many CT scans to keep in memory. The synthetic CTs are ~7 MB each; real LUNA CTs are
# ~100-500 MB each, which is why the book caches *crops* on disk instead (diskcache).
CT_CACHE_SIZE = int(os.environ.get("CT_CACHE_SIZE", 64))

CandidateInfoTuple = namedtuple(
    "CandidateInfoTuple",
    "isNodule_bool, hasAnnotation_bool, isMal_bool, diameter_mm, series_uid, center_xyz",
)


@functools.lru_cache(1)
def getCandidateInfoList(requireOnDisk_bool=True):
    """All candidates as CandidateInfoTuples: actual nodules first (largest first), then the rest.

    Positives come from the annotation file (which has the diameter and, in Chapter 14,
    malignancy). Negatives come from candidates.csv (class 0).
    """
    ensure_luna_data()
    mhd_list = glob.glob(str(LUNA_DIR / "subset*" / "*.mhd"))
    presentOnDisk_set = {os.path.split(p)[-1][:-4] for p in mhd_list}

    candidateInfo_list = []
    mal_file = LUNA_DIR / "annotations_with_malignancy.csv"
    ann_file = mal_file if mal_file.exists() else LUNA_DIR / "annotations.csv"
    with open(ann_file) as f:
        for row in list(csv.reader(f))[1:]:
            series_uid = row[0]
            if series_uid not in presentOnDisk_set and requireOnDisk_bool:
                continue
            annotationCenter_xyz = tuple(float(x) for x in row[1:4])
            annotationDiameter_mm = float(row[4])
            isMal_bool = len(row) > 5 and row[5] == "True"
            candidateInfo_list.append(CandidateInfoTuple(
                True, True, isMal_bool, annotationDiameter_mm, series_uid, annotationCenter_xyz))

    with open(LUNA_DIR / "candidates.csv") as f:
        for row in list(csv.reader(f))[1:]:
            series_uid = row[0]
            if series_uid not in presentOnDisk_set and requireOnDisk_bool:
                continue
            isNodule_bool = bool(int(row[4]))
            candidateCenter_xyz = tuple(float(x) for x in row[1:4])
            if not isNodule_bool:     # nodules are already in the list (from the annotations)
                candidateInfo_list.append(CandidateInfoTuple(
                    False, False, False, 0.0, series_uid, candidateCenter_xyz))

    candidateInfo_list.sort(reverse=True)
    return candidateInfo_list


@functools.lru_cache(1)
def getCandidateInfoDict(requireOnDisk_bool=True):
    """{series_uid: [CandidateInfoTuple, ...]}"""
    candidateInfo_dict = {}
    for candidateInfo_tup in getCandidateInfoList(requireOnDisk_bool):
        candidateInfo_dict.setdefault(candidateInfo_tup.series_uid, []).append(candidateInfo_tup)
    return candidateInfo_dict


class Ct:
    """One CT scan loaded from disk, in Hounsfield units clipped to -1000..1000."""

    def __init__(self, series_uid):
        mhd_path = glob.glob(str(LUNA_DIR / "subset*" / f"{series_uid}.mhd"))[0]
        ct_a, origin_xyz, vxSize_xyz, direction_a = read_mhd(mhd_path)
        ct_a = np.array(ct_a, dtype=np.float32)
        # Air is -1000 HU, water 0 HU, bone +1000 HU and up. Values below -1000 mean
        # "outside the scanner's field of view" and very bright values (metal, dense bone)
        # are irrelevant to nodules, so we clip both ends.
        ct_a.clip(-1000, 1000, ct_a)

        self.series_uid = series_uid
        self.hu_a = ct_a
        self.origin_xyz = origin_xyz
        self.vxSize_xyz = vxSize_xyz
        self.direction_a = direction_a

        candidateInfo_list = getCandidateInfoDict().get(series_uid, [])
        self.positiveInfo_list = [c for c in candidateInfo_list if c.isNodule_bool]
        self.positive_mask = self.buildAnnotationMask(self.positiveInfo_list)
        # slices that contain at least one nodule voxel (used for segmentation sampling)
        self.positive_indexes = self.positive_mask.sum(axis=(1, 2)).nonzero()[0].tolist()

    def buildAnnotationMask(self, positiveInfo_list, threshold_hu=-700):
        """Rough per-voxel nodule mask (book listing 13.3).

        From each nodule centre, walk outwards along each axis until the density drops
        below `threshold_hu` (we have left the nodule and reached lung tissue). That gives
        a bounding box; inside it, keep only the dense voxels.
        """
        boundingBox_a = np.zeros_like(self.hu_a, dtype=bool)
        for candidateInfo_tup in positiveInfo_list:
            center_irc = xyz2irc(candidateInfo_tup.center_xyz, self.origin_xyz,
                                 self.vxSize_xyz, self.direction_a)
            ci, cr, cc = int(center_irc.index), int(center_irc.row), int(center_irc.col)

            radii = []
            for axis in range(3):
                radius = 2
                try:
                    while True:
                        plus, minus = [ci, cr, cc], [ci, cr, cc]
                        plus[axis] += radius
                        minus[axis] -= radius
                        if min(minus) < 0:
                            raise IndexError
                        if not (self.hu_a[tuple(plus)] > threshold_hu
                                and self.hu_a[tuple(minus)] > threshold_hu):
                            break
                        radius += 1
                except IndexError:
                    radius -= 1
                radii.append(radius)
            index_radius, row_radius, col_radius = radii
            boundingBox_a[max(ci - index_radius, 0): ci + index_radius + 1,
                          max(cr - row_radius, 0): cr + row_radius + 1,
                          max(cc - col_radius, 0): cc + col_radius + 1] = True

        return boundingBox_a & (self.hu_a > threshold_hu)

    def getRawCandidate(self, center_xyz, width_irc):
        """Crop a `width_irc` chunk centred on `center_xyz` (shifted inwards at the edges)."""
        center_irc = xyz2irc(center_xyz, self.origin_xyz, self.vxSize_xyz, self.direction_a)
        slice_list = []
        for axis, center_val in enumerate(center_irc):
            start_ndx = int(round(center_val - width_irc[axis] / 2))
            end_ndx = int(start_ndx + width_irc[axis])
            assert 0 <= center_val < self.hu_a.shape[axis], \
                repr([self.series_uid, center_xyz, self.origin_xyz, self.vxSize_xyz, center_irc, axis])
            if start_ndx < 0:
                start_ndx, end_ndx = 0, int(width_irc[axis])
            if end_ndx > self.hu_a.shape[axis]:
                end_ndx = self.hu_a.shape[axis]
                start_ndx = int(self.hu_a.shape[axis] - width_irc[axis])
            slice_list.append(slice(start_ndx, end_ndx))
        ct_chunk = self.hu_a[tuple(slice_list)]
        pos_chunk = self.positive_mask[tuple(slice_list)]
        return ct_chunk, pos_chunk, center_irc


@functools.lru_cache(CT_CACHE_SIZE, typed=True)
def getCt(series_uid):
    return Ct(series_uid)


def getCtRawCandidate(series_uid, center_xyz, width_irc):
    ct = getCt(series_uid)
    ct_chunk, pos_chunk, center_irc = ct.getRawCandidate(center_xyz, width_irc)
    return ct_chunk.copy(), pos_chunk.copy(), center_irc


def getCtSampleSize(series_uid):
    ct = getCt(series_uid)
    return int(ct.hu_a.shape[0]), ct.positive_indexes


def getCtAugmentedCandidate(augmentation_dict, series_uid, center_xyz, width_irc):
    """A candidate crop with random 3D augmentation (book listings 12.11-12.17).

    We build a 4x4 affine matrix (flip, offset, scale, rotation), turn it into a sampling
    grid with F.affine_grid and resample the crop with F.grid_sample. Then we add noise.
    """
    ct_chunk, _pos_chunk, center_irc = getCtRawCandidate(series_uid, center_xyz, width_irc)
    ct_t = torch.tensor(ct_chunk).unsqueeze(0).unsqueeze(0).to(torch.float32)   # [1, 1, I, R, C]

    transform_t = torch.eye(4)
    for i in range(3):
        if "flip" in augmentation_dict and random.random() > 0.5:
            transform_t[i, i] *= -1
        if "offset" in augmentation_dict:
            offset_float = augmentation_dict["offset"]
            random_float = random.random() * 2 - 1
            transform_t[i, 3] = offset_float * random_float
        if "scale" in augmentation_dict:
            scale_float = augmentation_dict["scale"]
            random_float = random.random() * 2 - 1
            transform_t[i, i] *= 1.0 + scale_float * random_float

    if "rotate" in augmentation_dict:
        # Only rotate within the slice plane: voxels are not cubes (2.5 mm vs ~0.8 mm),
        # so rotating out of plane would distort the nodules.
        angle_rad = random.random() * math.pi * 2
        s, c = math.sin(angle_rad), math.cos(angle_rad)
        rotation_t = torch.tensor([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        transform_t @= rotation_t

    affine_t = F.affine_grid(transform_t[:3].unsqueeze(0).to(torch.float32),
                             list(ct_t.size()), align_corners=False)
    augmented_chunk = F.grid_sample(ct_t, affine_t, padding_mode="border", align_corners=False)

    if "noise" in augmentation_dict:
        augmented_chunk += torch.randn_like(augmented_chunk) * augmentation_dict["noise"]

    return augmented_chunk[0], center_irc


def split_series(series_list, val_stride, isValSet_bool):
    """Every `val_stride`-th CT goes to validation (split by *patient*, see Chapter 14)."""
    series_list = sorted(series_list)
    if isValSet_bool:
        assert val_stride > 0, val_stride
        series_list = series_list[::val_stride]
        assert series_list
    elif val_stride > 0:
        del series_list[::val_stride]
    return series_list


class LunaDataset(Dataset):
    """Classification samples: (crop [1, 32, 48, 48], one-hot label, label index, series_uid, center_irc).

    ratio_int=0  -> every candidate once per epoch, in their natural (very unbalanced) ratio
    ratio_int=N  -> balanced: one positive for every N negatives, `epoch_size` samples per epoch
    """

    def __init__(self, val_stride=0, isValSet_bool=None, series_uid=None, sortby_str="random",
                 ratio_int=0, augmentation_dict=None, candidateInfo_list=None, epoch_size=20000):
        self.ratio_int = ratio_int
        self.augmentation_dict = augmentation_dict
        self.epoch_size = epoch_size

        if candidateInfo_list:
            self.candidateInfo_list = copy.copy(candidateInfo_list)
        else:
            self.candidateInfo_list = copy.copy(getCandidateInfoList())

        if series_uid:
            self.series_list = [series_uid]
        else:
            self.series_list = split_series({c.series_uid for c in self.candidateInfo_list},
                                            val_stride, isValSet_bool)
        series_set = set(self.series_list)
        self.candidateInfo_list = [c for c in self.candidateInfo_list if c.series_uid in series_set]

        if sortby_str == "random":
            random.shuffle(self.candidateInfo_list)
        elif sortby_str == "series_uid":
            self.candidateInfo_list.sort(key=lambda x: (x.series_uid, x.center_xyz))
        elif sortby_str != "label_and_size":
            raise ValueError("Unknown sort: " + repr(sortby_str))

        self.neg_list = [c for c in self.candidateInfo_list if not c.isNodule_bool]
        self.pos_list = [c for c in self.candidateInfo_list if c.isNodule_bool]
        self.ben_list = [c for c in self.pos_list if not c.isMal_bool]
        self.mal_list = [c for c in self.pos_list if c.isMal_bool]

        log.info(f"{type(self).__name__}: {len(self.candidateInfo_list)} "
                 f"{'validation' if isValSet_bool else 'training'} samples from "
                 f"{len(self.series_list)} CTs, {len(self.neg_list)} neg, {len(self.pos_list)} pos, "
                 f"{'{}:1'.format(ratio_int) if ratio_int else 'unbalanced'} ratio")

    def shuffleSamples(self):
        if self.ratio_int:
            for lst in (self.candidateInfo_list, self.neg_list, self.pos_list,
                        self.ben_list, self.mal_list):
                random.shuffle(lst)

    def __len__(self):
        return self.epoch_size if self.ratio_int else len(self.candidateInfo_list)

    def __getitem__(self, ndx):
        if self.ratio_int:
            # Book listing 12.7: with ratio_int=2 the indexes go  pos, neg, neg, pos, neg, neg, ...
            pos_ndx = ndx // (self.ratio_int + 1)
            if ndx % (self.ratio_int + 1):
                neg_ndx = (ndx - 1 - pos_ndx) % len(self.neg_list)
                candidateInfo_tup = self.neg_list[neg_ndx]
            else:
                candidateInfo_tup = self.pos_list[pos_ndx % len(self.pos_list)]
        else:
            candidateInfo_tup = self.candidateInfo_list[ndx]
        return self.sampleFromCandidateInfo_tup(candidateInfo_tup, candidateInfo_tup.isNodule_bool)

    def sampleFromCandidateInfo_tup(self, candidateInfo_tup, label_bool):
        width_irc = (32, 48, 48)
        if self.augmentation_dict:
            candidate_t, center_irc = getCtAugmentedCandidate(
                self.augmentation_dict, candidateInfo_tup.series_uid,
                candidateInfo_tup.center_xyz, width_irc)
        else:
            candidate_a, _pos_a, center_irc = getCtRawCandidate(
                candidateInfo_tup.series_uid, candidateInfo_tup.center_xyz, width_irc)
            candidate_t = torch.from_numpy(candidate_a).to(torch.float32).unsqueeze(0)

        label_t = torch.tensor([not label_bool, label_bool], dtype=torch.long)
        index_t = int(label_bool)
        return candidate_t, label_t, index_t, candidateInfo_tup.series_uid, torch.tensor(center_irc)


class MalignantLunaDataset(LunaDataset):
    """Benign (label 0) vs malignant (label 1) nodules (Chapter 14).

    Balanced mode cycles malignant, benign, malignant, non-nodule, ... so the model also
    sees some non-nodules labelled 'not malignant'.
    """

    def __len__(self):
        return self.epoch_size if self.ratio_int else len(self.ben_list) + len(self.mal_list)

    def __getitem__(self, ndx):
        if self.ratio_int:
            if ndx % 2 != 0:
                candidateInfo_tup = self.mal_list[(ndx // 2) % len(self.mal_list)]
            elif ndx % 4 == 0:
                candidateInfo_tup = self.ben_list[(ndx // 4) % len(self.ben_list)]
            else:
                candidateInfo_tup = self.neg_list[(ndx // 4) % len(self.neg_list)]
        else:
            if ndx >= len(self.ben_list):
                candidateInfo_tup = self.mal_list[ndx - len(self.ben_list)]
            else:
                candidateInfo_tup = self.ben_list[ndx]
        return self.sampleFromCandidateInfo_tup(candidateInfo_tup, candidateInfo_tup.isMal_bool)


class Luna2dSegmentationDataset(Dataset):
    """Full CT slices for segmentation: (ct_t [7, R, C], mask [1, R, C], series_uid, slice_ndx).

    The input has `contextSlices_count` slices above and below the target slice as extra
    channels, so the 2D U-Net gets a little 3D context.
    """

    def __init__(self, val_stride=0, isValSet_bool=None, series_uid=None,
                 contextSlices_count=3, fullCt_bool=False):
        self.contextSlices_count = contextSlices_count
        self.fullCt_bool = fullCt_bool

        if series_uid:
            self.series_list = [series_uid]
        else:
            self.series_list = split_series(getCandidateInfoDict().keys(), val_stride, isValSet_bool)

        self.sample_list = []
        for series_uid in self.series_list:
            index_count, positive_indexes = getCtSampleSize(series_uid)
            if self.fullCt_bool:
                self.sample_list += [(series_uid, slice_ndx) for slice_ndx in range(index_count)]
            else:
                self.sample_list += [(series_uid, slice_ndx) for slice_ndx in positive_indexes]

        series_set = set(self.series_list)
        self.candidateInfo_list = [c for c in getCandidateInfoList() if c.series_uid in series_set]
        self.pos_list = [c for c in self.candidateInfo_list if c.isNodule_bool]

        log.info(f"{type(self).__name__}: {len(self.series_list)} "
                 f"{'validation' if isValSet_bool else 'training'} CTs, "
                 f"{len(self.sample_list)} slices, {len(self.pos_list)} nodules")

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, ndx):
        series_uid, slice_ndx = self.sample_list[ndx % len(self.sample_list)]
        return self.getitem_fullSlice(series_uid, slice_ndx)

    def getitem_fullSlice(self, series_uid, slice_ndx):
        ct = getCt(series_uid)
        ct_t = torch.zeros((self.contextSlices_count * 2 + 1, *ct.hu_a.shape[1:]))
        start_ndx = slice_ndx - self.contextSlices_count
        end_ndx = slice_ndx + self.contextSlices_count + 1
        for i, context_ndx in enumerate(range(start_ndx, end_ndx)):
            context_ndx = min(max(context_ndx, 0), ct.hu_a.shape[0] - 1)   # repeat edge slices
            ct_t[i] = torch.from_numpy(ct.hu_a[context_ndx].astype(np.float32))
        ct_t.clamp_(-1000, 1000)
        pos_t = torch.from_numpy(ct.positive_mask[slice_ndx]).unsqueeze(0)
        return ct_t, pos_t, ct.series_uid, slice_ndx


class TrainingLuna2dSegmentationDataset(Luna2dSegmentationDataset):
    """Training samples: random 64x64 crops (7 slices) that always contain a nodule."""

    def __init__(self, *args, epoch_size=4000, **kwargs):
        super().__init__(*args, **kwargs)
        self.epoch_size = epoch_size

    def __len__(self):
        return self.epoch_size

    def shuffleSamples(self):
        random.shuffle(self.candidateInfo_list)
        random.shuffle(self.pos_list)

    def __getitem__(self, ndx):
        candidateInfo_tup = self.pos_list[ndx % len(self.pos_list)]
        return self.getitem_trainingCrop(candidateInfo_tup)

    def getitem_trainingCrop(self, candidateInfo_tup):
        ct_a, pos_a, center_irc = getCtRawCandidate(
            candidateInfo_tup.series_uid, candidateInfo_tup.center_xyz, (7, 96, 96))
        pos_a = pos_a[3:4]                       # mask of the middle slice only

        row_offset = random.randrange(0, 32)     # random 64x64 window inside the 96x96 crop
        col_offset = random.randrange(0, 32)
        ct_t = torch.from_numpy(ct_a[:, row_offset:row_offset + 64,
                                     col_offset:col_offset + 64]).to(torch.float32)
        pos_t = torch.from_numpy(pos_a[:, row_offset:row_offset + 64,
                                       col_offset:col_offset + 64]).to(torch.long)
        return ct_t, pos_t, candidateInfo_tup.series_uid, center_irc.index


__all__ = ["CandidateInfoTuple", "getCandidateInfoList", "getCandidateInfoDict", "Ct", "getCt",
           "getCtRawCandidate", "getCtSampleSize", "getCtAugmentedCandidate", "LunaDataset",
           "MalignantLunaDataset", "Luna2dSegmentationDataset", "TrainingLuna2dSegmentationDataset",
           "IrcTuple", "split_series"]
