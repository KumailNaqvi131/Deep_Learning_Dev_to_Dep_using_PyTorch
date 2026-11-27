"""
Chapter 14 — End-to-end nodule analysis, and where to go next
Topic 4: Bridging segmentation and classification: the full pipeline
         (book sections 14.1, 14.3-14.4, 14.6)

For each CT scan:
  1. segmentCt              run the U-Net on every slice -> per-voxel nodule mask
                            (threshold 0.5, then erode 1 voxel to drop specks)
  2. groupSegmentationOutput  connected flagged voxels -> one candidate each,
                            centre = density-weighted centre of mass
  3. classifyCandidates     nodule classifier (Ch. 12) on each candidate, and the
                            malignancy classifier (03_*.py) if available
  4. match_and_score        compare with the annotations: a 3x4 confusion matrix

    rows:    Non-Nodules | Benign | Malignant                     (the truth)
    columns: Complete Miss | Filtered Out | Pred. Benign | Pred. Malignant   (what we did)

Run:
    python 04_nodule_analysis.py                 # all validation CTs
    python 04_nodule_analysis.py --series-uid 1.3.6.1...   # one CT
    python 04_nodule_analysis.py --include-train # training CTs too (optimistic!)
"""

import argparse
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import get_device, get_logger
from common.luna_dsets import (CandidateInfoTuple, Luna2dSegmentationDataset, LunaDataset,
                               getCandidateInfoDict, getCt, split_series)
from common.luna_pretrained import load_cls_model, load_mal_model, load_seg_model
from common.luna_util import irc2xyz

log = get_logger(__name__)

# --------------------------------------------------------------------------------------------
# scipy.ndimage provides binary_erosion, label and center_of_mass (the book uses them).
# Small NumPy versions are included so scipy is optional.
# --------------------------------------------------------------------------------------------
try:
    from scipy.ndimage import binary_erosion, center_of_mass, label
except ImportError:
    def binary_erosion(mask, iterations=1):
        """Keep a voxel only if it and its 6 face neighbours are all set."""
        for _ in range(iterations):
            p = np.pad(mask, 1, constant_values=False)
            mask = (p[1:-1, 1:-1, 1:-1] & p[:-2, 1:-1, 1:-1] & p[2:, 1:-1, 1:-1]
                    & p[1:-1, :-2, 1:-1] & p[1:-1, 2:, 1:-1] & p[1:-1, 1:-1, :-2] & p[1:-1, 1:-1, 2:])
        return mask

    def label(mask):
        """Connected components (6-connectivity) by breadth-first search."""
        labels = np.zeros(mask.shape, dtype=np.int32)
        count = 0
        for start in zip(*np.nonzero(mask)):
            if labels[start]:
                continue
            count += 1
            labels[start] = count
            queue = deque([start])
            while queue:
                i, r, c = queue.popleft()
                for di, dr, dc in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                    n = (i + di, r + dr, c + dc)
                    if all(0 <= n[k] < mask.shape[k] for k in range(3)) and mask[n] and not labels[n]:
                        labels[n] = count
                        queue.append(n)
        return labels, count

    def center_of_mass(weights, labels, index):
        coords = np.indices(weights.shape).reshape(3, -1)
        w, lab = weights.ravel(), labels.ravel()
        return [tuple((coords[:, lab == i] * w[lab == i]).sum(1) / w[lab == i].sum()) for i in index]


class NoduleAnalysisApp:
    def __init__(self, sys_argv=None):
        parser = argparse.ArgumentParser()
        parser.add_argument("--batch-size", type=int, default=4)
        parser.add_argument("--series-uid", default=None)
        parser.add_argument("--include-train", action="store_true", default=False)
        parser.add_argument("--no-malignancy", action="store_true", default=False)
        self.cli_args = parser.parse_args(sys_argv if sys_argv is not None else sys.argv[1:])
        self.device = get_device()
        self.seg_model = load_seg_model(self.device)
        self.cls_model = load_cls_model(self.device)
        self.malignancy_model = None if self.cli_args.no_malignancy else load_mal_model(self.device)

    # 14.3.1 Segmentation ---------------------------------------------------------------------
    def segmentCt(self, ct, series_uid):
        with torch.no_grad():
            output_a = np.zeros_like(ct.hu_a, dtype=np.float32)
            seg_ds = Luna2dSegmentationDataset(contextSlices_count=3, series_uid=series_uid, fullCt_bool=True)
            seg_dl = DataLoader(seg_ds, batch_size=self.cli_args.batch_size)
            for input_t, _, _, slice_ndx_list in seg_dl:
                prediction_g = self.seg_model(input_t.to(self.device))
                for i, slice_ndx in enumerate(slice_ndx_list):
                    output_a[slice_ndx] = prediction_g[i].cpu().numpy()
            mask_a = output_a > 0.5
            mask_a = binary_erosion(mask_a, iterations=1)      # remove 1-voxel noise
        return mask_a

    # 14.3.2 Grouping voxels into nodule candidates ----------------------------------------------
    def groupSegmentationOutput(self, series_uid, ct, clean_a):
        candidateLabel_a, candidate_count = label(clean_a)
        centerIrc_list = center_of_mass(ct.hu_a.clip(-1000, 1000) + 1001,   # weights must be > 0
                                        labels=candidateLabel_a,
                                        index=np.arange(1, candidate_count + 1))
        candidateInfo_list = []
        for center_irc in centerIrc_list:
            center_xyz = irc2xyz(center_irc, ct.origin_xyz, ct.vxSize_xyz, ct.direction_a)
            assert np.all(np.isfinite(center_irc)) and np.all(np.isfinite(center_xyz))
            candidateInfo_list.append(CandidateInfoTuple(False, False, False, 0.0, series_uid,
                                                         tuple(center_xyz)))
        return candidateInfo_list

    # 14.3.3 Classification to reduce false positives -----------------------------------------------
    def classifyCandidates(self, ct, candidateInfo_list):
        if not candidateInfo_list:
            return []
        cls_ds = LunaDataset(sortby_str="series_uid", candidateInfo_list=candidateInfo_list)
        cls_dl = DataLoader(cls_ds, batch_size=32)
        classifications_list = []
        for input_t, _, _, _series_list, center_list in cls_dl:
            input_g = input_t.to(self.device)
            with torch.no_grad():
                _, probability_nodule_g = self.cls_model(input_g)
                if self.malignancy_model is not None:
                    _, probability_mal_g = self.malignancy_model(input_g)
                else:
                    probability_mal_g = torch.zeros_like(probability_nodule_g)
            for center_irc, prob_nodule, prob_mal in zip(center_list, probability_nodule_g[:, 1].tolist(),
                                                         probability_mal_g[:, 1].tolist()):
                center_xyz = irc2xyz(center_irc, ct.origin_xyz, ct.vxSize_xyz, ct.direction_a)
                classifications_list.append((prob_nodule, prob_mal, center_xyz, center_irc))
        return classifications_list

    def main(self):
        if self.cli_args.series_uid:
            series_list = [self.cli_args.series_uid]
        else:
            all_series = getCandidateInfoDict().keys()
            series_list = split_series(all_series, 10, True)
            if self.cli_args.include_train:
                series_list += split_series(all_series, 10, False)

        all_confusion = np.zeros((3, 4), dtype=int)
        for series_uid in series_list:
            ct = getCt(series_uid)
            mask_a = self.segmentCt(ct, series_uid)
            candidateInfo_list = self.groupSegmentationOutput(series_uid, ct, mask_a)
            classifications_list = self.classifyCandidates(ct, candidateInfo_list)

            print(f"\nCT ...{series_uid[-12:]}: {int(mask_a.sum())} voxels flagged -> "
                  f"{len(candidateInfo_list)} candidates")
            for prob, prob_mal, center_xyz, center_irc in classifications_list:
                if prob > 0.5:
                    s = f"  nodule prob {prob:.3f}, "
                    if self.malignancy_model is not None:
                        s += f"malignancy prob {prob_mal:.3f}, "
                    print(s + f"center xyz {tuple(round(float(v), 1) for v in center_xyz)}")

            one_confusion = match_and_score(classifications_list, getCandidateInfoDict()[series_uid])
            all_confusion += one_confusion
            print_confusion(series_uid[-12:], one_confusion, self.malignancy_model is not None)
        print_confusion("Total", all_confusion, self.malignancy_model is not None)
        return all_confusion


def match_and_score(detections, truth, threshold=0.5, threshold_mal=0.5):
    """3x4 confusion matrix (book listing 14.6 / nodule_analysis.py)."""
    true_nodules = [c for c in truth if c.isNodule_bool]
    truth_diams = np.array([c.diameter_mm for c in true_nodules])
    truth_xyz = np.array([c.center_xyz for c in true_nodules])
    detected_xyz = np.array([n[2] for n in detections])
    # 1: found by segmentation but filtered out by the classifier
    # 2: predicted (benign) nodule   3: predicted malignant nodule
    detected_classes = np.array([1 if d[0] < threshold else (2 if d[1] < threshold_mal else 3)
                                 for d in detections])
    confusion = np.zeros((3, 4), dtype=int)
    if len(detected_xyz) == 0:
        for tn in true_nodules:
            confusion[2 if tn.isMal_bool else 1, 0] += 1
    elif len(truth_xyz) == 0:
        for dc in detected_classes:
            confusion[0, dc] += 1
    else:
        # a detection matches a nodule if it is within 0.7 diameters of its centre
        normalized_dists = np.linalg.norm(truth_xyz[:, None] - detected_xyz[None], ord=2, axis=-1) \
            / truth_diams[:, None]
        matches = normalized_dists < 0.7
        unmatched_detections = np.ones(len(detections), dtype=bool)
        matched_true_nodules = np.zeros(len(true_nodules), dtype=int)
        for i_tn, i_detection in zip(*matches.nonzero()):
            matched_true_nodules[i_tn] = max(matched_true_nodules[i_tn], detected_classes[i_detection])
            unmatched_detections[i_detection] = False
        for ud, dc in zip(unmatched_detections, detected_classes):
            if ud:
                confusion[0, dc] += 1
        for tn, dc in zip(true_nodules, matched_true_nodules):
            confusion[2 if tn.isMal_bool else 1, dc] += 1
    return confusion


def print_confusion(label, confusions, do_mal):
    row_labels = ["Non-Nodules", "Benign", "Malignant"]
    if do_mal:
        col_labels = ["", "Complete Miss", "Filtered Out", "Pred. Benign", "Pred. Malignant"]
    else:
        col_labels = ["", "Complete Miss", "Filtered Out", "Pred. Nodule"]
        confusions = np.concatenate([confusions[:, :-2], confusions[:, -2:].sum(1, keepdims=True)], 1)
    cell_width = 16
    f = "{:>" + str(cell_width) + "}"
    print(label)
    print(" | ".join([f.format(s) for s in col_labels]))
    for i, (l, r) in enumerate(zip(row_labels, confusions)):
        r = [l] + list(r)
        if i == 0:
            r[1] = ""                  # non-nodules that segmentation ignored: not counted
        print(" | ".join([f.format(str(s)) for s in r]))


if __name__ == "__main__":
    confusion = NoduleAnalysisApp().main()
    found = confusion[1:, 2:].sum()
    total = confusion[1:].sum()
    print(f"\nNodules found and kept by the classifier: {found} of {total}; "
          f"false alarms (non-nodules predicted as nodules): {confusion[0, 2:].sum()}")
