"""
Chapter 14 — End-to-end nodule analysis, and where to go next
Topic 2: Predicting malignancy: an area-under-the-curve baseline by diameter
         (book sections 14.5.1-14.5.2)

Before training a model, find a simple baseline. Larger nodules are more often
malignant, so: "malignant if diameter >= threshold". Sweeping the threshold from large
to small gives one (false positive rate, true positive rate) point per threshold:
the ROC curve. The area under it (AUC) summarises it in one number:
    1.0 = perfect,  0.5 = coin flip.

Our malignancy model (03_finetune_malignancy.py) has to beat this AUC to be useful.

Run:
    python 02_malignancy_diameter_baseline.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from common import outputs_dir, try_import_matplotlib
from common.luna_dsets import MalignantLunaDataset, getCandidateInfoList

OUT = outputs_dir(__file__)


def diameter_roc(nodules):
    is_mal = torch.tensor([n.isMal_bool for n in nodules])
    diam = torch.tensor([n.diameter_mm for n in nodules])
    num_mal = is_mal.sum()
    num_ben = len(is_mal) - num_mal

    threshold = torch.linspace(diam.max(), diam.min(), steps=100)
    predictions = diam[None] >= threshold[:, None]          # [thresholds, nodules]
    tp_diam = (predictions & is_mal[None]).sum(1).float() / num_mal     # true positive rate
    fp_diam = (predictions & ~is_mal[None]).sum(1).float() / num_ben    # false positive rate

    fp_diam_diff = fp_diam[1:] - fp_diam[:-1]               # trapezoid rule
    tp_diam_avg = (tp_diam[1:] + tp_diam[:-1]) / 2
    auc_diam = (fp_diam_diff * tp_diam_avg).sum()
    return threshold, fp_diam, tp_diam, auc_diam.item()


if __name__ == "__main__":
    ds = MalignantLunaDataset(val_stride=10, isValSet_bool=True)
    nodules = ds.ben_list + ds.mal_list
    print(f"validation nodules: {len(ds.ben_list)} benign, {len(ds.mal_list)} malignant")
    threshold, fp, tp, auc = diameter_roc(nodules)
    print(f"AUC of 'malignant if diameter >= threshold' on the validation CTs: {auc:.3f}")

    for target in (0.0, 0.5, 1.0):        # a few operating points
        i = int(torch.argmin((tp - target).abs()))
        print(f"  threshold {threshold[i]:5.1f} mm -> TPR {tp[i]:.2f}, FPR {fp[i]:.2f}")

    all_nodules = [c for c in getCandidateInfoList() if c.isNodule_bool]
    _, fp_all, tp_all, auc_all = diameter_roc(all_nodules)
    print(f"\nsame baseline on all {len(all_nodules)} nodules (more stable estimate): AUC {auc_all:.3f}")
    print("The validation set has only a handful of nodules, so its AUC is noisy.")

    plt = try_import_matplotlib()
    if plt:
        fig = plt.figure(figsize=(5, 5))
        plt.plot(fp_all.numpy(), tp_all.numpy(), label=f"diameter, all nodules (AUC {auc_all:.2f})")
        plt.plot(fp.numpy(), tp.numpy(), label=f"diameter, validation (AUC {auc:.2f})")
        plt.plot([0, 1], [0, 1], "k:", label="coin flip")
        plt.xlabel("false positive rate")
        plt.ylabel("true positive rate")
        plt.legend()
        fig.savefig(OUT / "roc_diameter_baseline.png")
        print("Saved", OUT / "roc_diameter_baseline.png")
