# Chapter 14: End-to-end nodule analysis, and where to go next

This chapter connects everything: segmentation finds candidates, grouping turns flagged voxels into candidates, the classifier removes false positives, and a fine-tuned model estimates malignancy. The pipeline is checked against the annotations on CT scans it has never seen.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | Independence of the validation set: split by CT scan, not by candidate | 14.2 | `01_independent_validation_set.py` |
| 2 | ROC curves and AUC, a malignancy baseline from nodule diameter | 14.5.1-14.5.2 | `02_malignancy_diameter_baseline.py` |
| 3 | Fine-tuning the nodule classifier into a malignancy classifier (`--finetune-depth` 1 and 2), compared with the baseline | 14.5.3-14.5.4 | `03_finetune_malignancy.py` |
| 4 | `NoduleAnalysisApp`: segment → group (`label`, `center_of_mass`) → classify → malignancy → confusion matrix against the truth | 14.1, 14.3-14.4, 14.6 | `04_nodule_analysis.py` |

## Run

```bash
cd Chapter_14_End_to_End_Nodule_Analysis
python 01_independent_validation_set.py
python 02_malignancy_diameter_baseline.py
python 03_finetune_malignancy.py          # ~1-2 minutes on a GPU
python 04_nodule_analysis.py              # the full pipeline on the validation CTs
```

These scripts reuse the classifier from Chapter 12 (`cls_model.best.state`) and the segmentation model from Chapter 13 (`seg_model.best.state`). If either is missing, it's trained automatically (a short run) the first time, so the chapter also runs on its own.

## Example output (synthetic data)

```
Total
                 |    Complete Miss |     Filtered Out |     Pred. Benign |  Pred. Malignant
     Non-Nodules |                  |                0 |                0 |                0
          Benign |                1 |                0 |                4 |                1
       Malignant |                0 |                0 |                1 |                3
```

That is 9 of 10 validation nodules found, with no false alarms and 7 of 9 malignancy calls right. The synthetic CTs are much easier than real ones. The book's real-data results have many more false positives to filter out.

## Changes from the book
- `scipy` is optional. `04` includes small NumPy versions of `binary_erosion`, `label` and `center_of_mass`.
- The malignancy labels come from `annotations_with_malignancy.csv`. The synthetic generator writes this file. For real LUNA data, copy it from the book's repository.
- The validation set is only 3 CT scans (about 10 nodules), so AUC values vary a lot. The book's real-data numbers are diameter baseline 0.901, fine-tuned depth 1 0.888, depth 2 0.911.

## Key takeaways
- Validation data must be independent at the level that matters, here the patient or CT scan, and shared by every model in the pipeline.
- Always build a simple baseline (diameter) before training a model, and compare with a threshold-free metric such as AUC.
- Fine-tuning reuses learned features: replace the head and retrain only the last layers.
- An end-to-end evaluation (the confusion matrix) shows where the pipeline loses nodules: segmentation misses, or classifier filtering.
