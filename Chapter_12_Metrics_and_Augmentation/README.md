# Chapter 12: Improving training with metrics and augmentation

This chapter fixes the "99% correct, 0 nodules found" model from Chapter 11. It adds metrics that expose the problem (precision, recall, F1), balances the training data, and uses data augmentation against the overfitting that balancing causes.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | False positives and negatives, precision, recall, F1 (the guard dogs Roxie and Preston), why not the mean or min | 12.2-12.3 | `01_precision_recall_f1.py` |
| 2 | Balancing positives and negatives by sampling (`ratio_int`), `shuffleSamples` | 12.4 | `02_balanced_dataset.py` |
| 3 | Data augmentation with an affine matrix: mirror, shift, scale, rotate, noise (`affine_grid` + `grid_sample`) | 12.5-12.6.1 | `03_data_augmentation.py` |
| 4 | Training unbalanced, balanced, and balanced plus augmented, and comparing them | 12.3.4, 12.4.2, 12.6.2 | `04_train_balanced_augmented.py` |

The full training app with these improvements is in [`common/luna_training.py`](../common/luna_training.py) (`ClassificationTrainingApp`).

## Run

```bash
cd Chapter_12_Metrics_and_Augmentation
python 01_precision_recall_f1.py
python 02_balanced_dataset.py
python 03_data_augmentation.py        # saves outputs/augmentations.png
python 04_train_balanced_augmented.py # 3 runs x 3 epochs, ~4 minutes on a GPU
```

`04` saves the final classifier as `outputs/cls_model.best.state`. Chapters 14 and 15 use it. If it's missing, they train a quick one themselves.

## Example results (synthetic data, 3 epochs)

| run | val precision | val recall | val F1 |
|---|---|---|---|
| unbalanced | 0.00 | 0.00 | 0.00 |
| balanced | 0.37 | 1.00 | 0.54 |
| balanced + augmented | 0.15-0.48 | 1.00 | 0.26-0.65 |

The validation set is only 3 CT scans, so precision varies a lot between runs. Augmented training needs more epochs (`--epochs 10`) before it pays off.

## Key takeaways
- Accuracy is misleading on imbalanced data. Track precision, recall and F1, ideally per class.
- Balancing by sampling teaches the model what positives look like, at the cost of more false positives.
- Repeating the same few positives leads to overfitting. Augmentation makes each repetition look different.
- Only use augmentations that keep the label true. Here that means rotating in the slice plane only, because the voxels are not cubes.
