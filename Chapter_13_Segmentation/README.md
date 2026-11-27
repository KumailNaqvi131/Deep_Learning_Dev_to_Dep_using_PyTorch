# Chapter 13: Using segmentation to find suspected nodules

Steps 2 and 3 of the project need a way to *find* candidates in a whole CT, instead of relying on the candidate list. This chapter trains a U-Net that labels every pixel as nodule or background.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | Semantic segmentation, the U-Net (down path, up path, skip connections), `UNetWrapper` | 13.1-13.4 | `01_unet_model.py` |
| 2 | Ground-truth masks from centres (`buildAnnotationMask`), `Luna2dSegmentationDataset` (full slices plus context), `TrainingLuna2dSegmentationDataset` (64×64 crops) | 13.5 | `02_segmentation_dataset.py` |
| 3 | Augmentation on the GPU as an `nn.Module`, the Dice loss and the 8× false-negative weighting | 13.5.7, 13.6.3 | `03_gpu_augmentation_and_dice_loss.py` |
| 4 | `SegmentationTrainingApp`: Adam, Dice loss, per-pixel TP/FN/FP metrics, coloured validation images, saving the best-recall model | 13.6-13.7 | `04_train_segmentation.py` |

Library code: [`common/luna_models.py`](../common/luna_models.py) (`UNet`, `UNetWrapper`, `SegmentationAugmentation`), [`common/luna_dsets.py`](../common/luna_dsets.py) (datasets) and [`common/luna_training.py`](../common/luna_training.py) (`SegmentationTrainingApp`).

## Run

```bash
cd Chapter_13_Segmentation
python 01_unet_model.py
python 02_segmentation_dataset.py
python 03_gpu_augmentation_and_dice_loss.py
python 04_train_segmentation.py              # ~30 s on a GPU; --epochs 20 for more
```

`04` saves `outputs/seg_model.best.state` (used in Chapters 14 and 15) and `outputs/seg_model_val_epochN.png`. In the images, green means a nodule pixel was found, red is a false positive and orange is a missed nodule pixel.

## Changes from the book
- The U-Net is written in `common/luna_models.py` with the same options as the third-party implementation the book downloads (`depth`, `wf`, `padding`, `batch_norm`, `up_mode`).
- On the synthetic data the U-Net reaches about 0.9 precision and recall. Real CTs have many more nodule-like structures, and the book reports far lower precision.
- Synthetic nodules are kept away from the lung wall. Otherwise the rough bounding-box masks spill into the chest wall and teach the model that the wall is a nodule, which is a real weakness of `buildAnnotationMask`.

## Key takeaways
- Segmentation outputs a probability per pixel, and the U-Net's skip connections keep fine spatial detail.
- Train on crops around positives and validate on full slices. A fully convolutional network handles both sizes.
- With 99.9% background, pixel accuracy is meaningless. Use Dice (the per-pixel F1).
- Weighting false negatives favours recall: missing a nodule costs more than a false alarm.
