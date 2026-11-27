# Chapter 11: Training a classification model to detect suspected tumors

The first model and training loop of the project: a 3D convnet that classifies each candidate crop as nodule or non-nodule, inside a command-line training application.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | `LunaBlock` and `LunaModel`: tail (BatchNorm), backbone (4 conv blocks), head (Linear + Softmax), Kaiming init, shape walk-through | 11.4 | `01_luna_model.py` |
| 2 | `enumerateWithEstimate`: progress logs with an estimated finish time | 11.7.2 | `02_enumerate_with_estimate.py` |
| 3 | `LunaTrainingApp`: CLI entry point, model/optimizer/DataLoader setup, `computeBatchLoss`, per-sample metrics tensor, `logMetrics`, TensorBoard | 11.1-11.3, 11.5-11.10 | `03_training_app.py` |

## Run

```bash
cd Chapter_11_Classification_Model
python 01_luna_model.py
python 02_enumerate_with_estimate.py
python 03_training_app.py                    # ~1 minute on a GPU
python 03_training_app.py --epochs 5 --num-workers 4 my_run
tensorboard --logdir outputs/runs            # needs: pip install tensorboard
```

## What you should see

```
E2 val      0.0706 loss,  99.1% correct
E2 val_neg  0.0004 loss, 100.0% correct (1210 of 1210)
E2 val_pos  7.7892 loss,   0.0% correct (0 of 11)
```

That is "99% correct" with **zero nodules found**, the same surprise as in book section 11.8. With about 100 negatives per positive, predicting "not a nodule" every time scores 99%. Chapter 12 fixes this with better metrics, a balanced dataset and augmentation.

## Changes from the book
- `LunaDataset` comes from `common/luna_dsets.py` and returns five items `(input, label, label_index, series_uid, center_irc)`, the Chapter 14 form. Its validation split is by CT scan, which Chapter 14 explains, instead of by candidate.
- TensorBoard is optional. Without it, metrics are only logged to the console.

## Key takeaways
- Structure training code as an application: argument parsing, `init*` methods, a `main` loop, training and validation passes, and metric logging.
- Use `CrossEntropyLoss(reduction="none")` to keep a loss per sample, so you can break metrics down by class.
- A single accuracy number hides class imbalance. Always look at per-class results.
