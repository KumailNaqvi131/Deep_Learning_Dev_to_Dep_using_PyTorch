# Chapter 8: Using convolutions to generalize

This chapter replaces the fully connected classifier from Chapter 7 with convolutional networks, then explores model design: width, regularization, depth and skip connections.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | What convolutions do, `nn.Conv2d` shapes, padding, hand-made blur and edge kernels | 8.1-8.2.2 | `01_convolutions_in_action.py` |
| 2 | Max pooling, receptive field, a full `nn.Sequential` convnet and the flatten problem | 8.2.3-8.2.4 | `02_pooling_and_depth.py` |
| 3 | Subclassing `nn.Module`, parameter registration (`ModuleList`), the functional API | 8.3 | `03_subclassing_nn_module.py` |
| 4 | Training on the GPU, accuracy, saving and loading a `state_dict` | 8.4 | `04_training_convnet.py` |
| 5 | Width, L2 weight decay, dropout, batch normalization | 8.5.1-8.5.2 | `05_width_and_regularization.py` |
| 6 | Depth, skip connections, a deep ResNet built from `ResBlock`s | 8.5.3 | `06_depth_and_skip_connections.py` |
| 7 | Comparing all the designs (table and bar chart) | 8.5.4 | `07_compare_designs.py` |

`convnet_training.py` holds the shared training loop, validation and data loaders.

## Run

```bash
cd Chapter_08_Convolutions
python 01_convolutions_in_action.py
python 02_pooling_and_depth.py
python 03_subclassing_nn_module.py
python 04_training_convnet.py           # about 10 s on a GPU
python 05_width_and_regularization.py   # 4 models
python 06_depth_and_skip_connections.py # 3 models (--blocks 100 for the book's deep ResNet)
python 07_compare_designs.py
```

Add `--cifar` to scripts 4-6 to use the real CIFAR-10 (download).

## Results on the synthetic CIFAR-2 (100 epochs, RTX GPU)

| model | train | val |
|---|---|---|
| fully connected (Ch. 7) | 0.89 | 0.74 |
| baseline `Net` | 0.91 | 0.84 |
| width (32 channels) | 0.93 | 0.86 |
| L2 regularization | 0.92 | 0.87 |
| dropout | 0.84 | 0.79 |
| batch norm | 1.00 | 0.81 |
| depth (3 convs) | 0.94 | 0.90 |
| one skip connection | 0.99 | 0.92 |
| deep ResNet (20 blocks) | 0.88 | 0.85 |

The pattern matches the book's figure 8.13: convolutions beat the fully connected network, batch norm fits the training set fastest and overfits, and depth with skip connections generalizes best.

## Changes from the book
- `NetResDeep` creates independent `ResBlock`s. The book's `n_blocks * [ResBlock(...)]` repeats the same block object, so all blocks share one set of weights.

## Key takeaways
- Convolutions are local and reuse the same weights at every position, so they have few parameters and are translation invariant.
- Pooling and stacking layers let deeper layers see larger regions.
- Subclass `nn.Module` for anything that isn't a straight pipeline. Keep submodules as attributes or in `nn.ModuleList`.
- Move both the model and every batch to the same device. Save `state_dict()`, not the whole model.
- Skip connections (`out = f(x) + x`) make very deep networks trainable.
