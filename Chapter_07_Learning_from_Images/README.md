# Chapter 7: Telling birds from airplanes: Learning from images

The first image classifier: a fully connected network that separates airplanes from birds in CIFAR-10.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | CIFAR-10, the `Dataset` class, `ToTensor`, computing mean/std, `Normalize` | 7.1 | `01_cifar10_dataset_and_transforms.py` |
| 2 | CIFAR-2, a fully connected model, softmax, `LogSoftmax` + `NLLLoss`, `CrossEntropyLoss`, why NLL beats MSE | 7.2.1-7.2.5 | `02_classifier_output_and_loss.py` |
| 3 | Training with minibatches and `DataLoader`, accuracy, a bigger model, parameter counts, translation sensitivity | 7.2.6-7.2.7 | `03_training_the_classifier.py` |

## Data
By default a **synthetic CIFAR-10** is generated in `data/cifar-10/`. It has the same ten classes and the same 32×32 RGB format: cartoon planes, birds, cars and so on, with random positions, colours, backgrounds, clutter and noise. Generation takes a few seconds and works offline. Add `--cifar` to any script to download and use the real CIFAR-10 (170 MB).

With the synthetic data, the fully connected model reaches about 73% validation accuracy (the book gets about 80% on real CIFAR-2). It overfits clearly, and its accuracy drops when the images are shifted. The convnets in Chapter 8 do much better.

## Run

```bash
cd Chapter_07_Learning_from_Images
python 01_cifar10_dataset_and_transforms.py
python 02_classifier_output_and_loss.py
python 03_training_the_classifier.py              # add --cifar --epochs 100 for the book's setup
```

## Key takeaways
- A `Dataset` needs only `__len__` and `__getitem__`. Transforms convert and normalise each sample.
- For classification, output one score per class and use `nn.CrossEntropyLoss` (log-softmax plus NLL).
- A `DataLoader` provides shuffled minibatches.
- Fully connected layers have a weight for every pixel. That means huge parameter counts and no translation invariance, which is why Chapter 8 uses convolutions.
