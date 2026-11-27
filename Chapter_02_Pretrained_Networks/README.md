# Chapter 2: Pretrained networks

This chapter uses networks that other people have already trained: an image classifier (ResNet), an image-to-image GAN (CycleGAN horse→zebra), and models published through Torch Hub.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | `torchvision.models`: AlexNet and ResNet-101, their layers and parameter counts | 2.1.1-2.1.3 | `01_torchvision_models.py` |
| 2 | Preprocessing, `eval()`, softmax and top-5 predictions with ResNet | 2.1.4-2.1.5 | `02_resnet_classify_image.py` |
| 3 | The GAN game, CycleGAN, and the `ResNetGenerator` that turns horses into zebras | 2.2 | `03_cyclegan_horse_to_zebra.py` |
| 4 | Publishing (`hubconf.py`) and loading models with Torch Hub | 2.4 | `04_torch_hub.py`, `hub_repo/hubconf.py` |

NeuralTalk2 (section 2.3, image captioning) lives in a separate repository with its own large download, so it isn't reproduced here.

## Run

```bash
cd Chapter_02_Pretrained_Networks
python 01_torchvision_models.py
python 02_resnet_classify_image.py                  # offline, random weights
python 02_resnet_classify_image.py --pretrained     # real ImageNet weights (download)
python 03_cyclegan_horse_to_zebra.py --download     # real horse2zebra weights (download)
python 04_torch_hub.py
```

Use `--image path/to/photo.jpg` with scripts 2 and 3 to try your own photos.

## Changes from the book
- `models.resnet101(pretrained=True)` is now `models.resnet101(weights="DEFAULT")`, and class names come from `weights.meta["categories"]`, so `imagenet_classes.txt` is no longer needed.
- Scripts run offline by default (random weights and a generated cartoon image). They print a note when the predictions are meaningless for that reason.

## Key takeaways
- Always preprocess inputs exactly as the model was trained (size, scaling, mean/std).
- Call `model.eval()` before inference.
- A GAN generator is an ordinary `nn.Module` that maps an image to an image.
- Torch Hub needs only a `hubconf.py` with entry-point functions.
