# Deep Learning with PyTorch: Chapter-by-Chapter Code

Runnable, commented Python scripts for every concept in **_Deep Learning with PyTorch_** by Eli Stevens, Luca Antiga and Thomas Viehmann (Manning, 2020).

The code is written for deep learning students, professionals and self-learners:
- **One concept per file**, numbered in reading order (`01_...py`, `02_...py`, ...). The docstring at the top of each file names the book section it covers.
- **Each script runs by itself** with `python <file>.py`. No Jupyter needed.
- **Works offline, no big downloads.** Small datasets in the original formats are generated automatically in `data/`: a synthetic CIFAR-10, wine and bike-sharing CSVs, and a synthetic LUNA lung-CT dataset with `.mhd`/`.raw` scans and the LUNA CSV files. Flags such as `--cifar`, `--csv`, `--pretrained` or the `LUNA_DIR` environment variable switch to the real data.
- **Updated for current PyTorch (2.x)**: the `weights=` API for torchvision models, `untyped_storage()`, `torch.onnx` via `torch.export`, and so on. Each chapter README lists what changed from the book.
- **GPU when available.** Every script uses CUDA (or Apple MPS) if present and falls back to the CPU.

## Setup

```bash
conda create -n dlwpt python=3.11 -y
conda activate dlwpt
pip install -r requirements.txt     # only torch, torchvision, numpy and pillow are required
```

For NVIDIA GPU builds of PyTorch, use the install command from https://pytorch.org/get-started/locally/. The other packages in `requirements.txt` are optional. Scripts print a message and skip the feature (plots, TensorBoard, Flask, ONNX, ...) when one is missing.

Check the setup:
```bash
python Chapter_01_Introducing_Deep_Learning_and_PyTorch/01_check_setup.py
```

## Chapters

### Part 1: Core PyTorch
| Chapter | Folder | What you'll code |
|---|---|---|
| 1. Introducing deep learning and the PyTorch library | [Chapter_01_Introducing_Deep_Learning_and_PyTorch](Chapter_01_Introducing_Deep_Learning_and_PyTorch/) | Setup check, a whole project pipeline in one file |
| 2. Pretrained networks | [Chapter_02_Pretrained_Networks](Chapter_02_Pretrained_Networks/) | AlexNet and ResNet, ImageNet inference, CycleGAN horse→zebra, Torch Hub |
| 3. It starts with a tensor | [Chapter_03_Tensors](Chapter_03_Tensors/) | Indexing, named tensors, dtypes, storage, stride, GPU, NumPy, saving |
| 4. Real-world data representation using tensors | [Chapter_04_Real_World_Data_Representation](Chapter_04_Real_World_Data_Representation/) | Images, CT volumes, wine table, bike time series, one-hot text, embeddings |
| 5. The mechanics of learning | [Chapter_05_Mechanics_of_Learning](Chapter_05_Mechanics_of_Learning/) | Linear model, gradient descent by hand, autograd, optimizers, validation |
| 6. Using a neural network to fit the data | [Chapter_06_Neural_Network_to_Fit_Data](Chapter_06_Neural_Network_to_Fit_Data/) | Activations, `nn.Linear`, `nn.Sequential`, first neural network |
| 7. Telling birds from airplanes | [Chapter_07_Learning_from_Images](Chapter_07_Learning_from_Images/) | CIFAR-10 `Dataset`, transforms, softmax, NLL/cross-entropy, fully connected classifier |
| 8. Using convolutions to generalize | [Chapter_08_Convolutions](Chapter_08_Convolutions/) | Convolutions, pooling, `nn.Module`, GPU training, width, dropout, batch norm, ResNets |

### Part 2: Learning from images in the real world: early detection of lung cancer
| Chapter | Folder | What you'll code |
|---|---|---|
| 9. Using PyTorch to fight cancer | [Chapter_09_Fighting_Cancer_Overview](Chapter_09_Fighting_Cancer_Overview/) | CT scans and Hounsfield units, the LUNA data, the 5-step plan |
| 10. Combining data sources into a unified dataset | [Chapter_10_Unified_Dataset](Chapter_10_Unified_Dataset/) | Parsing annotations, `Ct` class, patient ↔ voxel coordinates, `LunaDataset` |
| 11. Training a classification model | [Chapter_11_Classification_Model](Chapter_11_Classification_Model/) | `LunaModel` (3D CNN), training app, metrics, TensorBoard |
| 12. Improving training with metrics and augmentation | [Chapter_12_Metrics_and_Augmentation](Chapter_12_Metrics_and_Augmentation/) | Precision, recall, F1, balanced sampling, 3D data augmentation |
| 13. Using segmentation to find suspected nodules | [Chapter_13_Segmentation](Chapter_13_Segmentation/) | U-Net, segmentation masks and datasets, GPU augmentation, Dice loss |
| 14. End-to-end nodule analysis | [Chapter_14_End_to_End_Nodule_Analysis](Chapter_14_End_to_End_Nodule_Analysis/) | Independent validation, ROC/AUC, fine-tuning for malignancy, the full pipeline |

### Part 3: Deployment
| Chapter | Folder | What you'll code |
|---|---|---|
| 15. Deploying to production | [Chapter_15_Deploying_to_Production](Chapter_15_Deploying_to_Production/) | Flask server, request batching, ONNX, tracing, TorchScript, LibTorch (C++), quantization |

## About the Part 2 data
The real LUNA 2016 dataset is about 120 GB. The first Part 2 script you run generates a synthetic look-alike in `data/luna/` in a few seconds. It has 30 CT scans with lungs, vessels and nodules, the same `.mhd`/`.raw` and CSV formats, and the same heavy class imbalance. The whole project (data → classification → segmentation → end-to-end diagnosis → deployment) then runs in minutes. To use the real data, download it and set `LUNA_DIR` (see [Chapter 9's README](Chapter_09_Fighting_Cancer_Overview/README.md)).

## Folder layout

```
Deep_Learning_with_PyTorch/
├── README.md               <- you are here
├── requirements.txt
├── run_all.py              <- runs every script as a smoke test
├── common/                 <- shared code
│   ├── utils.py            <- device, seeding, output folders, enumerateWithEstimate
│   ├── cifar.py            <- real or synthetic CIFAR-10 / CIFAR-2 (Ch. 7-8)
│   ├── datasets_p1.py      <- wine, bike sharing, Pride and Prejudice (Ch. 4)
│   ├── luna_util.py        <- LUNA paths, .mhd reader, xyz <-> irc conversion
│   ├── luna_synthetic.py   <- the synthetic LUNA generator
│   ├── luna_dsets.py       <- final LUNA datasets (Ch. 10-14)
│   ├── luna_models.py      <- LunaModel, U-Net, augmentation (Ch. 11-13)
│   ├── luna_training.py    <- classification and segmentation training apps (Ch. 11-14)
│   └── luna_pretrained.py  <- loads the models from Ch. 12-14 (trains them if missing)
├── data/                   <- generated automatically on first use
└── Chapter_XX_.../
    ├── README.md           <- topics, book sections, how to run, changes from the book
    ├── 01_topic.py         <- one concept per file
    └── outputs/            <- images, plots and models written by the scripts
```

## How to study with this repo
1. Read a section of the book.
2. Open the matching `.py` file. The docstring names the section, and the comments explain each step.
3. Run it, then change something (learning rate, layer sizes, epochs, augmentation) and run it again.

Run everything at once:
```bash
python run_all.py          # or: python run_all.py 12 13   (only Chapters 12 and 13)
```

## License and credits

This is an unofficial study companion. It is not affiliated with, or endorsed by, the authors or Manning Publications. Please [buy the book](https://www.manning.com/books/deep-learning-with-pytorch) to study it; this repository contains none of its text or figures.

- **Original code** (synthetic datasets, helpers, PyTorch 2.x updates, demo scripts, READMEs): [MIT License](LICENSE), © 2026 Kumail Naqvi.
- **Code adapted from the book's listings** (for example `LunaDataset`, `LunaModel` and the training apps of Part 2): © 2020 Eli Stevens, Luca Antiga, Thomas Viehmann and Manning Publications, from the official repository [deep-learning-with-pytorch/dlwpt-code](https://github.com/deep-learning-with-pytorch/dlwpt-code). It is credited to the authors and is **not** covered by the MIT License.
- **CycleGAN generator** (Chapter 2): © 2017 Jun-Yan Zhu and Taesung Park, BSD license.
- **Datasets and pretrained weights** are not included; the scripts download them only on request, under their own terms.

See [NOTICE](NOTICE) for the details. If you are a rights holder and want something changed or removed, please open an issue.
