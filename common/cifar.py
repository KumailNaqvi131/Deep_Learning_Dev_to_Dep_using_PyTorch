"""CIFAR-10 for Chapters 7 and 8: the real dataset, or an offline look-alike.

The real CIFAR-10 is a 170 MB download. To let every script run offline in seconds,
we also provide **SynthCIFAR10**: 32x32 RGB images of simple cartoon objects (planes,
birds, cars, ...) with random position, size, colour and noise. It has the same
classes, image size and interface as `torchvision.datasets.CIFAR10`:

    dataset[i]  ->  (PIL.Image 32x32 RGB, label int)

so the book's code works unchanged. Pass `real=True` (or `--cifar` on the command
line of the chapter scripts) to download and use the real thing instead.
"""

from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .utils import DATA_ROOT

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]

# Per-channel mean and std of the real CIFAR-10 training set (book section 7.1.4)
CIFAR10_MEAN = (0.4915, 0.4823, 0.4468)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

CIFAR_DIR = DATA_ROOT / "cifar-10"


# --------------------------------------------------------------------------
# Drawing helpers (pure NumPy: an image is a float array [32, 32, 3] in 0..1)
# --------------------------------------------------------------------------
_YY, _XX = np.mgrid[0:32, 0:32].astype(np.float32)


def _ellipse(img, cy, cx, ry, rx, color, angle=0.0):
    c, s = np.cos(angle), np.sin(angle)
    y, x = _YY - cy, _XX - cx
    yr, xr = c * y - s * x, s * y + c * x
    mask = (yr / max(ry, 0.5)) ** 2 + (xr / max(rx, 0.5)) ** 2 <= 1.0
    img[mask] = color


def _rect(img, y0, x0, y1, x1, color):
    mask = (_YY >= y0) & (_YY <= y1) & (_XX >= x0) & (_XX <= x1)
    img[mask] = color


def _jitter(rng, color, amount=0.2):
    return np.clip(np.array(color) + rng.uniform(-amount, amount, 3), 0, 1)


SCENE_COLORS = [(0.55, 0.7, 0.9), (0.35, 0.55, 0.3), (0.8, 0.75, 0.65), (0.5, 0.5, 0.5),
                (0.25, 0.25, 0.3), (0.2, 0.4, 0.65), (0.6, 0.5, 0.35)]


def _background(rng, top, bottom=None, horizon=None):
    """Background with a class-typical colour about half the time, any scene colour otherwise
    (so the classes can't be told apart by background alone), plus some clutter."""
    if rng.random() < 0.5:
        top = SCENE_COLORS[rng.integers(len(SCENE_COLORS))]
    img = np.empty((32, 32, 3), np.float32)
    img[:] = _jitter(rng, top)
    if bottom is not None or rng.random() < 0.3:
        if bottom is None or rng.random() < 0.5:
            bottom = SCENE_COLORS[rng.integers(len(SCENE_COLORS))]
        h = int(np.clip(horizon if horizon is not None else rng.integers(18, 26), 4, 30))
        img[h:] = _jitter(rng, bottom)
    for _ in range(rng.integers(0, 4)):                         # distracting blobs
        _ellipse(img, rng.uniform(0, 32), rng.uniform(0, 32), rng.uniform(1, 4),
                 rng.uniform(1, 4), rng.uniform(0, 1, 3))
    return img


def draw_cartoon(label, rng):
    """Draw one cartoon image of class `label`."""
    cy, cx = rng.uniform(9, 23), rng.uniform(9, 23)       # object position
    k = rng.uniform(0.65, 1.25)                             # object size
    if label == 0:    # airplane: fuselage + wings + tail on a sky background
        img = _background(rng, (0.55, 0.7, 0.9))
        body = _jitter(rng, [(0.75, 0.75, 0.78), (0.9, 0.9, 0.9), (0.3, 0.3, 0.35),
                             (0.8, 0.2, 0.2), (0.45, 0.3, 0.15)][rng.integers(5)])
        _ellipse(img, cy, cx, 2.0 * k, 10 * k, body)
        _ellipse(img, cy, cx, 9 * k, 2.2 * k, body, angle=0.35)
        _ellipse(img, cy - 3 * k, cx - 8 * k, 3 * k, 1.5 * k, body)
    elif label == 1:  # automobile: coloured body + roof + 2 wheels on a road
        img = _background(rng, (0.6, 0.65, 0.7), (0.35, 0.35, 0.35), horizon=cy + 6 * k)
        body = rng.uniform(0.1, 0.95, 3)
        _rect(img, cy - 3 * k, cx - 10 * k, cy + 4 * k, cx + 10 * k, body)
        _rect(img, cy - 8 * k, cx - 5 * k, cy - 3 * k, cx + 5 * k, body * 0.8)
        for dx in (-6, 6):
            _ellipse(img, cy + 5 * k, cx + dx * k, 3 * k, 3 * k, (0.05, 0.05, 0.05))
    elif label == 2:  # bird: brown body + head + orange beak, green/brown background
        img = _background(rng, (0.45, 0.6, 0.35))
        body = _jitter(rng, [(0.45, 0.3, 0.15), (0.15, 0.15, 0.15), (0.2, 0.3, 0.7),
                             (0.7, 0.2, 0.15), (0.7, 0.7, 0.72)][rng.integers(5)])
        _ellipse(img, cy, cx, 5 * k, 8 * k, body, angle=-0.3)
        _ellipse(img, cy - 6 * k, cx + 6 * k, 3.5 * k, 3.5 * k, body * 0.9)
        _rect(img, cy - 7 * k, cx + 9 * k, cy - 5 * k, cx + 12 * k, (0.95, 0.6, 0.1))
    elif label == 3:  # cat: round head + two pointy ears, indoor background
        img = _background(rng, (0.85, 0.78, 0.65))
        fur = _jitter(rng, (0.8, 0.5, 0.2), 0.2)
        _ellipse(img, cy, cx, 8 * k, 8 * k, fur)
        for dx in (-5, 5):
            _ellipse(img, cy - 8 * k, cx + dx * k, 4 * k, 2 * k, fur)
        for dx in (-3, 3):
            _ellipse(img, cy - 1, cx + dx * k, 1.2, 1.2, (0.1, 0.6, 0.1))
    elif label == 4:  # deer: body + 4 thin legs + neck, forest background
        img = _background(rng, (0.3, 0.45, 0.25))
        fur = _jitter(rng, (0.6, 0.4, 0.2))
        _ellipse(img, cy - 2, cx, 4 * k, 8 * k, fur)
        for dx in (-6, -3, 3, 6):
            _rect(img, cy, cx + dx * k, cy + 9 * k, cx + dx * k + 1, fur)
        _rect(img, cy - 11 * k, cx + 6 * k, cy - 2, cx + 8 * k, fur)
    elif label == 5:  # dog: body + head + floppy ears on grass
        img = _background(rng, (0.6, 0.75, 0.9), (0.3, 0.6, 0.25))
        fur = _jitter(rng, (0.55, 0.4, 0.25), 0.2)
        _ellipse(img, cy + 2, cx - 2, 5 * k, 8 * k, fur)
        _ellipse(img, cy - 4 * k, cx + 7 * k, 4 * k, 4 * k, fur)
        _ellipse(img, cy - 2 * k, cx + 4 * k, 4 * k, 1.5 * k, fur * 0.6)
    elif label == 6:  # frog: green blob with two big eyes
        img = _background(rng, (0.35, 0.3, 0.2))
        skin = _jitter(rng, (0.2, 0.7, 0.2))
        _ellipse(img, cy, cx, 6 * k, 9 * k, skin)
        for dx in (-5, 5):
            _ellipse(img, cy - 6 * k, cx + dx * k, 2.5 * k, 2.5 * k, skin)
            _ellipse(img, cy - 6 * k, cx + dx * k, 1.0, 1.0, (0, 0, 0))
    elif label == 7:  # horse: long dark body + neck + head + legs
        img = _background(rng, (0.6, 0.7, 0.85), (0.5, 0.6, 0.3))
        fur = _jitter(rng, (0.35, 0.2, 0.1))
        _ellipse(img, cy, cx - 2, 4 * k, 9 * k, fur)
        _ellipse(img, cy - 6 * k, cx + 7 * k, 6 * k, 2 * k, fur, angle=-0.5)
        for dx in (-8, 4):
            _rect(img, cy + 2, cx + dx * k, cy + 10 * k, cx + dx * k + 1.5, fur)
    elif label == 8:  # ship: hull + cabin on water
        img = _background(rng, (0.6, 0.75, 0.9), (0.1, 0.3, 0.6), horizon=cy + 3)
        hull = _jitter(rng, (0.3, 0.3, 0.35))
        _rect(img, cy, cx - 11 * k, cy + 4 * k, cx + 11 * k, hull)
        _rect(img, cy - 5 * k, cx - 4 * k, cy, cx + 4 * k, _jitter(rng, (0.9, 0.9, 0.9)))
    else:             # truck: big box + cabin + 3 wheels
        img = _background(rng, (0.6, 0.65, 0.7), (0.35, 0.35, 0.35), horizon=cy + 7 * k)
        box = rng.uniform(0.1, 0.95, 3)
        _rect(img, cy - 8 * k, cx - 11 * k, cy + 4 * k, cx + 5 * k, box)
        _rect(img, cy - 3 * k, cx + 5 * k, cy + 4 * k, cx + 11 * k, box * 0.7)
        for dx in (-8, -3, 8):
            _ellipse(img, cy + 5 * k, cx + dx * k, 2.5 * k, 2.5 * k, (0.05, 0.05, 0.05))
    img += rng.normal(0, 0.12, img.shape)                   # sensor noise
    if rng.random() < 0.5:
        img = img[:, ::-1]                                  # random left/right flip
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def make_synthetic_cifar(n_per_class: int, seed: int) -> tuple:
    """Return (images uint8 [N, 32, 32, 3], labels int64 [N]) with classes interleaved."""
    rng = np.random.default_rng(seed)
    labels = np.tile(np.arange(10), n_per_class)
    images = np.stack([draw_cartoon(int(lbl), rng) for lbl in labels])
    return images, labels.astype(np.int64)


class SynthCIFAR10(Dataset):
    """Drop-in stand-in for `torchvision.datasets.CIFAR10` (same __getitem__ output)."""

    classes = CLASS_NAMES

    def __init__(self, root=CIFAR_DIR, train=True, transform=None,
                 n_per_class=None):
        n_per_class = n_per_class or (1000 if train else 200)
        cache = Path(root) / f"synthetic_{'train' if train else 'val'}_{n_per_class}.npz"
        if cache.exists():
            arrays = np.load(cache)
            self.data, self.targets = arrays["data"], arrays["targets"]
        else:
            cache.parent.mkdir(parents=True, exist_ok=True)
            self.data, self.targets = make_synthetic_cifar(n_per_class, seed=0 if train else 1)
            np.savez_compressed(cache, data=self.data, targets=self.targets)
        self.targets = self.targets.tolist()
        self.transform = transform

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        img = Image.fromarray(self.data[index])
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[index]


def get_cifar10(train=True, transform=None, real=False):
    """CIFAR-10 train or validation split: synthetic by default, real if `real=True`."""
    if real:
        from torchvision import datasets
        return datasets.CIFAR10(str(CIFAR_DIR), train=train, download=True, transform=transform)
    return SynthCIFAR10(train=train, transform=transform)


def make_cifar2(cifar10_dataset):
    """Keep only airplanes (0) and birds (2), relabelled as 0 and 1 (book section 7.2.1)."""
    label_map = {0: 0, 2: 1}
    return [(img, label_map[label]) for img, label in cifar10_dataset if label in (0, 2)]


def get_cifar2(real=False, normalize=True):
    """(train, val) lists of (tensor[3,32,32], label) for airplanes vs birds."""
    from torchvision import transforms
    steps = [transforms.ToTensor()]
    if normalize:
        steps.append(transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD))
    tf = transforms.Compose(steps)
    return (make_cifar2(get_cifar10(True, tf, real)),
            make_cifar2(get_cifar10(False, tf, real)))
