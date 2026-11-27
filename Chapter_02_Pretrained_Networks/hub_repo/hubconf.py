"""A minimal Torch Hub repository (book section 2.4).

Any GitHub repo (or local folder) with a `hubconf.py` at its root can publish models
through `torch.hub.load`. The file lists the pip packages it needs in `dependencies`
and defines one *entry point* function per model.
"""

dependencies = ["torch"]          # torch.hub checks these are importable

import torch
import torch.nn as nn


class TinyClassifier(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x):
        return self.fc(torch.flatten(self.features(x), 1))


def tiny_classifier(pretrained=False, num_classes=10, **kwargs):
    """Entry point: `torch.hub.load(repo, 'tiny_classifier', num_classes=...)`.

    A real repo would download weights here when pretrained=True, e.g. with
    torch.hub.load_state_dict_from_url(URL).
    """
    model = TinyClassifier(num_classes=num_classes)
    if pretrained:
        raise RuntimeError("This demo repo has no published weights")
    return model
