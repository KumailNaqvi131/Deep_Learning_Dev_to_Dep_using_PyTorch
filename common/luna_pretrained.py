"""Find the models trained in earlier chapters, or train quick ones if they are missing.

    Chapter 12 -> Chapter_12_*/outputs/cls_model.best.state   (nodule vs non-nodule)
    Chapter 13 -> Chapter_13_*/outputs/seg_model.best.state   (U-Net segmentation)
    Chapter 14 -> Chapter_14_*/outputs/mal_model.best.state   (benign vs malignant)

So Chapters 14 and 15 can be run on their own: the first run trains what is missing
(a few minutes on a GPU), later runs reuse the saved files.
"""

import torch

from .luna_models import LunaModel, build_segmentation_model
from .utils import chapter_outputs


def _train_if_missing(path, app_cls, argv):
    if not path.exists():
        print(f"[info] {path.name} not found -> training a quick one now "
              f"(run the chapter's training script for a better model)")
        app_cls(argv).main()
    return path


def cls_model_path():
    from .luna_training import ClassificationTrainingApp
    out = chapter_outputs(12)
    return _train_if_missing(out / "cls_model.best.state", ClassificationTrainingApp, [
        "--epochs", "2", "--balanced", "--augmented", "--epoch-size", "10000",
        "--out-dir", str(out), "--model-name", "cls_model", "--no-tensorboard"])


def seg_model_path():
    from .luna_training import SegmentationTrainingApp
    out = chapter_outputs(13)
    return _train_if_missing(out / "seg_model.best.state", SegmentationTrainingApp, [
        "--epochs", "3", "--augmented", "--out-dir", str(out), "--model-name", "seg_model",
        "--no-tensorboard"])


def mal_model_path(train=True):
    from .luna_training import ClassificationTrainingApp
    out = chapter_outputs(14)
    path = out / "mal_model.best.state"
    if path.exists() or not train:
        return path
    return _train_if_missing(path, ClassificationTrainingApp, [
        "--malignant", "--balanced", "--epochs", "3", "--epoch-size", "5000",
        "--finetune", str(cls_model_path()), "--finetune-depth", "2",
        "--out-dir", str(out), "--model-name", "mal_model", "--no-tensorboard"])


def load_state(model, path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state"])
    return model.to(device).eval()


def load_cls_model(device="cpu"):
    return load_state(LunaModel(), cls_model_path(), device)


def load_seg_model(device="cpu"):
    return load_state(build_segmentation_model(), seg_model_path(), device)


def load_mal_model(device="cpu", train=True):
    path = mal_model_path(train)
    return load_state(LunaModel(), path, device) if path.exists() else None
