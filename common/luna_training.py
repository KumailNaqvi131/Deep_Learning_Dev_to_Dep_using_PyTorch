"""Part 2 training applications, in their final form (Chapters 11-14).

    ClassificationTrainingApp   nodule vs non-nodule (Ch. 11-12), benign vs malignant (Ch. 14)
    SegmentationTrainingApp     U-Net nodule segmentation (Ch. 13)

Both are command-line apps, like in the book:

    ClassificationTrainingApp(["--epochs", "3", "--balanced", "--augmented"]).main()

Chapter 11's `03_training_app.py` contains a simpler version of the classification app with
every line explained. This file adds the improvements from Chapters 12-14.
"""

import argparse
import datetime
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.optim import SGD, Adam
from torch.utils.data import DataLoader

from .luna_dsets import (Luna2dSegmentationDataset, LunaDataset, MalignantLunaDataset,
                         TrainingLuna2dSegmentationDataset)
from .luna_models import LunaModel, SegmentationAugmentation, build_segmentation_model
from .utils import enumerateWithEstimate, get_logger, set_seed, try_summary_writer

log = get_logger(__name__)

# Rows of the per-sample metrics tensor
METRICS_LABEL_NDX = 0
METRICS_PRED_NDX = 1        # predicted probability of the positive class
METRICS_LOSS_NDX = 2
METRICS_SIZE = 3


def _worker_init(_worker_id):
    # Each loader process works on one sample at a time; letting every process also start
    # many math threads (for augmentation) just makes them fight over the CPU cores.
    torch.set_num_threads(1)


def make_loader(dataset, batch_size, num_workers, use_cuda, shuffle=False):
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=shuffle,
                      pin_memory=use_cuda, persistent_workers=num_workers > 0,
                      worker_init_fn=_worker_init)


def roc_auc(pred_t, label_t):
    """Area under the ROC curve, computed like book listing 14.11 (trapezoids)."""
    pos, neg = pred_t[label_t], pred_t[~label_t]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), None, None
    threshold = torch.linspace(1, 0, steps=101)
    tpr = (pos[None, :] >= threshold[:, None]).sum(1).float() / len(pos)
    fpr = (neg[None, :] >= threshold[:, None]).sum(1).float() / len(neg)
    auc = ((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2).sum().item()
    return auc, fpr, tpr


class _BaseApp:
    """Shared plumbing: device, TensorBoard writers, checkpoint saving."""

    def init_common(self):
        self.time_str = datetime.datetime.now().strftime("%Y-%m-%d_%H.%M.%S")
        self.use_cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.use_cuda else "cpu")
        self.out_dir = Path(self.cli_args.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.trn_writer = self.val_writer = None
        self.totalTrainingSamples_count = 0
        self.history = []

    def initTensorboardWriters(self):
        if self.trn_writer is None and not self.cli_args.no_tensorboard:
            log_dir = self.out_dir / "runs" / self.cli_args.tb_prefix / self.time_str
            self.trn_writer = try_summary_writer(str(log_dir) + "-trn-" + self.cli_args.comment)
            self.val_writer = try_summary_writer(str(log_dir) + "-val-" + self.cli_args.comment)
            if self.trn_writer is None:
                log.info("tensorboard not installed -> metrics are only printed")
                self.cli_args.no_tensorboard = True

    def saveModel(self, epoch_ndx, isBest=False):
        model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        state = {
            "sys_argv": sys.argv,
            "time": str(datetime.datetime.now()),
            "model_name": type(model).__name__,
            "model_state": model.state_dict(),
            "optimizer_name": type(self.optimizer).__name__,
            "optimizer_state": self.optimizer.state_dict(),
            "epoch": epoch_ndx,
            "totalTrainingSamples_count": self.totalTrainingSamples_count,
        }
        file_path = self.out_dir / f"{self.cli_args.model_name}.state"
        torch.save(state, file_path)
        log.info(f"Saved model params to {file_path}")
        if isBest:
            best_path = self.out_dir / f"{self.cli_args.model_name}.best.state"
            shutil.copyfile(file_path, best_path)
            log.info(f"Saved model params to {best_path}")


def _common_args(parser, defaults):
    parser.add_argument("--num-workers", type=int, default=4,
                        help="Number of worker processes for background data loading")
    parser.add_argument("--batch-size", type=int, default=defaults["batch_size"])
    parser.add_argument("--epochs", type=int, default=defaults["epochs"])
    parser.add_argument("--epoch-size", type=int, default=defaults["epoch_size"],
                        help="Samples per epoch when sampling is balanced/random")
    parser.add_argument("--val-stride", type=int, default=10,
                        help="Every N-th CT scan goes to the validation set")
    parser.add_argument("--augmented", action="store_true", default=False)
    parser.add_argument("--augment-flip", action="store_true", default=False)
    parser.add_argument("--augment-offset", action="store_true", default=False)
    parser.add_argument("--augment-scale", action="store_true", default=False)
    parser.add_argument("--augment-rotate", action="store_true", default=False)
    parser.add_argument("--augment-noise", action="store_true", default=False)
    parser.add_argument("--out-dir", default=defaults["out_dir"])
    parser.add_argument("--model-name", default=defaults["model_name"])
    parser.add_argument("--tb-prefix", default=defaults["tb_prefix"])
    parser.add_argument("--no-tensorboard", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("comment", nargs="?", default=defaults["comment"])


def _augmentation_dict(args, noise):
    aug = {}
    if args.augmented or args.augment_flip:
        aug["flip"] = True
    if args.augmented or args.augment_offset:
        aug["offset"] = 0.1
    if args.augmented or args.augment_scale:
        aug["scale"] = 0.2
    if args.augmented or args.augment_rotate:
        aug["rotate"] = True
    if args.augmented or args.augment_noise:
        aug["noise"] = noise
    return aug


# ===========================================================================
# Classification
# ===========================================================================
class ClassificationTrainingApp(_BaseApp):
    def __init__(self, sys_argv=None):
        parser = argparse.ArgumentParser(description="Train the LUNA nodule classifier")
        _common_args(parser, dict(batch_size=32, epochs=3, epoch_size=20000, out_dir="outputs",
                                  model_name="cls_model", tb_prefix="cls", comment="luna"))
        parser.add_argument("--balanced", action="store_true", default=False,
                            help="Balance the training data to half positive, half negative")
        parser.add_argument("--malignant", action="store_true", default=False,
                            help="Train benign vs malignant instead of nodule vs non-nodule")
        parser.add_argument("--finetune", default="",
                            help="Start from this classifier checkpoint (Chapter 14 fine-tuning)")
        parser.add_argument("--finetune-depth", type=int, default=1,
                            help="Number of blocks (counted from the head) to train when fine-tuning")
        self.cli_args = parser.parse_args(sys_argv if sys_argv is not None else sys.argv[1:])
        set_seed(self.cli_args.seed)
        self.init_common()
        self.augmentation_dict = _augmentation_dict(self.cli_args, noise=25.0)
        self.model = self.initModel()
        self.optimizer = self.initOptimizer()

    def initModel(self):
        model = LunaModel()
        if self.cli_args.finetune:
            d = torch.load(self.cli_args.finetune, map_location="cpu", weights_only=False)
            model_blocks = [n for n, subm in model.named_children()
                            if len(list(subm.parameters())) > 0]
            finetune_blocks = model_blocks[-self.cli_args.finetune_depth:]
            log.info(f"Fine-tuning from {self.cli_args.finetune}: training {finetune_blocks}, "
                     f"replacing {model_blocks[-1]}")
            # copy everything except the head, which is re-initialised for the new task
            model.load_state_dict({k: v for k, v in d["model_state"].items()
                                   if k.split(".")[0] != model_blocks[-1]}, strict=False)
            for n, p in model.named_parameters():
                if n.split(".")[0] not in finetune_blocks:
                    p.requires_grad_(False)
        if self.use_cuda:
            log.info(f"Using CUDA; {torch.cuda.device_count()} devices.")
            if torch.cuda.device_count() > 1:
                model = nn.DataParallel(model)
            model = model.to(self.device)
        return model

    def initOptimizer(self):
        lr = 0.003 if self.cli_args.finetune else 0.001
        return SGD([p for p in self.model.parameters() if p.requires_grad],
                   lr=lr, momentum=0.99, weight_decay=1e-4 if self.cli_args.malignant else 0)

    def initTrainDl(self):
        ds_cls = MalignantLunaDataset if self.cli_args.malignant else LunaDataset
        train_ds = ds_cls(val_stride=self.cli_args.val_stride, isValSet_bool=False,
                          ratio_int=int(self.cli_args.balanced),
                          augmentation_dict=self.augmentation_dict,
                          epoch_size=self.cli_args.epoch_size)
        return make_loader(train_ds, self.cli_args.batch_size, self.cli_args.num_workers, self.use_cuda)

    def initValDl(self):
        ds_cls = MalignantLunaDataset if self.cli_args.malignant else LunaDataset
        val_ds = ds_cls(val_stride=self.cli_args.val_stride, isValSet_bool=True)
        return make_loader(val_ds, self.cli_args.batch_size, self.cli_args.num_workers, self.use_cuda)

    def main(self):
        log.info(f"Starting {type(self).__name__}, {self.cli_args}")
        train_dl, val_dl = self.initTrainDl(), self.initValDl()
        best_score = -1.0
        for epoch_ndx in range(1, self.cli_args.epochs + 1):
            log.info(f"Epoch {epoch_ndx} of {self.cli_args.epochs}, {len(train_dl)}/{len(val_dl)} "
                     f"batches of size {self.cli_args.batch_size}")
            trnMetrics_t = self.doTraining(epoch_ndx, train_dl)
            self.logMetrics(epoch_ndx, "trn", trnMetrics_t)
            valMetrics_t = self.doValidation(epoch_ndx, val_dl)
            metrics = self.logMetrics(epoch_ndx, "val", valMetrics_t)
            self.history.append(metrics)
            score = metrics["auc"] if self.cli_args.malignant else metrics["pr/f1_score"]
            if np.isnan(score):
                score = 0.0
            if score >= best_score:
                best_score = score
            self.saveModel(epoch_ndx, isBest=score == best_score)
        for writer in (self.trn_writer, self.val_writer):
            if writer is not None:
                writer.close()
        return self.history

    def doTraining(self, epoch_ndx, train_dl):
        self.model.train()
        train_dl.dataset.shuffleSamples()
        trnMetrics_g = torch.zeros(METRICS_SIZE, len(train_dl.dataset), device=self.device)
        for batch_ndx, batch_tup in enumerateWithEstimate(
                train_dl, f"E{epoch_ndx} Training", start_ndx=train_dl.num_workers, log=log):
            self.optimizer.zero_grad()
            loss_var = self.computeBatchLoss(batch_ndx, batch_tup, train_dl.batch_size, trnMetrics_g)
            loss_var.backward()
            self.optimizer.step()
        self.totalTrainingSamples_count += len(train_dl.dataset)
        return trnMetrics_g.to("cpu")

    def doValidation(self, epoch_ndx, val_dl):
        with torch.no_grad():
            self.model.eval()
            valMetrics_g = torch.zeros(METRICS_SIZE, len(val_dl.dataset), device=self.device)
            for batch_ndx, batch_tup in enumerateWithEstimate(
                    val_dl, f"E{epoch_ndx} Validation", start_ndx=val_dl.num_workers, log=log):
                self.computeBatchLoss(batch_ndx, batch_tup, val_dl.batch_size, valMetrics_g)
        return valMetrics_g.to("cpu")

    def computeBatchLoss(self, batch_ndx, batch_tup, batch_size, metrics_g):
        input_t, label_t, index_t, _series_list, _center_list = batch_tup
        input_g = input_t.to(self.device, non_blocking=True)
        label_g = label_t.to(self.device, non_blocking=True)
        index_g = index_t.to(self.device, non_blocking=True)

        logits_g, probability_g = self.model(input_g)
        loss_g = nn.functional.cross_entropy(logits_g, index_g, reduction="none")  # per sample

        start_ndx = batch_ndx * batch_size
        end_ndx = start_ndx + label_t.size(0)
        metrics_g[METRICS_LABEL_NDX, start_ndx:end_ndx] = index_g.detach()
        metrics_g[METRICS_PRED_NDX, start_ndx:end_ndx] = probability_g[:, 1].detach()
        metrics_g[METRICS_LOSS_NDX, start_ndx:end_ndx] = loss_g.detach()
        return loss_g.mean()

    def logMetrics(self, epoch_ndx, mode_str, metrics_t, classificationThreshold=0.5):
        self.initTensorboardWriters()
        negLabel_mask = metrics_t[METRICS_LABEL_NDX] <= classificationThreshold
        negPred_mask = metrics_t[METRICS_PRED_NDX] <= classificationThreshold
        posLabel_mask, posPred_mask = ~negLabel_mask, ~negPred_mask

        neg_count, pos_count = int(negLabel_mask.sum()), int(posLabel_mask.sum())
        trueNeg_count = neg_correct = int((negLabel_mask & negPred_mask).sum())
        truePos_count = pos_correct = int((posLabel_mask & posPred_mask).sum())
        falsePos_count = neg_count - neg_correct
        falseNeg_count = pos_count - pos_correct

        m = {}
        m["loss/all"] = metrics_t[METRICS_LOSS_NDX].mean().item()
        m["loss/neg"] = metrics_t[METRICS_LOSS_NDX, negLabel_mask].mean().item()
        m["loss/pos"] = metrics_t[METRICS_LOSS_NDX, posLabel_mask].mean().item()
        m["correct/all"] = (pos_correct + neg_correct) / max(metrics_t.shape[1], 1) * 100
        m["correct/neg"] = neg_correct / max(neg_count, 1) * 100
        m["correct/pos"] = pos_correct / max(pos_count, 1) * 100
        precision = m["pr/precision"] = truePos_count / max(truePos_count + falsePos_count, 1)
        recall = m["pr/recall"] = truePos_count / max(truePos_count + falseNeg_count, 1)
        m["pr/f1_score"] = 2 * (precision * recall) / (precision + recall) if precision + recall else 0.0
        m["auc"], fpr, tpr = roc_auc(metrics_t[METRICS_PRED_NDX], posLabel_mask)
        m["epoch"] = epoch_ndx

        neg_name, pos_name = ("ben", "mal") if self.cli_args.malignant else ("neg", "pos")
        log.info(f"E{epoch_ndx} {mode_str:8} {m['loss/all']:.4f} loss, {m['correct/all']:-5.1f}% correct, "
                 f"{precision:.4f} precision, {recall:.4f} recall, {m['pr/f1_score']:.4f} f1 score, "
                 f"{m['auc']:.4f} auc")
        log.info(f"E{epoch_ndx} {mode_str + '_' + neg_name:8} {m['loss/neg']:.4f} loss, "
                 f"{m['correct/neg']:-5.1f}% correct ({neg_correct} of {neg_count})")
        log.info(f"E{epoch_ndx} {mode_str + '_' + pos_name:8} {m['loss/pos']:.4f} loss, "
                 f"{m['correct/pos']:-5.1f}% correct ({pos_correct} of {pos_count})")

        writer = getattr(self, mode_str + "_writer")
        if writer is not None:
            for key, value in m.items():
                if key != "epoch" and not np.isnan(value):
                    writer.add_scalar(key, value, self.totalTrainingSamples_count)
            writer.add_pr_curve("pr", metrics_t[METRICS_LABEL_NDX], metrics_t[METRICS_PRED_NDX],
                                self.totalTrainingSamples_count)
            for name, mask in (("neg", negLabel_mask), ("pos", posLabel_mask)):
                if mask.any():
                    writer.add_histogram(f"is_{name}", metrics_t[METRICS_PRED_NDX, mask],
                                         self.totalTrainingSamples_count, bins=np.linspace(0, 1, 51))
        return m


# ===========================================================================
# Segmentation
# ===========================================================================
SEG_LOSS_NDX, METRICS_TP_NDX, METRICS_FN_NDX, METRICS_FP_NDX = 0, 1, 2, 3
SEG_METRICS_SIZE = 4   # loss, tp, fn, fp


def diceLoss(prediction_g, label_g, epsilon=1):
    """1 - Dice coefficient, per sample (book listing 13.24).

    Dice = 2 * |prediction AND label| / (|prediction| + |label|), with soft (0..1) predictions.
    """
    diceLabel_g = label_g.sum(dim=[1, 2, 3])
    dicePrediction_g = prediction_g.sum(dim=[1, 2, 3])
    diceCorrect_g = (prediction_g * label_g).sum(dim=[1, 2, 3])
    diceRatio_g = (2 * diceCorrect_g + epsilon) / (dicePrediction_g + diceLabel_g + epsilon)
    return 1 - diceRatio_g


def overlay_image(ct_slice, prediction_a, label_a):
    """RGB image: CT in grey, true positives green, false positives red, false negatives orange."""
    image_a = np.repeat((ct_slice / 2000 + 0.5)[..., None], 3, axis=2).astype(np.float32)
    prediction_a, label_a = prediction_a.astype(bool), label_a.astype(bool)
    image_a[..., 0] += prediction_a & ~label_a              # false positive: red
    image_a[..., 0] += ~prediction_a & label_a              # false negative: orange
    image_a[..., 1] += (~prediction_a & label_a) * 0.5
    image_a[..., 1] += prediction_a & label_a               # true positive: green
    image_a *= 0.5
    return (image_a.clip(0, 1) * 255).astype(np.uint8)


class SegmentationTrainingApp(_BaseApp):
    def __init__(self, sys_argv=None):
        parser = argparse.ArgumentParser(description="Train the LUNA nodule segmentation U-Net")
        _common_args(parser, dict(batch_size=16, epochs=5, epoch_size=8000, out_dir="outputs",
                                  model_name="seg_model", tb_prefix="seg", comment="none"))
        parser.add_argument("--lr", type=float, default=1e-3)
        self.cli_args = parser.parse_args(sys_argv if sys_argv is not None else sys.argv[1:])
        set_seed(self.cli_args.seed)
        self.init_common()
        aug = _augmentation_dict(self.cli_args, noise=25.0)
        self.augmentation_model = SegmentationAugmentation(**aug).to(self.device)
        self.model = build_segmentation_model().to(self.device)
        self.optimizer = Adam(self.model.parameters(), lr=self.cli_args.lr)

    def main(self):
        log.info(f"Starting {type(self).__name__}, {self.cli_args}")
        train_ds = TrainingLuna2dSegmentationDataset(
            val_stride=self.cli_args.val_stride, isValSet_bool=False, contextSlices_count=3,
            epoch_size=self.cli_args.epoch_size)
        val_ds = Luna2dSegmentationDataset(val_stride=self.cli_args.val_stride,
                                           isValSet_bool=True, contextSlices_count=3)
        train_dl = make_loader(train_ds, self.cli_args.batch_size, self.cli_args.num_workers, self.use_cuda)
        val_dl = make_loader(val_ds, self.cli_args.batch_size, self.cli_args.num_workers, self.use_cuda)

        best_score = -1.0
        for epoch_ndx in range(1, self.cli_args.epochs + 1):
            log.info(f"Epoch {epoch_ndx} of {self.cli_args.epochs}, {len(train_dl)}/{len(val_dl)} batches")
            trnMetrics_t = self.doTraining(epoch_ndx, train_dl)
            self.logMetrics(epoch_ndx, "trn", trnMetrics_t)
            valMetrics_t = self.doValidation(epoch_ndx, val_dl)
            metrics = self.logMetrics(epoch_ndx, "val", valMetrics_t)
            self.history.append(metrics)
            score = metrics["pr/recall"]          # the book picks the model with the best recall
            best_score = max(score, best_score)
            self.saveModel(epoch_ndx, isBest=score == best_score)
            self.logImages(epoch_ndx, val_dl)
        return self.history

    def doTraining(self, epoch_ndx, train_dl):
        trnMetrics_g = torch.zeros(SEG_METRICS_SIZE, len(train_dl.dataset), device=self.device)
        self.model.train()
        train_dl.dataset.shuffleSamples()
        for batch_ndx, batch_tup in enumerateWithEstimate(
                train_dl, f"E{epoch_ndx} Training", start_ndx=train_dl.num_workers, log=log):
            self.optimizer.zero_grad()
            loss_var = self.computeBatchLoss(batch_ndx, batch_tup, train_dl.batch_size, trnMetrics_g)
            loss_var.backward()
            self.optimizer.step()
        self.totalTrainingSamples_count += trnMetrics_g.size(1)
        return trnMetrics_g.to("cpu")

    def doValidation(self, epoch_ndx, val_dl):
        with torch.no_grad():
            valMetrics_g = torch.zeros(SEG_METRICS_SIZE, len(val_dl.dataset), device=self.device)
            self.model.eval()
            for batch_ndx, batch_tup in enumerateWithEstimate(
                    val_dl, f"E{epoch_ndx} Validation", start_ndx=val_dl.num_workers, log=log):
                self.computeBatchLoss(batch_ndx, batch_tup, val_dl.batch_size, valMetrics_g)
        return valMetrics_g.to("cpu")

    def computeBatchLoss(self, batch_ndx, batch_tup, batch_size, metrics_g, classificationThreshold=0.5):
        input_t, label_t, _series_list, _slice_ndx_list = batch_tup
        input_g = input_t.to(self.device, non_blocking=True)
        label_g = label_t.to(self.device, non_blocking=True)

        if self.model.training and self.augmentation_model is not None:
            input_g, label_g = self.augmentation_model(input_g, label_g)

        prediction_g = self.model(input_g)
        diceLoss_g = diceLoss(prediction_g, label_g)
        # Dice of the prediction *restricted to the nodule pixels* = how many nodule pixels
        # we found. Weighting it 8x makes false negatives much more costly than false positives.
        fnLoss_g = diceLoss(prediction_g * label_g, label_g)

        start_ndx = batch_ndx * batch_size
        end_ndx = start_ndx + input_t.size(0)
        with torch.no_grad():
            predictionBool_g = (prediction_g[:, 0:1] > classificationThreshold).to(torch.float32)
            label_f = label_g.to(torch.float32)
            tp = (predictionBool_g * label_f).sum(dim=[1, 2, 3])
            fn = ((1 - predictionBool_g) * label_f).sum(dim=[1, 2, 3])
            fp = (predictionBool_g * (1 - label_f)).sum(dim=[1, 2, 3])
            metrics_g[SEG_LOSS_NDX, start_ndx:end_ndx] = diceLoss_g
            metrics_g[METRICS_TP_NDX, start_ndx:end_ndx] = tp
            metrics_g[METRICS_FN_NDX, start_ndx:end_ndx] = fn
            metrics_g[METRICS_FP_NDX, start_ndx:end_ndx] = fp
        return diceLoss_g.mean() + fnLoss_g.mean() * 8

    def logMetrics(self, epoch_ndx, mode_str, metrics_t):
        self.initTensorboardWriters()
        sum_a = metrics_t.sum(dim=1).numpy()
        allLabel_count = max(sum_a[METRICS_TP_NDX] + sum_a[METRICS_FN_NDX], 1)
        m = {"epoch": epoch_ndx}
        m["loss/all"] = metrics_t[SEG_LOSS_NDX].mean().item()
        m["percent_all/tp"] = sum_a[METRICS_TP_NDX] / allLabel_count * 100
        m["percent_all/fn"] = sum_a[METRICS_FN_NDX] / allLabel_count * 100
        m["percent_all/fp"] = sum_a[METRICS_FP_NDX] / allLabel_count * 100   # can exceed 100%
        precision = m["pr/precision"] = sum_a[METRICS_TP_NDX] / max(
            sum_a[METRICS_TP_NDX] + sum_a[METRICS_FP_NDX], 1)
        recall = m["pr/recall"] = sum_a[METRICS_TP_NDX] / allLabel_count
        m["pr/f1_score"] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        log.info(f"E{epoch_ndx} {mode_str:8} {m['loss/all']:.4f} loss, {precision:.4f} precision, "
                 f"{recall:.4f} recall, {m['pr/f1_score']:.4f} f1 score")
        log.info(f"E{epoch_ndx} {mode_str + '_all':8} {m['percent_all/tp']:-5.1f}% tp, "
                 f"{m['percent_all/fn']:-5.1f}% fn, {m['percent_all/fp']:-9.1f}% fp")
        writer = getattr(self, mode_str + "_writer")
        if writer is not None:
            for key, value in m.items():
                if key != "epoch":
                    writer.add_scalar("seg_" + key, value, self.totalTrainingSamples_count)
        return m

    def logImages(self, epoch_ndx, val_dl, n_images=6):
        """Save a strip of validation slices with predictions coloured in (PNG + TensorBoard)."""
        self.model.eval()
        ds = val_dl.dataset
        tiles = []
        with torch.no_grad():
            for ndx in np.linspace(0, len(ds) - 1, n_images).astype(int):
                ct_t, label_t, _uid, _slice = ds[int(ndx)]
                pred = self.model(ct_t.unsqueeze(0).to(self.device))[0, 0].cpu().numpy() > 0.5
                tiles.append(overlay_image(ct_t[ds.contextSlices_count].numpy(), pred,
                                           label_t[0].numpy()))
        strip = np.concatenate(tiles, axis=1)
        path = self.out_dir / f"{self.cli_args.model_name}_val_epoch{epoch_ndx}.png"
        Image.fromarray(strip).save(path)
        log.info(f"Saved validation images to {path}")
        if self.val_writer is not None:
            self.val_writer.add_image("val/prediction", strip, self.totalTrainingSamples_count,
                                      dataformats="HWC")
