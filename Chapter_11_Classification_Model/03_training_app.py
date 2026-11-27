"""
Chapter 11 — Training a classification model to detect suspected tumors
Topic 3: The training application: entry point, setup, training/validation loops,
         metrics and TensorBoard (book sections 11.1-11.3, 11.5-11.10)

This is the book's LunaTrainingApp: a command-line program (not a notebook), so it can
run for hours on a server. Its structure is the template for every training script:

    main()
      initModel / initOptimizer / initTrainDl / initValDl
      for each epoch:
          doTraining   -> computeBatchLoss for every batch, backward, step
          doValidation -> computeBatchLoss with no_grad
          logMetrics   -> per-class loss and accuracy, to the console and TensorBoard

The surprise at the end (section 11.8): ~99% "correct", yet the model may find almost
no nodules. Look at the per-class lines, not just the total. Chapter 12 fixes this.

Run:
    python 03_training_app.py                      # 2 epochs on the synthetic data
    python 03_training_app.py --epochs 5 --num-workers 4 my_comment
    tensorboard --logdir outputs/runs              # if tensorboard is installed
"""

import argparse
import datetime
import sys
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
from torch.optim import SGD
from torch.utils.data import DataLoader

from common import enumerateWithEstimate, get_logger, outputs_dir, try_summary_writer
from common.luna_dsets import LunaDataset

LunaModel = import_module("01_luna_model").LunaModel
OUT = outputs_dir(__file__)
log = get_logger(__name__)

# 11.6 Rows of the metrics tensor: one column per sample
METRICS_LABEL_NDX = 0
METRICS_PRED_NDX = 1
METRICS_LOSS_NDX = 2
METRICS_SIZE = 3


class LunaTrainingApp:
    # 11.2 The main entry point: parse the command line -----------------------------------------
    def __init__(self, sys_argv=None):
        if sys_argv is None:
            sys_argv = sys.argv[1:]
        parser = argparse.ArgumentParser()
        parser.add_argument("--num-workers", help="Number of worker processes for background data loading",
                            default=2, type=int)
        parser.add_argument("--batch-size", help="Batch size to use for training", default=32, type=int)
        parser.add_argument("--epochs", help="Number of epochs to train for", default=2, type=int)
        parser.add_argument("--tb-prefix", default="p2ch11",
                            help="Data prefix to use for Tensorboard run.")
        parser.add_argument("comment", help="Comment suffix for Tensorboard run.", nargs="?", default="dwlpt")
        self.cli_args = parser.parse_args(sys_argv)
        self.time_str = datetime.datetime.now().strftime("%Y-%m-%d_%H.%M.%S")
        self.trn_writer = None
        self.val_writer = None
        self.totalTrainingSamples_count = 0

        # 11.3 Pretraining setup and initialization
        self.use_cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.use_cuda else "cpu")
        self.model = self.initModel()
        self.optimizer = self.initOptimizer()

    # 11.3.1 Initializing the model and optimizer -----------------------------------------------------
    def initModel(self):
        model = LunaModel()
        if self.use_cuda:
            log.info(f"Using CUDA; {torch.cuda.device_count()} devices.")
            if torch.cuda.device_count() > 1:
                model = nn.DataParallel(model)       # split each batch across GPUs
            model = model.to(self.device)
        return model

    def initOptimizer(self):
        return SGD(self.model.parameters(), lr=0.001, momentum=0.99)

    # 11.3.2 Care and feeding of data loaders ---------------------------------------------------------
    def initTrainDl(self):
        train_ds = LunaDataset(val_stride=10, isValSet_bool=False)
        batch_size = self.cli_args.batch_size
        if self.use_cuda:
            batch_size *= max(torch.cuda.device_count(), 1)
        return DataLoader(train_ds, batch_size=batch_size, num_workers=self.cli_args.num_workers,
                          pin_memory=self.use_cuda, persistent_workers=self.cli_args.num_workers > 0)

    def initValDl(self):
        val_ds = LunaDataset(val_stride=10, isValSet_bool=True)
        batch_size = self.cli_args.batch_size
        if self.use_cuda:
            batch_size *= max(torch.cuda.device_count(), 1)
        return DataLoader(val_ds, batch_size=batch_size, num_workers=self.cli_args.num_workers,
                          pin_memory=self.use_cuda, persistent_workers=self.cli_args.num_workers > 0)

    def initTensorboardWriters(self):
        if self.trn_writer is None:
            log_dir = OUT / "runs" / self.cli_args.tb_prefix / self.time_str
            self.trn_writer = try_summary_writer(f"{log_dir}-trn_cls-{self.cli_args.comment}")
            self.val_writer = try_summary_writer(f"{log_dir}-val_cls-{self.cli_args.comment}")
            if self.trn_writer is None:
                log.info("tensorboard not installed: metrics only go to the console")
                self.trn_writer = self.val_writer = False

    # 11.5 Training and validating the model ------------------------------------------------------------
    def main(self):
        log.info(f"Starting {type(self).__name__}, {self.cli_args}")
        train_dl = self.initTrainDl()
        val_dl = self.initValDl()
        for epoch_ndx in range(1, self.cli_args.epochs + 1):
            log.info(f"Epoch {epoch_ndx} of {self.cli_args.epochs}, {len(train_dl)}/{len(val_dl)} "
                     f"batches of size {self.cli_args.batch_size}")
            trnMetrics_t = self.doTraining(epoch_ndx, train_dl)
            self.logMetrics(epoch_ndx, "trn", trnMetrics_t)
            valMetrics_t = self.doValidation(epoch_ndx, val_dl)
            self.logMetrics(epoch_ndx, "val", valMetrics_t)
        if self.trn_writer:
            self.trn_writer.close()
            self.val_writer.close()
        torch.save(self.model.state_dict(), OUT / "luna_model_ch11.pt")
        log.info(f"Saved model to {OUT / 'luna_model_ch11.pt'}")

    def doTraining(self, epoch_ndx, train_dl):
        self.model.train()
        trnMetrics_g = torch.zeros(METRICS_SIZE, len(train_dl.dataset), device=self.device)
        batch_iter = enumerateWithEstimate(train_dl, f"E{epoch_ndx} Training",
                                           start_ndx=train_dl.num_workers, log=log)
        for batch_ndx, batch_tup in batch_iter:
            self.optimizer.zero_grad()
            loss_var = self.computeBatchLoss(batch_ndx, batch_tup, train_dl.batch_size, trnMetrics_g)
            loss_var.backward()
            self.optimizer.step()
        self.totalTrainingSamples_count += len(train_dl.dataset)
        return trnMetrics_g.to("cpu")

    # 11.5.2 The validation loop is similar: no backward, no step, no graph
    def doValidation(self, epoch_ndx, val_dl):
        with torch.no_grad():
            self.model.eval()
            valMetrics_g = torch.zeros(METRICS_SIZE, len(val_dl.dataset), device=self.device)
            batch_iter = enumerateWithEstimate(val_dl, f"E{epoch_ndx} Validation",
                                               start_ndx=val_dl.num_workers, log=log)
            for batch_ndx, batch_tup in batch_iter:
                self.computeBatchLoss(batch_ndx, batch_tup, val_dl.batch_size, valMetrics_g)
        return valMetrics_g.to("cpu")

    # 11.5.1 The computeBatchLoss function --------------------------------------------------------------
    def computeBatchLoss(self, batch_ndx, batch_tup, batch_size, metrics_g):
        input_t, label_t, _index_t, _series_list, _center_list = batch_tup
        input_g = input_t.to(self.device, non_blocking=True)
        label_g = label_t.to(self.device, non_blocking=True)

        logits_g, probability_g = self.model(input_g)

        loss_func = nn.CrossEntropyLoss(reduction="none")      # one loss value PER SAMPLE
        loss_g = loss_func(logits_g, label_g[:, 1])            # label index: 1 = nodule

        # Record per-sample label, prediction and loss for the metrics
        start_ndx = batch_ndx * batch_size
        end_ndx = start_ndx + label_t.size(0)
        metrics_g[METRICS_LABEL_NDX, start_ndx:end_ndx] = label_g[:, 1].detach()
        metrics_g[METRICS_PRED_NDX, start_ndx:end_ndx] = probability_g[:, 1].detach()
        metrics_g[METRICS_LOSS_NDX, start_ndx:end_ndx] = loss_g.detach()

        return loss_g.mean()                                   # back to one number for backward()

    # 11.6.1 The logMetrics function ----------------------------------------------------------------
    def logMetrics(self, epoch_ndx, mode_str, metrics_t, classificationThreshold=0.5):
        self.initTensorboardWriters()
        negLabel_mask = metrics_t[METRICS_LABEL_NDX] <= classificationThreshold
        negPred_mask = metrics_t[METRICS_PRED_NDX] <= classificationThreshold
        posLabel_mask = ~negLabel_mask
        posPred_mask = ~negPred_mask

        neg_count = int(negLabel_mask.sum())
        pos_count = int(posLabel_mask.sum())
        neg_correct = int((negLabel_mask & negPred_mask).sum())
        pos_correct = int((posLabel_mask & posPred_mask).sum())

        metrics_dict = {
            "loss/all": metrics_t[METRICS_LOSS_NDX].mean().item(),
            "loss/neg": metrics_t[METRICS_LOSS_NDX, negLabel_mask].mean().item(),
            "loss/pos": metrics_t[METRICS_LOSS_NDX, posLabel_mask].mean().item(),
            "correct/all": (pos_correct + neg_correct) / metrics_t.shape[1] * 100,
            "correct/neg": neg_correct / max(neg_count, 1) * 100,
            "correct/pos": pos_correct / max(pos_count, 1) * 100,
        }
        log.info(f"E{epoch_ndx} {mode_str:8} {metrics_dict['loss/all']:.4f} loss, "
                 f"{metrics_dict['correct/all']:-5.1f}% correct")
        log.info(f"E{epoch_ndx} {mode_str + '_neg':8} {metrics_dict['loss/neg']:.4f} loss, "
                 f"{metrics_dict['correct/neg']:-5.1f}% correct ({neg_correct:} of {neg_count:})")
        log.info(f"E{epoch_ndx} {mode_str + '_pos':8} {metrics_dict['loss/pos']:.4f} loss, "
                 f"{metrics_dict['correct/pos']:-5.1f}% correct ({pos_correct:} of {pos_count:})")

        # 11.9.2 Adding TensorBoard support to the metrics logging function
        writer = getattr(self, mode_str + "_writer")
        if writer:
            for key, value in metrics_dict.items():
                writer.add_scalar(key, value, self.totalTrainingSamples_count)
            writer.add_pr_curve("pr", metrics_t[METRICS_LABEL_NDX], metrics_t[METRICS_PRED_NDX],
                                self.totalTrainingSamples_count)
            bins = [x / 50.0 for x in range(51)]
            if negLabel_mask.any():
                writer.add_histogram("is_neg", metrics_t[METRICS_PRED_NDX, negLabel_mask],
                                     self.totalTrainingSamples_count, bins=np.array(bins))
            if posLabel_mask.any():
                writer.add_histogram("is_pos", metrics_t[METRICS_PRED_NDX, posLabel_mask],
                                     self.totalTrainingSamples_count, bins=np.array(bins))


if __name__ == "__main__":
    LunaTrainingApp().main()
    print("\nLook at the val_pos line: with ~100 negatives per positive, 'correct/all' is high")
    print("even if few nodules are found. Chapter 12 adds better metrics and balanced data.")
