#!/usr/bin/env python3
"""Run 1 sanity check: fcn_wang CNN on the PTB-XL superclasses (Strodthoff et al. 2021).

Purpose : trains the fcn_wang CNN on folds 1 to 8 and logs validation loss and macro AUROC
          on fold 9 after each epoch. After the full run (all config.EPOCHS epochs) the
          epoch-50 model is saved, and fold 10 (test) is evaluated once.
Inputs  : data/cleaned/run1_sanity_check.csv; 100 Hz WFDB records under data/raw
          (path in filename_lr). Every setting comes from scripts/config.py.
Outputs : smoke run (--epochs below config.EPOCHS): console and config.SMOKE_TEST_LOG only.
          Full run (--epochs = config.EPOCHS): console, config.TRAINING_LOG_CSV,
          config.MODEL_FINAL_PT, config.FOLD10_PREDICTIONS_CSV, config.RUN1_RESULTS_TXT.
Usage   : python scripts/02_run1_cnn.py --epochs 1          (smoke test)
          python scripts/02_run1_cnn.py                     (full run, once)
"""
import argparse
import datetime
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import wfdb
from sklearn.metrics import roc_auc_score

import config as cfg  # all settings; this script defines none of its own

CHUNK_RECORDS = 1000   # records per block when computing scaler statistics (limits memory)
EVAL_RECORDS = 256     # records per block when evaluating (limits memory)

LOG_LINES = []


class CnnError(Exception):
    pass


def fail(msg):
    raise CnnError(msg)


def log(msg=""):
    # Print and keep a copy for the log file.
    print(msg)
    LOG_LINES.append(msg)


# ---------------------------------------------------------------- data
def load_cohort():
    # Run 1 cohort (data/cleaned/run1_sanity_check.csv), with the columns the CNN needs.
    path = cfg.OUTPUT_DIR / "run1_sanity_check.csv"
    if not path.exists():
        fail(f"Cohort file missing: {path}")
    df = pd.read_csv(path, dtype={cfg.FILENAME_COLUMN: str})
    required = [cfg.ID_COLUMN, cfg.FOLD_COLUMN, cfg.FILENAME_COLUMN] + cfg.OUTCOMES
    missing = [c for c in required if c not in df.columns]
    if missing:
        fail(f"Cohort file lacks columns: {missing}")
    return df


def load_signals(frame, label):
    # Read each record (12 leads, 100 Hz) into one float32 array of shape (records, leads, samples).
    n = len(frame)
    X = None
    length = None
    for k, (_, row) in enumerate(frame.iterrows()):
        path = str(cfg.PTBXL_DIR / row[cfg.FILENAME_COLUMN])
        try:
            rec = wfdb.rdrecord(path)
        except Exception as e:  # missing or unreadable record
            fail(f"{label}: cannot read record {row[cfg.FILENAME_COLUMN]}: {e}")
        if rec.fs != cfg.CNN_SAMPLING_RATE_HZ:
            fail(f"{label}: {row[cfg.FILENAME_COLUMN]} has fs {rec.fs}, expected {cfg.CNN_SAMPLING_RATE_HZ}")
        if rec.n_sig != cfg.CNN_LEADS:
            fail(f"{label}: {row[cfg.FILENAME_COLUMN]} has {rec.n_sig} leads, expected {cfg.CNN_LEADS}")
        if length is None:
            length = rec.sig_len  # samples per record, taken from the first record
            X = np.empty((n, cfg.CNN_LEADS, length), dtype=np.float32)
        if rec.sig_len != length:
            fail(f"{label}: {row[cfg.FILENAME_COLUMN]} has {rec.sig_len} samples, expected {length}")
        X[k] = rec.p_signal.T.astype(np.float32)
        if (k + 1) % 2000 == 0:
            log(f"    {label}: read {k + 1} of {n} records")
    if length < cfg.WINDOW_SAMPLES:
        fail(f"Records have {length} samples, shorter than the window of {cfg.WINDOW_SAMPLES}")
    return X


def fit_scaler(X):
    # One mean and one SD over all values, flattened (utils.py l.316). SD is population SD (ddof 0).
    total, count = 0.0, 0
    for b in range(0, X.shape[0], CHUNK_RECORDS):
        block = X[b:b + CHUNK_RECORDS]
        total += float(block.sum(dtype=np.float64))
        count += block.size
    mean = total / count
    sq = 0.0
    for b in range(0, X.shape[0], CHUNK_RECORDS):
        d = X[b:b + CHUNK_RECORDS].astype(np.float64) - mean
        sq += float(np.square(d).sum())
    std = math.sqrt(sq / count)
    return mean, std


def apply_scaler(X, mean, std):
    # Same mean and SD for every fold (utils.py l.316).
    for b in range(0, X.shape[0], CHUNK_RECORDS):
        X[b:b + CHUNK_RECORDS] = (X[b:b + CHUNK_RECORDS] - mean) / std


# ---------------------------------------------------------------- model
class FcnWang(nn.Module):
    # fcn_wang: conv blocks (basic_conv1d.py l.155), concat-pooling head (create_head1d l.88).

    def __init__(self, n_in, n_out):
        super().__init__()
        # Weight initialisation: PyTorch defaults. The authors re-initialise with Kaiming-normal weights
        # and zero biases (basic_conv1d.py l.73, weight_init); not replicated. Run 1 passed with PyTorch defaults.
        blocks = []
        ch = n_in
        for filters, kernel in zip(cfg.CONV_FILTERS, cfg.CONV_KERNELS):
            pad = (kernel - 1) // 2  # padding rule (basic_conv1d.py l.13, _conv1d)
            blocks += [
                nn.Conv1d(ch, filters, kernel, stride=cfg.CONV_STRIDE, padding=pad, bias=cfg.CONV_BIAS),
                nn.BatchNorm1d(filters),
                nn.ReLU(),
            ]
            ch = filters
        self.features = nn.Sequential(*blocks)
        pooled = 2 * ch  # concat of average and max pooling
        d1, d2 = cfg.HEAD_DROPOUTS
        self.head = nn.Sequential(
            nn.BatchNorm1d(pooled),
            nn.Dropout(d1),
            nn.Linear(pooled, cfg.HEAD_HIDDEN),
            nn.ReLU(),
            nn.BatchNorm1d(cfg.HEAD_HIDDEN),
            nn.Dropout(d2),
            nn.Linear(cfg.HEAD_HIDDEN, n_out),
        )

    def forward(self, x):
        h = self.features(x)
        pooled = torch.cat([F.adaptive_avg_pool1d(h, 1), F.adaptive_max_pool1d(h, 1)], dim=1).flatten(1)
        return self.head(pooled)  # raw logits; sigmoid is applied in the loss and in evaluation


# ---------------------------------------------------------------- training and evaluation
def train_one_epoch(model, opt, sched, X, Y, rng, length):
    # One random crop per record per epoch (chunkify_train False, fastai_model.py l.160).
    model.train()
    n = X.shape[0]
    perm = rng.permutation(n)
    starts = rng.integers(0, length - cfg.WINDOW_SAMPLES + 1, size=n)
    loss_sum, elems = 0.0, 0
    for b in range(0, n, cfg.BATCH_SIZE):
        idx = perm[b:b + cfg.BATCH_SIZE]
        if len(idx) == 1:
            fail("Last batch has one record; BatchNorm cannot train on it. Change the batch size.")
        xb = np.stack([X[i, :, s:s + cfg.WINDOW_SAMPLES] for i, s in zip(idx, starts[idx])])
        xb = torch.from_numpy(xb)
        yb = torch.from_numpy(Y[idx])
        logits = model(xb)
        loss = F.binary_cross_entropy_with_logits(logits, yb)  # mean over records and classes
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()  # one-cycle schedule steps once per batch
        loss_sum += loss.item() * yb.numel()
        elems += yb.numel()
    return loss_sum / elems


def window_starts(length):
    # Windows of WINDOW_SAMPLES with stride WINDOW_STRIDE over the whole record (validation and test windows).
    return list(range(0, length - cfg.WINDOW_SAMPLES + 1, cfg.WINDOW_STRIDE))


@torch.no_grad()
def evaluate(model, X, Y, length):
    # Loss: BCE on every window, averaged over all windows and classes.
    # Macro AUROC: per record, element-wise max of sigmoid outputs across its windows (TEST_AGGREGATION),
    # then the mean of the 5 class-wise AUROCs (roc_auc_score per class).
    # Returns the loss, macro AUROC, per-class AUROCs and the per-record probabilities.
    model.eval()
    starts = window_starts(length)
    S = len(starts)
    n = X.shape[0]
    K = len(cfg.OUTCOMES)
    loss_sum, elems = 0.0, 0
    record_scores = np.empty((n, K), dtype=np.float64)
    for b in range(0, n, EVAL_RECORDS):
        xb = X[b:b + EVAL_RECORDS]
        B = xb.shape[0]
        windows = np.stack([xb[:, :, s:s + cfg.WINDOW_SAMPLES] for s in starts], axis=1)  # (B, S, leads, W)
        windows = torch.from_numpy(windows.reshape(B * S, cfg.CNN_LEADS, cfg.WINDOW_SAMPLES))
        logits = model(windows).reshape(B, S, K)
        yb = torch.from_numpy(Y[b:b + B].astype(np.float32)).unsqueeze(1).expand(B, S, K)
        loss_sum += F.binary_cross_entropy_with_logits(logits, yb, reduction="sum").item()
        elems += logits.numel()
        probs = torch.sigmoid(logits).max(dim=1).values  # element-wise max over windows
        record_scores[b:b + B] = probs.numpy()
    val_loss = loss_sum / elems
    per_class = [roc_auc_score(Y[:, c], record_scores[:, c]) for c in range(K)]
    return val_loss, float(np.mean(per_class)), per_class, record_scores


# ---------------------------------------------------------------- main
SETTING_NAMES = [
    "CNN_LEADS", "CNN_SAMPLING_RATE_HZ", "WINDOW_SAMPLES", "WINDOW_STRIDE",
    "CONV_FILTERS", "CONV_KERNELS", "CONV_STRIDE", "CONV_BIAS", "HEAD_POOLING", "HEAD_HIDDEN",
    "HEAD_DROPOUTS", "CHUNKIFY_TRAIN", "BATCH_SIZE", "EPOCHS", "LOSS", "OPTIMIZER", "WEIGHT_DECAY",
    "MAX_LR", "ONECYCLE_PCT_START", "ONECYCLE_DIV_FACTOR", "ONECYCLE_FINAL_DIV_FACTOR",
    "ONECYCLE_ANNEAL", "ONECYCLE_MOMENTUM", "ONECYCLE_BETA2", "TEST_AGGREGATION", "SEED",
    "TRAIN_FOLDS", "VALIDATION_FOLD", "TEST_FOLD", "TARGET_AUROC", "ACCEPTANCE_TOLERANCE",
]


def settings_lines():
    return [f"  {n} = {getattr(cfg, n)}" for n in SETTING_NAMES]


def write_training_log(rows):
    # Rewritten after every epoch so the file is current even if the run stops.
    cols = ["epoch", "learning_rate", "train_loss", "fold9_loss", "fold9_macro_auroc"] + \
           [f"fold9_auroc_{c}" for c in cfg.OUTCOMES]
    pd.DataFrame(rows, columns=cols).to_csv(cfg.TRAINING_LOG_CSV, index=False, float_format="%.8f")


def run_fold10_once(model, mean, std, length):
    # Fold 10 is evaluated exactly once. The predictions file is the record of that evaluation.
    if cfg.FOLD10_PREDICTIONS_CSV.exists():
        fail(f"{cfg.FOLD10_PREDICTIONS_CSV} already exists. Fold 10 is evaluated once only; stopping.")
    df = load_cohort()
    test_df = df[df[cfg.FOLD_COLUMN] == cfg.TEST_FOLD].reset_index(drop=True)
    log(f"Fold {cfg.TEST_FOLD} (test): {len(test_df)} records loaded now, after training.")
    X_test = load_signals(test_df, "test")
    if X_test.shape[2] != length:
        fail(f"Test records have {X_test.shape[2]} samples, training records have {length}")
    apply_scaler(X_test, mean, std)  # same scaler as training
    Y_test = test_df[cfg.OUTCOMES].to_numpy(dtype=np.int64)
    t0 = time.time()
    test_loss, test_macro, test_per_class, test_scores = evaluate(model, X_test, Y_test, length)
    test_eval_time = time.time() - t0

    out = pd.DataFrame({cfg.ID_COLUMN: test_df[cfg.ID_COLUMN].to_numpy()})
    for i, c in enumerate(cfg.OUTCOMES):
        out[c] = Y_test[:, i]
    for i, c in enumerate(cfg.OUTCOMES):
        out[f"p_{c}"] = test_scores[:, i]
    out.to_csv(cfg.FOLD10_PREDICTIONS_CSV, index=False, float_format="%.8f")
    log(f"Fold 10 predictions written: {cfg.FOLD10_PREDICTIONS_CSV} ({len(out)} records)")
    return test_loss, test_macro, test_per_class, test_eval_time, len(test_df)


def write_results(started, full_mode_info):
    # Final report for the full run. Numbers as computed; pass/fail against the acceptance rule.
    lines = []
    lines.append("Run 1 results: fcn_wang replication (Strodthoff et al. 2021, super-diagnostic)")
    lines.append(f"Date run: {started.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Date finished: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("Script: scripts/02_run1_cnn.py; torch " + torch.__version__ + " (CPU build)")
    lines.append("")
    lines.append("SETTINGS (scripts/config.py, section 9 and seed)")
    lines += settings_lines()
    lines.append("")
    lines.append(f"SEED: {cfg.SEED}")
    lines.append(f"Scaler (training folds only): mean = {full_mode_info['mean']:.8f}, SD = {full_mode_info['std']:.8f}")
    lines.append("")
    lines.append("TIMINGS")
    lines.append(f"  Data loading, folds 1 to 9 (once, before training): {full_mode_info['load_time']:.1f} s")
    lines.append(f"  Training time, total over {cfg.EPOCHS} epochs: {full_mode_info['train_total']:.1f} s "
                 f"({full_mode_info['train_total'] / 60:.1f} min)")
    lines.append(f"  Fold 9 evaluation time, total over {cfg.EPOCHS} epochs: {full_mode_info['eval_total']:.1f} s")
    lines.append(f"  Fold 10 loading and evaluation (once, after training): {full_mode_info['test_time']:.1f} s")
    lines.append("")
    lines.append(f"FOLD 9 (validation), epoch {cfg.EPOCHS} (final model; no checkpoint selection)")
    lines.append(f"  Training loss (epoch {cfg.EPOCHS}): {full_mode_info['final_train_loss']:.8f}")
    lines.append(f"  Fold 9 loss: {full_mode_info['final_val_loss']:.8f}")
    lines.append(f"  Fold 9 macro AUROC: {full_mode_info['final_val_auc']:.8f}")
    lines.append("  Fold 9 per-class AUROC (NORM, MI, STTC, CD, HYP): " +
                 ", ".join(f"{c} {a:.8f}" for c, a in zip(cfg.OUTCOMES, full_mode_info['final_val_per_class'])))
    lines.append("")
    lines.append(f"FOLD 10 (test), evaluated once, {full_mode_info['n_test']} records")
    lines.append(f"  Test loss: {full_mode_info['test_loss']:.8f}")
    lines.append(f"  Macro AUROC: {full_mode_info['test_macro']:.8f}")
    lines.append("  Per-class AUROC (NORM, MI, STTC, CD, HYP): " +
                 ", ".join(f"{c} {a:.8f}" for c, a in zip(cfg.OUTCOMES, full_mode_info['test_per_class'])))
    lines.append("")
    diff = full_mode_info['test_macro'] - cfg.TARGET_AUROC
    passed = abs(diff) <= cfg.ACCEPTANCE_TOLERANCE
    lines.append("ACCEPTANCE CHECK")
    lines.append(f"  Target macro AUROC: {cfg.TARGET_AUROC}")
    lines.append(f"  Tolerance: {cfg.ACCEPTANCE_TOLERANCE}")
    lines.append(f"  Fold 10 macro AUROC minus target: {diff:+.8f} (absolute {abs(diff):.8f})")
    lines.append(f"  Result: {'PASS' if passed else 'FAIL'}")
    lines.append("")
    lines.append("Files: training_log.csv (every epoch), model_final.pt (epoch-50 weights), "
                 "fold10_predictions.csv (per-record probabilities and true labels).")
    lines.append("Fold 10 was evaluated once. The model was not changed after fold 10 was seen.")
    text = "\n".join(lines) + "\n"
    cfg.RUN1_RESULTS_TXT.write_text(text, encoding="utf-8")
    return passed, diff, text


def main(epochs, log_path):
    started = datetime.datetime.now()
    full = epochs == cfg.EPOCHS
    log("Run 1 CNN (fcn_wang) training: full run" if full else
        f"Run 1 CNN (fcn_wang) training: smoke test ({epochs} epoch(s))")
    log(f"Date run: {started.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"Epochs run in this execution: {epochs} (schedule built for {cfg.EPOCHS} epochs)")
    log(f"torch {torch.__version__}; CUDA available: {torch.cuda.is_available()} (CPU build used)")
    log("Settings used (scripts/config.py, section 9 and seed):")
    for line in settings_lines():
        log(line)
    log("")

    cfg.CNN_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Fix all seeds (SEED from config; the authors set none).
    random.seed(cfg.SEED)
    np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED)
    rng = np.random.default_rng(cfg.SEED)

    # Cohort and folds. Fold 10 must not be loaded here.
    df = load_cohort()
    train_df = df[df[cfg.FOLD_COLUMN].isin(cfg.TRAIN_FOLDS)]
    val_df = df[df[cfg.FOLD_COLUMN] == cfg.VALIDATION_FOLD]
    if cfg.TEST_FOLD in set(train_df[cfg.FOLD_COLUMN]) | set(val_df[cfg.FOLD_COLUMN]):
        fail("Test fold 10 would be loaded during training; stopping.")
    log(f"Records: train folds {cfg.TRAIN_FOLDS} = {len(train_df)}; validation fold {cfg.VALIDATION_FOLD} = {len(val_df)}")
    log(f"Fold {cfg.TEST_FOLD} (test) not loaded during training.")

    # Load signals.
    t0 = time.time()
    log("Loading training signals...")
    X_train = load_signals(train_df, "train")
    log("Loading validation signals...")
    X_val = load_signals(val_df, "validation")
    load_time = time.time() - t0
    length = X_train.shape[2]
    log(f"Loaded in {load_time:.1f} s; samples per record = {length}; shape train {X_train.shape}, val {X_val.shape}")

    Y_train = train_df[cfg.OUTCOMES].to_numpy(dtype=np.float32)
    Y_val = val_df[cfg.OUTCOMES].to_numpy(dtype=np.int64)

    # Scaler fitted on training folds only, applied to both.
    mean, std = fit_scaler(X_train)
    apply_scaler(X_train, mean, std)
    apply_scaler(X_val, mean, std)
    log(f"Scaler (training folds only): mean = {mean:.6f}, SD = {std:.6f}")

    # Model, optimiser and one-cycle schedule.
    model = FcnWang(cfg.CNN_LEADS, len(cfg.OUTCOMES))
    n_params = sum(p.numel() for p in model.parameters())
    log(f"Model parameters: {n_params}")
    steps_per_epoch = math.ceil(X_train.shape[0] / cfg.BATCH_SIZE)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.MAX_LR / cfg.ONECYCLE_DIV_FACTOR,
        betas=(cfg.ONECYCLE_MOMENTUM[0], cfg.ONECYCLE_BETA2),
        weight_decay=cfg.WEIGHT_DECAY,
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=cfg.MAX_LR,
        total_steps=cfg.EPOCHS * steps_per_epoch,  # full 50-epoch schedule, even for a shorter run
        pct_start=cfg.ONECYCLE_PCT_START,
        div_factor=cfg.ONECYCLE_DIV_FACTOR,
        final_div_factor=cfg.ONECYCLE_FINAL_DIV_FACTOR,
        anneal_strategy=cfg.ONECYCLE_ANNEAL,
        cycle_momentum=True,
        base_momentum=cfg.ONECYCLE_MOMENTUM[1],
        max_momentum=cfg.ONECYCLE_MOMENTUM[0],
        three_phase=False,
    )
    log(f"Batches per epoch: {steps_per_epoch}; total scheduled steps: {cfg.EPOCHS * steps_per_epoch}")
    log("")
    log("epoch | learning rate | train loss | fold 9 loss | fold 9 macro AUROC | train time (s) | eval time (s)")

    epoch_rows = []
    train_times, eval_times = [], []
    last = None
    for epoch in range(1, epochs + 1):
        t_train = time.time()
        train_loss = train_one_epoch(model, opt, sched, X_train, Y_train, rng, length)
        train_time = time.time() - t_train
        lr_now = opt.param_groups[0]["lr"]
        t_eval = time.time()
        val_loss, val_auc, per_class, _ = evaluate(model, X_val, Y_val, length)
        eval_time = time.time() - t_eval
        train_times.append(train_time)
        eval_times.append(eval_time)
        log(f"{epoch:5d} | {lr_now:13.4e} | {train_loss:10.5f} | {val_loss:11.5f} | {val_auc:18.5f} | "
            f"{train_time:14.1f} | {eval_time:13.1f}")
        log(f"      per-class fold 9 AUROC (NORM, MI, STTC, CD, HYP): {[round(a, 5) for a in per_class]}")
        epoch_rows.append([epoch, lr_now, train_loss, val_loss, val_auc] + list(per_class))
        last = dict(train_loss=train_loss, val_loss=val_loss, val_auc=val_auc, per_class=per_class)
        if full:
            write_training_log(epoch_rows)

    mean_epoch = float(np.mean(np.add(train_times, eval_times)))
    log("")
    log(f"Mean time per epoch (train + fold 9 eval): {mean_epoch:.1f} s")
    if not full:
        log(f"Estimated time for {cfg.EPOCHS} epochs: {cfg.EPOCHS * mean_epoch / 60:.1f} min "
            f"(extrapolated from {epochs} epoch(s); not measured over {cfg.EPOCHS})")
        log(f"Data loading time (not per epoch): {load_time:.1f} s")
        log("")
        log("Notes: smoke test. The 50-epoch one-cycle schedule was used, so the learning rate has")
        log("only covered the first epoch(s). Fold 10 was not loaded. The acceptance check is not evaluated.")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("\n".join(LOG_LINES) + "\n", encoding="utf-8")
        log(f"Log written: {log_path}")
        return

    # Full run: save the epoch-50 model (no checkpoint selection), then fold 10 once.
    torch.save(model.state_dict(), cfg.MODEL_FINAL_PT)
    log(f"Final model (epoch {cfg.EPOCHS}) saved: {cfg.MODEL_FINAL_PT}")
    test_loss, test_macro, test_per_class, test_time, n_test = run_fold10_once(model, mean, std, length)
    log("")
    log(f"Fold 10 loss: {test_loss:.5f}; macro AUROC: {test_macro:.8f}")
    log("Fold 10 per-class AUROC: " + ", ".join(f"{c} {a:.5f}" for c, a in zip(cfg.OUTCOMES, test_per_class)))

    info = dict(
        mean=mean, std=std, load_time=load_time,
        train_total=float(np.sum(train_times)), eval_total=float(np.sum(eval_times)),
        test_time=test_time, n_test=n_test,
        final_train_loss=last["train_loss"], final_val_loss=last["val_loss"], final_val_auc=last["val_auc"],
        final_val_per_class=last["per_class"],
        test_loss=test_loss, test_macro=test_macro, test_per_class=test_per_class,
    )
    passed, diff, _ = write_results(started, info)
    log(f"Macro AUROC minus target {cfg.TARGET_AUROC}: {diff:+.8f}; acceptance (tolerance {cfg.ACCEPTANCE_TOLERANCE}): "
        f"{'PASS' if passed else 'FAIL'}")
    log(f"Results written: {cfg.RUN1_RESULTS_TXT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 1 fcn_wang training (smoke test or full run)")
    parser.add_argument("--epochs", type=int, default=cfg.EPOCHS,
                        help="epochs to run (default config.EPOCHS = full run, which also evaluates fold 10 once)")
    parser.add_argument("--log", type=Path, default=cfg.SMOKE_TEST_LOG,
                        help="log file for a smoke test (default: config.SMOKE_TEST_LOG)")
    args = parser.parse_args()
    if not 1 <= args.epochs <= cfg.EPOCHS:
        print(f"ERROR: --epochs must be between 1 and {cfg.EPOCHS}", file=sys.stderr)
        sys.exit(1)
    try:
        main(args.epochs, args.log)
    except CnnError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
