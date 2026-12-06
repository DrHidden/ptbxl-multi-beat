#!/usr/bin/env python3
"""Run 2, Model 3: a new fcn_wang CNN trained from scratch on the Run 2 cohort.

Purpose : trains fcn_wang (same architecture and hyperparameters as Run 1, config section 9, with
          balanced class weights (Run 1 unweighted)) on the raw 100 Hz signals of folds 1 to 8 of the Run 2 cohort, logs fold 9 loss and macro
          AUROC each epoch, keeps the model after epoch 50 (no early stopping), sets a Youden
          threshold per class on fold 9, and evaluates fold 10 once at those thresholds.
          Nothing trained in Run 1 is reused (no weights, results or normalisation values).
          Working doc, Model 3 table, rows 1 to 4.
Inputs  : config.CNN2_COHORT_CSV (data/cleaned/run2.csv): ecg_id, patient_id, sex, age_band,
          strat_fold, filename_lr and the 5 OUTCOMES; 100 Hz WFDB records under config.PTBXL_DIR.
          Settings from scripts/config.py (sections 2, 4, 7, 9 and 15); this script defines none.
Outputs : in config.CNN2_OUTPUT_DIR (results/run2_cnn/), each CSV with a .txt note:
            --time-only       : nothing written; prints one timed epoch, one fold 9 evaluation, and an estimate.
            --validation-only : training_log.csv, model_final.pt, fold9_predictions.csv, thresholds.csv,
                                metrics_fold9.csv, cnn_results.txt.
            full run          : loads model_final.pt (no retraining), checks its source and that fold 9
                                probabilities and thresholds equal the saved files exactly, then writes
                                fold10_predictions.csv, metrics_fold10.csv, roc_<class>.png, pr_<class>.png,
                                and appends the fold 10 section to cnn_results.txt.
Usage   : .venv\\Scripts\\python.exe scripts/08_run2_cnn.py --time-only
          .venv\\Scripts\\python.exe scripts/08_run2_cnn.py --validation-only
          .venv\\Scripts\\python.exe scripts/08_run2_cnn.py                    (fold 10, once)
Rules   : - Fold 10 is never used for training, normalisation, logging or thresholds (stop otherwise);
            in --time-only and --validation-only its rows are discarded right after reading.
          - Fold 10 is evaluated once: stop if fold10_predictions.csv already exists.
          - The only model file loaded is config.CNN2_MODEL_PT, written by this script's --validation-only
            step; nothing is read from the Run 1 folder. --validation-only stops if that file already exists.
          - Full run: stop unless the stored training ecg_ids equal folds 1 to 8 of run2.csv, the stored
            script name is 08_run2_cnn.py, and the stored mean and SD equal those recomputed.
          - Stop on any NaN or infinite loss, on training not reaching config.EPOCHS epochs, on a
            patient_id in two folds, or on a signal shape other than (12, CNN2_RECORD_SAMPLES).
          - Age and sex are not inputs. Saliency is not computed here (later step).
          - Loss: binary cross-entropy weighted per element with balanced class weights
            (config.CNN2_CLASS_WEIGHT), computed per class from the folds 1 to 8 labels only (stop if
            any other fold is used); stored in model_final.pt and reported in cnn_results.txt.
            Fold 9 loss is logged unweighted (02's evaluate, unchanged).
          - Source guard (full run, and 09 to 12 through source_guard): only
            results/run2_cnn/model_final.pt is accepted; the stored script name, training ecg_ids and
            class weights must match (class weights recomputed from folds 1 to 8); stop otherwise.
"""
import argparse
import ctypes
import datetime
import importlib.util
import math
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)

import config as cfg  # all settings; this script defines none of its own

# Model, data and training functions imported from 02_run1_cnn.py without running its main code
# (guarded by __name__ == "__main__"). They read their settings from config section 9.
_spec = importlib.util.spec_from_file_location("run1_cnn", Path(__file__).with_name("02_run1_cnn.py"))
run1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run1)
load_signals = run1.load_signals
fit_scaler = run1.fit_scaler
apply_scaler = run1.apply_scaler
FcnWang = run1.FcnWang
train_one_epoch = run1.train_one_epoch
evaluate = run1.evaluate

SCRIPT_NAME = "08_run2_cnn.py"
OUT = cfg.CNN2_OUTPUT_DIR
MODEL_PT = cfg.CNN2_MODEL_PT
MODEL_REL = MODEL_PT.relative_to(cfg.ROOT).as_posix()  # results/run2_cnn/model_final.pt, for messages
TRAINING_LOG_CSV = OUT / "training_log.csv"
FOLD9_PRED_CSV = OUT / "fold9_predictions.csv"
FOLD10_PRED_CSV = OUT / "fold10_predictions.csv"
THRESHOLDS_CSV = OUT / "thresholds.csv"
METRICS9_CSV = OUT / "metrics_fold9.csv"
METRICS10_CSV = OUT / "metrics_fold10.csv"
RESULTS_TXT = OUT / "cnn_results.txt"

ID_COLUMNS = [cfg.ID_COLUMN, cfg.PATIENT_COLUMN, cfg.SEX_COLUMN, "age_band"]
PROB_COLUMNS = [f"prob_{c}" for c in cfg.OUTCOMES]

# Plot colours: dataviz skill reference palette (same as 03_run2_baseline.py and 04_run2_lasso.py).
PLOT_SURFACE = "#fcfcfb"
PLOT_SERIES = "#2a78d6"
PLOT_TEXT = "#0b0b0b"
PLOT_TEXT_2 = "#52514e"
PLOT_GRID = "#e4e3df"

SETTING_NAMES = [  # config section 9 settings used (read, not duplicated)
    "CNN_LEADS", "CNN_SAMPLING_RATE_HZ", "WINDOW_SAMPLES", "WINDOW_STRIDE",
    "CONV_FILTERS", "CONV_KERNELS", "CONV_STRIDE", "CONV_BIAS", "HEAD_POOLING", "HEAD_HIDDEN",
    "HEAD_DROPOUTS", "CHUNKIFY_TRAIN", "BATCH_SIZE", "EPOCHS", "LOSS", "OPTIMIZER", "WEIGHT_DECAY",
    "MAX_LR", "ONECYCLE_PCT_START", "ONECYCLE_DIV_FACTOR", "ONECYCLE_FINAL_DIV_FACTOR",
    "ONECYCLE_ANNEAL", "ONECYCLE_MOMENTUM", "ONECYCLE_BETA2", "TEST_AGGREGATION", "SEED",
    "TRAIN_FOLDS", "VALIDATION_FOLD", "TEST_FOLD",
    "CNN2_COHORT_CSV", "CNN2_THRESHOLD_RULE", "CNN2_RECORD_SAMPLES", "CNN2_TORCH_THREADS",
    "CNN2_KEEP_AWAKE_GRACE_MINUTES", "CNN2_CLASS_WEIGHT",
]


class Cnn2Error(Exception):
    pass


def fail(msg):
    raise Cnn2Error(msg)


# ---------------------------------------------------------------- 1. data
def load_cohort(drop_test):
    path = cfg.CNN2_COHORT_CSV
    if not path.exists():
        fail(f"Cohort file missing: {path}")
    needed = ID_COLUMNS + [cfg.FOLD_COLUMN, cfg.FILENAME_COLUMN] + cfg.OUTCOMES
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in needed if c not in header]
    if missing:
        fail(f"Columns missing from {path.name}: {missing}")
    df = pd.read_csv(path, usecols=needed, dtype={cfg.FILENAME_COLUMN: str})[needed]
    if drop_test:  # fold 10 discarded right after reading (--time-only, --validation-only)
        df = df[df[cfg.FOLD_COLUMN] != cfg.TEST_FOLD].reset_index(drop=True)
    if df.isna().any().any():
        fail(f"Missing values in columns: {df.columns[df.isna().any()].tolist()}")
    if df[cfg.ID_COLUMN].duplicated().any():
        fail("Duplicate ecg_id in cohort file")
    for c in cfg.OUTCOMES:
        if not set(df[c].unique()) <= {0, 1}:
            fail(f"Outcome {c} has values other than 0/1")
    per_patient = df.groupby(cfg.PATIENT_COLUMN)[cfg.FOLD_COLUMN].nunique()
    shared = per_patient[per_patient > 1]
    if len(shared):
        fail(f"{len(shared)} patient_id values appear in more than one fold, e.g. {shared.index[:5].tolist()}")
    expected = set(cfg.TRAIN_FOLDS) | {cfg.VALIDATION_FOLD} | (set() if drop_test else {cfg.TEST_FOLD})
    if set(df[cfg.FOLD_COLUMN].unique()) != expected:
        fail(f"Folds found {sorted(df[cfg.FOLD_COLUMN].unique())}, expected {sorted(expected)}")
    return df


def fold_frame(df, folds):
    return df[df[cfg.FOLD_COLUMN].isin(folds)].reset_index(drop=True)


def read_signals(frame, label):
    # 02's load_signals (fs, leads and equal-length checks), plus the record shape check.
    X = load_signals(frame, label)
    want = (len(frame), cfg.CNN_LEADS, cfg.CNN2_RECORD_SAMPLES)
    if X.shape != want:
        fail(f"{label}: signal array shape {X.shape}, expected {want}")
    return X


def assert_not_test(frame, purpose, allowed):
    # Copied unchanged from 04_run2_lasso.py.
    # Stop if a fold 10 row (or any row outside the allowed folds) is used for this purpose.
    folds = set(frame[cfg.FOLD_COLUMN].unique())
    if cfg.TEST_FOLD in folds:
        fail(f"Fold {cfg.TEST_FOLD} rows found in data used for {purpose}")
    if not folds <= allowed:
        fail(f"Data used for {purpose} contains folds {sorted(folds - allowed)}; allowed {sorted(allowed)}")


def set_seeds():
    # Seeds and threads exactly as 02 sets the seeds; threads fixed (config section 15, row 3).
    torch.set_num_threads(cfg.CNN2_TORCH_THREADS)
    random.seed(cfg.SEED)
    np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED)
    return np.random.default_rng(cfg.SEED)


def build_optimiser(model, n_train):
    # Copied unchanged from the main() of 02_run1_cnn.py (inline there, so it cannot be imported).
    steps_per_epoch = math.ceil(n_train / cfg.BATCH_SIZE)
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
    return opt, sched, steps_per_epoch


def class_weights(train):
    # Balanced class weights per class (config.CNN2_CLASS_WEIGHT), from the folds 1 to 8 labels only:
    # positive weight n / (2 * pos), negative weight n / (2 * neg); the mean weight per class is 1.
    if cfg.CNN2_CLASS_WEIGHT != "balanced":
        fail(f"CNN2_CLASS_WEIGHT {cfg.CNN2_CLASS_WEIGHT!r} not supported; only 'balanced'")
    assert_not_test(train, "class weights", allowed=set(cfg.TRAIN_FOLDS))
    if set(train[cfg.FOLD_COLUMN].unique()) != set(cfg.TRAIN_FOLDS):
        fail(f"Class weights must use exactly folds {cfg.TRAIN_FOLDS}")
    Y = train[cfg.OUTCOMES].to_numpy(dtype=np.int64)
    n = len(Y)
    pos = Y.sum(axis=0)
    neg = n - pos
    if (pos == 0).any() or (neg == 0).any():
        fail("A class has no positives or no negatives in folds 1 to 8")
    w_pos = n / (2.0 * pos)
    w_neg = n / (2.0 * neg)
    mean_w = (pos * w_pos + neg * w_neg) / n
    if not np.allclose(mean_w, 1.0, rtol=0, atol=1e-12):
        fail(f"Mean class weight is not 1: {mean_w!r}")
    return [float(v) for v in w_pos], [float(v) for v in w_neg]


def train_one_epoch_weighted(model, opt, sched, X, Y, rng, length, w_pos, w_neg):
    # Copy of 02's train_one_epoch (same random draws, same batching), with the loss weighted per
    # element: weight = y * w_pos[class] + (1 - y) * w_neg[class]; mean over records and classes.
    model.train()
    wp = torch.tensor(w_pos, dtype=torch.float32)
    wn = torch.tensor(w_neg, dtype=torch.float32)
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
        wb = yb * wp + (1.0 - yb) * wn
        logits = model(xb)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, yb, weight=wb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        loss_sum += loss.item() * yb.numel()
        elems += yb.numel()
    return loss_sum / elems


def source_guard(path, saved, train):
    # Used by the full run here and by 09 to 12. Only results/run2_cnn/model_final.pt is accepted;
    # stops if its stored class weights differ from those recomputed from folds 1 to 8.
    p = Path(path).resolve()
    for bad in (cfg.ROOT / "archive", cfg.CNN_OUTPUT_DIR):
        if p.is_relative_to(bad.resolve()):
            fail(f"Model file {p} is not accepted; only {MODEL_REL} is accepted")
    if p != cfg.CNN2_MODEL_PT.resolve():
        fail(f"Model file {p} is not accepted; only {MODEL_REL} is accepted")
    w_pos, w_neg = class_weights(train)
    if (saved.get("class_weight") != cfg.CNN2_CLASS_WEIGHT or saved.get("pos_weight") != w_pos
            or saved.get("neg_weight") != w_neg):
        fail(f"Stored class weights ({saved.get('class_weight')!r}, {saved.get('pos_weight')!r}, "
             f"{saved.get('neg_weight')!r}) differ from those recomputed from folds {cfg.TRAIN_FOLDS}")
    return (f"Source guard: only {MODEL_REL} is accepted; the stored script name, training ecg_ids and "
            f"class weights must match; stored class weights ({cfg.CNN2_CLASS_WEIGHT}) equal those recomputed from folds {cfg.TRAIN_FOLDS}: "
            f"pos {dict(zip(cfg.OUTCOMES, w_pos))}, neg {dict(zip(cfg.OUTCOMES, w_neg))} (OK)")


def probs_frame(scores):
    return pd.DataFrame({f"prob_{c}": scores[:, i].astype(np.float64) for i, c in enumerate(cfg.OUTCOMES)})


# ---------------------------------------------------------------- 2. thresholds, metrics, plots
# predictions_table, youden_threshold, thresholded, metrics_table, table_text, plot_curves and
# fold9_thresholds are copied unchanged from scripts/04_run2_lasso.py, so all models are scored identically.

def predictions_table(frame, probs):
    # ecg_id, patient_id, sex, age_band, the 5 true labels, the 5 probabilities.
    return pd.concat([frame[ID_COLUMNS + cfg.OUTCOMES].reset_index(drop=True), probs], axis=1)


def youden_threshold(y, p):
    # Youden J = sensitivity + specificity - 1 = TPR - FPR, over every distinct predicted
    # probability on the fold 9 ROC curve (drop_intermediate=False keeps all of them).
    # The first roc_curve threshold is +inf (nothing positive) and is removed.
    fpr, tpr, thr = roc_curve(y, p, drop_intermediate=False)
    keep = np.isfinite(thr)
    fpr, tpr, thr = fpr[keep], tpr[keep], thr[keep]
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    # Ties are judged exactly, in integer counts: J * P * N = TP * N - FP * P.
    tp = np.rint(tpr * n_pos).astype(np.int64)
    fp = np.rint(fpr * n_neg).astype(np.int64)
    score = tp * n_neg - fp * n_pos
    best = score == score.max()
    n_tied = int(best.sum())
    # Several thresholds tie: take the highest and report the number tied.
    t = float(thr[best].max())
    j = float(score.max()) / (n_pos * n_neg)
    return t, j, n_tied


def thresholded(y, p, t):
    # A record is positive when its probability is >= the threshold (the roc_curve convention).
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
            "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp)}


def metrics_table(frame, probs, thresholds):
    # Per class: n, positives, AUROC, AUPRC (average precision), and at the fold 9 threshold
    # sensitivity, specificity, TP, FP, TN, FN. Macro row: unweighted mean of the 5 AUROCs and
    # of the 5 AUPRCs; thresholded columns are left empty for the macro row (not requested).
    rows = []
    for c in cfg.OUTCOMES:
        y = frame[c].to_numpy()
        p = probs[f"prob_{c}"].to_numpy()
        row = {"superclass": c, "n": len(y), "positives": int(y.sum()),
               "AUROC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p),
               "threshold": thresholds[c]}
        row.update(thresholded(y, p, thresholds[c]))
        rows.append(row)
    table = pd.DataFrame(rows)
    macro = {"superclass": "macro", "n": len(frame), "positives": np.nan,
             "AUROC": table["AUROC"].mean(), "AUPRC": table["AUPRC"].mean()}
    table = pd.concat([table, pd.DataFrame([macro])], ignore_index=True)
    # Counts stay integers; the macro row's empty cells use the nullable integer type.
    for col in ["n", "positives", "TP", "FP", "TN", "FN"]:
        table[col] = table[col].astype("Int64")
    order = ["superclass", "n", "positives", "AUROC", "AUPRC", "threshold",
             "sensitivity", "specificity", "TP", "FP", "TN", "FN"]
    return table[order]


def table_text(df):
    # Exact values in a plain-text table.
    # Empty cells (macro row) are blanked; nullable integers print <NA> otherwise.
    text = df.to_string(index=False, float_format=lambda x: repr(float(x)), na_rep="")
    return text.replace("<NA>", "    ")


def plot_curves(frame, probs, thresholds):
    # One ROC and one precision-recall PNG per superclass, fold 10. Single series per chart,
    # so no legend; the title names it. Reference lines in a recessive grey.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def style(ax):
        ax.set_facecolor(PLOT_SURFACE)
        ax.grid(True, color=PLOT_GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_color(PLOT_GRID)
        ax.tick_params(colors=PLOT_TEXT_2, labelsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        ax.set_aspect("equal")

    written = []
    for c in cfg.OUTCOMES:
        y = frame[c].to_numpy()
        p = probs[f"prob_{c}"].to_numpy()
        op = thresholded(y, p, thresholds[c])

        # ROC curve, with the operating point at the fold 9 threshold.
        fpr, tpr, _ = roc_curve(y, p)
        fig, ax = plt.subplots(figsize=(5, 5), dpi=150, facecolor=PLOT_SURFACE)
        style(ax)
        ax.plot([0, 1], [0, 1], color=PLOT_TEXT_2, linewidth=1, linestyle="--")
        ax.plot(fpr, tpr, color=PLOT_SERIES, linewidth=2)
        ox, oy = 1 - op["specificity"], op["sensitivity"]
        ax.plot([ox], [oy], marker="o", markersize=8, color=PLOT_SERIES,
                markeredgecolor=PLOT_SURFACE, markeredgewidth=2)
        ax.annotate(f"fold {cfg.VALIDATION_FOLD} threshold {thresholds[c]:.3f}", (ox, oy),
                    xytext=(10, -14), textcoords="offset points", fontsize=8, color=PLOT_TEXT_2)
        ax.set_xlabel("1 - specificity (false positive rate)", color=PLOT_TEXT, fontsize=10)
        ax.set_ylabel("Sensitivity (true positive rate)", color=PLOT_TEXT, fontsize=10)
        ax.set_title(f"{c}: ROC, fold {cfg.TEST_FOLD} (AUROC {roc_auc_score(y, p):.4f})",
                     color=PLOT_TEXT, fontsize=11, loc="left")
        fig.tight_layout()
        path = OUT / f"roc_{c}.png"
        fig.savefig(path, facecolor=PLOT_SURFACE)
        plt.close(fig)
        written.append(path)

        # Precision-recall curve, with prevalence as the no-skill line.
        prec, rec, _ = precision_recall_curve(y, p)
        fig, ax = plt.subplots(figsize=(5, 5), dpi=150, facecolor=PLOT_SURFACE)
        style(ax)
        prevalence = y.mean()
        ax.axhline(prevalence, color=PLOT_TEXT_2, linewidth=1, linestyle="--")
        ax.annotate(f"prevalence {prevalence:.3f}", (0.02, prevalence), xytext=(0, 4),
                    textcoords="offset points", fontsize=8, color=PLOT_TEXT_2)
        ax.step(rec, prec, where="post", color=PLOT_SERIES, linewidth=2)
        ax.set_xlabel("Recall (sensitivity)", color=PLOT_TEXT, fontsize=10)
        ax.set_ylabel("Precision (positive predictive value)", color=PLOT_TEXT, fontsize=10)
        ax.set_title(f"{c}: precision-recall, fold {cfg.TEST_FOLD} (AUPRC {average_precision_score(y, p):.4f})",
                     color=PLOT_TEXT, fontsize=11, loc="left")
        fig.tight_layout()
        path = OUT / f"pr_{c}.png"
        fig.savefig(path, facecolor=PLOT_SURFACE)
        plt.close(fig)
        written.append(path)
    return written


def fold9_thresholds(val, val_probs):
    # Youden threshold per class on fold 9 (row 10), with the consistency check from the baseline.
    assert_not_test(val, "thresholds", allowed={cfg.VALIDATION_FOLD})
    rows, thresholds = [], {}
    for c in cfg.OUTCOMES:
        y = val[c].to_numpy()
        p = val_probs[f"prob_{c}"].to_numpy()
        t, j, n_tied = youden_threshold(y, p)
        op = thresholded(y, p, t)
        if not np.isclose(j, op["sensitivity"] + op["specificity"] - 1, rtol=0, atol=1e-12):
            fail(f"Youden J for {c} does not match sensitivity + specificity - 1 at the threshold")
        thresholds[c] = t
        rows.append({"superclass": c, "threshold": t, "youden_J": j, "sensitivity": op["sensitivity"],
                     "specificity": op["specificity"], "n_thresholds_tied": n_tied})
    return pd.DataFrame(rows), thresholds


# ---------------------------------------------------------------- 3. notes and report
def settings_lines():
    # A path setting is shown by its place in the repository (config.repo_path), never in full.
    return [f"  {n} = {cfg.repo_path(v) if isinstance(v, Path) else v}"
            for n, v in ((n, getattr(cfg, n)) for n in SETTING_NAMES)] + [
        "  Architecture: fcn_wang (FcnWang from 02_run1_cnn.py), PyTorch default initialisation (as Run 1)",
        "  Normalisation: one mean and SD over all values of the Run 2 training-fold signals (folds 1 to 8), "
        "recomputed here; not taken from Run 1",
        "  Inputs: raw 12-lead 100 Hz signals only; age and sex are not inputs"]


def write_csv(df, path, what, extra=()):
    # CSV with full-precision floats (pandas default), and a matching .txt note (format of 04 and 05).
    df.to_csv(path, index=False)
    lines = [f"{path.name}", f"Written: {datetime.datetime.now():%Y-%m-%d %H:%M:%S} by scripts/{SCRIPT_NAME}",
             "", "WHAT IT IS", what, "", "ROWS AND COLUMNS",
             f"Rows: {len(df)}", f"Columns: {', '.join(df.columns) if len(df.columns) <= 20 else str(len(df.columns)) + ' columns: ' + ', '.join(df.columns[:6]) + ', ...'}"]
    lines += list(extra)
    lines += ["", "SETTINGS"] + settings_lines()
    path.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_note(path, what, extra=()):
    lines = [path.name, f"Written: {datetime.datetime.now():%Y-%m-%d %H:%M:%S} by scripts/{SCRIPT_NAME}",
             "", "WHAT IT IS", what] + list(extra) + ["", "SETTINGS"] + settings_lines()
    path.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def header_lines(started, mode):
    return ["Run 2, Model 3: CNN (fcn_wang, trained from scratch on the Run 2 cohort)",
            f"Mode: {mode}",
            f"Date run: {started:%Y-%m-%d %H:%M:%S}",
            f"Script: scripts/{SCRIPT_NAME} (Python {platform.python_version()} at {cfg.repo_path(sys.executable)}, "
            f"torch {torch.__version__}, threads {torch.get_num_threads()}, pandas {pd.__version__}, numpy {np.__version__})"]


# ---------------------------------------------------------------- 4. keep Windows awake
class KeepAwake:
    # Copied from 05_run2_xgboost.py; the only change is the grace setting, read from
    # CNN2_KEEP_AWAKE_GRACE_MINUTES instead of XGB_KEEP_AWAKE_GRACE_MINUTES.
    # Blocks Windows sleep for a long run: SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    # = 0x80000001 from the main thread (which stays alive for the whole run). On exit, success or
    # error, the request is kept for the grace period, then released with ES_CONTINUOUS
    # alone. Power settings are not changed. The display may still turn off.
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001

    def __enter__(self):
        if sys.platform != "win32":
            fail("Keep-awake needs Windows (SetThreadExecutionState)")
        f = ctypes.windll.kernel32.SetThreadExecutionState
        f.argtypes, f.restype = [ctypes.c_uint32], ctypes.c_uint32
        self.f = f
        prev = f(self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED)
        if prev == 0:
            fail("SetThreadExecutionState(0x80000001) returned 0: keep-awake request failed")
        print(f"Keep-awake ON at {datetime.datetime.now():%Y-%m-%d %H:%M:%S}: "
              f"SetThreadExecutionState(0x80000001) returned 0x{prev:08X} (previous state)", flush=True)
        return self

    def __exit__(self, exc_type, exc, tb):
        mins = cfg.CNN2_KEEP_AWAKE_GRACE_MINUTES
        print(f"Run ended at {datetime.datetime.now():%Y-%m-%d %H:%M:%S}"
              f"{' with an error' if exc_type else ''}; keep-awake grace period {mins} min "
              f"(Ctrl+C to release now)", flush=True)
        try:
            time.sleep(mins * 60)
        except KeyboardInterrupt:
            print("Grace period interrupted", flush=True)
        finally:
            r = self.f(self.ES_CONTINUOUS)
            print(f"Keep-awake RELEASED at {datetime.datetime.now():%Y-%m-%d %H:%M:%S}: "
                  f"SetThreadExecutionState(0x80000000) returned 0x{r:08X}", flush=True)
        return False  # errors are not swallowed


# ---------------------------------------------------------------- 5. modes
def load_train_val(df):
    train = fold_frame(df, cfg.TRAIN_FOLDS)
    val = fold_frame(df, [cfg.VALIDATION_FOLD])
    assert_not_test(train, "training and normalisation", allowed=set(cfg.TRAIN_FOLDS))
    assert_not_test(val, "logging and thresholds", allowed={cfg.VALIDATION_FOLD})
    t0 = time.perf_counter()
    X_train = read_signals(train, "train")
    X_val = read_signals(val, "validation")
    load_s = time.perf_counter() - t0
    mean, sd = fit_scaler(X_train)  # training folds only
    apply_scaler(X_train, mean, sd)
    apply_scaler(X_val, mean, sd)
    print(f"Signals: train {X_train.shape}, validation {X_val.shape}; loaded in {load_s:.1f} s; "
          f"scaler (folds {cfg.TRAIN_FOLDS}) mean {mean!r}, SD {sd!r}", flush=True)
    return train, val, X_train, X_val, mean, sd, load_s


def time_only():
    df = load_cohort(drop_test=True)
    train, val, X_train, X_val, mean, sd, load_s = load_train_val(df)
    rng = set_seeds()
    model = FcnWang(cfg.CNN_LEADS, len(cfg.OUTCOMES))
    opt, sched, spe = build_optimiser(model, len(X_train))
    Y_train = train[cfg.OUTCOMES].to_numpy(dtype=np.float32)
    Y_val = val[cfg.OUTCOMES].to_numpy(dtype=np.int64)
    w_pos, w_neg = class_weights(train)
    print(f"Class weights ({cfg.CNN2_CLASS_WEIGHT}, folds {cfg.TRAIN_FOLDS}): pos {w_pos!r}, neg {w_neg!r}")
    t0 = time.perf_counter()
    tl = train_one_epoch_weighted(model, opt, sched, X_train, Y_train, rng, X_train.shape[2], w_pos, w_neg)
    t_train = time.perf_counter() - t0
    t0 = time.perf_counter()
    vl, va, _, _ = evaluate(model, X_val, Y_val, X_train.shape[2])
    t_eval = time.perf_counter() - t0
    print(f"--time-only: torch threads {torch.get_num_threads()}; batches per epoch {spe}")
    print(f"Data loading (folds 1 to 9, once): {load_s:.1f} s")
    print(f"One training epoch: {t_train:.1f} s (train loss {tl!r})")
    print(f"One fold 9 evaluation: {t_eval:.1f} s (fold 9 loss {vl!r}, macro AUROC {va!r})")
    est = cfg.EPOCHS * (t_train + t_eval) + load_s
    print(f"Estimate for {cfg.EPOCHS} epochs (train + fold 9 eval) plus loading: {est:.0f} s ({est / 3600:.2f} h); "
          f"plus {cfg.CNN2_KEEP_AWAKE_GRACE_MINUTES} min keep-awake grace. Nothing written.")


def run_validation(started):
    if MODEL_PT.exists():
        fail(f"{MODEL_PT} already exists: the model has been trained. Not retraining.")
    df = load_cohort(drop_test=True)
    print(f"Rows read (fold {cfg.TEST_FOLD} discarded after reading): {len(df)}", flush=True)
    train, val, X_train, X_val, mean, sd, load_s = load_train_val(df)
    rng = set_seeds()
    model = FcnWang(cfg.CNN_LEADS, len(cfg.OUTCOMES))
    opt, sched, spe = build_optimiser(model, len(X_train))
    Y_train = train[cfg.OUTCOMES].to_numpy(dtype=np.float32)
    Y_val = val[cfg.OUTCOMES].to_numpy(dtype=np.int64)
    w_pos, w_neg = class_weights(train)  # folds 1 to 8 labels only
    weight_line = (f"Class weights ({cfg.CNN2_CLASS_WEIGHT}, from folds {cfg.TRAIN_FOLDS} labels, n {len(train)}): "
                   f"pos {dict(zip(cfg.OUTCOMES, w_pos))}, neg {dict(zip(cfg.OUTCOMES, w_neg))}")
    print(weight_line, flush=True)
    length = X_train.shape[2]
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["epoch", "learning_rate", "train_loss", "fold9_loss", "fold9_macro_auroc"] + \
           [f"fold9_auroc_{c}" for c in cfg.OUTCOMES] + ["train_seconds", "eval_seconds"]
    rows = []
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}; batches per epoch {spe}", flush=True)
    for epoch in range(1, cfg.EPOCHS + 1):
        t0 = time.perf_counter()
        tl = train_one_epoch_weighted(model, opt, sched, X_train, Y_train, rng, length, w_pos, w_neg)
        t_train = time.perf_counter() - t0
        lr_now = opt.param_groups[0]["lr"]
        t0 = time.perf_counter()
        vl, va, per_class, _ = evaluate(model, X_val, Y_val, length)
        t_eval = time.perf_counter() - t0
        rows.append([epoch, lr_now, tl, vl, va] + list(per_class) + [t_train, t_eval])
        pd.DataFrame(rows, columns=cols).to_csv(TRAINING_LOG_CSV, index=False)  # current even if the run stops
        print(f"epoch {epoch:2d} | lr {lr_now:.4e} | train loss {tl:.6f} | fold 9 loss {vl:.6f} | "
              f"fold 9 macro AUROC {va:.6f} | {t_train:.1f} s + {t_eval:.1f} s", flush=True)
        if not (math.isfinite(tl) and math.isfinite(vl)):
            fail(f"Non-finite loss at epoch {epoch}: train {tl!r}, fold 9 {vl!r}")
    log = pd.DataFrame(rows, columns=cols)
    if len(log) != cfg.EPOCHS or int(log["epoch"].iloc[-1]) != cfg.EPOCHS:
        fail(f"Training stopped after {len(log)} epochs, expected {cfg.EPOCHS}")

    # Save the epoch-50 model with its source record.
    train_ids = sorted(int(i) for i in train[cfg.ID_COLUMN])
    torch.save({"state_dict": model.state_dict(), "train_ecg_ids": train_ids, "n_train": len(train_ids),
                "cohort_file": str(cfg.CNN2_COHORT_CSV), "scaler_mean": mean, "scaler_sd": sd,
                "script": SCRIPT_NAME, "epochs": cfg.EPOCHS, "torch_threads": torch.get_num_threads(),
                "class_weight": cfg.CNN2_CLASS_WEIGHT, "pos_weight": w_pos, "neg_weight": w_neg}, MODEL_PT)
    write_note(MODEL_PT, f"fcn_wang weights after epoch {cfg.EPOCHS} (no checkpoint selection), trained from scratch on "
                         f"folds {cfg.TRAIN_FOLDS} of the Run 2 cohort with class-weighted BCE ({cfg.CNN2_CLASS_WEIGHT}). "
                         f"torch.save dict: state_dict, train_ecg_ids (sorted, {len(train_ids)}), n_train, cohort_file, "
                         f"scaler_mean, scaler_sd, script, epochs, torch_threads, class_weight, pos_weight, neg_weight "
                         f"(lists in OUTCOMES order). Load with torch.load(weights_only=True).",
               [f"n_train: {len(train_ids)}", f"scaler_mean: {mean!r}", f"scaler_sd: {sd!r}", weight_line])
    write_csv(log, TRAINING_LOG_CSV,
              f"One row per epoch: learning rate after the epoch, mean training BCE loss (class-weighted, "
              f"{cfg.CNN2_CLASS_WEIGHT}), fold {cfg.VALIDATION_FOLD} BCE loss (unweighted) over all windows, fold {cfg.VALIDATION_FOLD} macro AUROC (mean of the 5 class AUROCs, max "
              f"aggregation over stride-{cfg.WINDOW_STRIDE} windows) and per-class AUROC, train and eval seconds. "
              f"Fold {cfg.VALIDATION_FOLD} is logged only; no early stopping, epoch {cfg.EPOCHS} model kept.")

    # Fold 9: probabilities (max aggregation), thresholds, metrics.
    _, _, _, scores = evaluate(model, X_val, Y_val, length)
    val_probs = probs_frame(scores)
    val_pred = predictions_table(val, val_probs)
    thr_table, thresholds = fold9_thresholds(val, val_probs)
    m9 = metrics_table(val, val_probs, thresholds)
    write_csv(val_pred, FOLD9_PRED_CSV,
              f"Fold {cfg.VALIDATION_FOLD} (validation) predicted probabilities from the epoch-{cfg.EPOCHS} model, one row "
              f"per ECG: ecg_id, patient_id, sex (0 = male, 1 = female), age_band, the 5 true labels, prob_<superclass> "
              f"(element-wise max of sigmoid outputs over stride-{cfg.WINDOW_STRIDE} windows).",
              [f"ECGs: {len(val_pred)}"])
    write_csv(thr_table, THRESHOLDS_CSV,
              f"Youden threshold per superclass on fold {cfg.VALIDATION_FOLD}: the predicted probability that maximises "
              f"sensitivity + specificity - 1 on the fold {cfg.VALIDATION_FOLD} ROC curve (all distinct probabilities "
              f"considered). If several tie, the highest is taken; n_thresholds_tied gives the number tied. A record is "
              f"positive if prob >= threshold.")
    write_csv(m9, METRICS9_CSV,
              f"Fold {cfg.VALIDATION_FOLD} metrics per superclass: AUROC, AUPRC (average precision), and at the fold "
              f"{cfg.VALIDATION_FOLD} Youden threshold: sensitivity, specificity, TP, FP, TN, FN. Macro row: unweighted "
              f"mean of the 5 AUROCs and of the 5 AUPRCs; other macro cells empty.", [f"ECGs: {len(val)}"])

    total = time.perf_counter() - started[1]
    lines = header_lines(started[0], f"validation-only (fold {cfg.TEST_FOLD} not loaded)") + [
        "", "SETTINGS"] + settings_lines() + [
        "", f"Training rows (folds {cfg.TRAIN_FOLDS}): {len(train)}; stored in model_final.pt: n_train {len(train_ids)}",
        f"Validation rows (fold {cfg.VALIDATION_FOLD}): {len(val)}",
        f"Test rows (fold {cfg.TEST_FOLD}): not loaded (validation-only)",
        f"Patient separation checked over folds {sorted(df[cfg.FOLD_COLUMN].unique().tolist())}: no patient_id in two folds",
        f"Scaler (folds {cfg.TRAIN_FOLDS}, recomputed from Run 2): mean {mean!r}, SD {sd!r}",
        weight_line + "; stored in model_final.pt",
        "Training loss: BCE weighted per element (y * pos + (1 - y) * neg); fold 9 loss in the log: unweighted",
        "", "TIMINGS (seconds)",
        f"  data loading: {load_s:.1f}",
        f"  training, total over {cfg.EPOCHS} epochs: {log['train_seconds'].sum():.1f}",
        f"  fold {cfg.VALIDATION_FOLD} evaluation, total over {cfg.EPOCHS} epochs: {log['eval_seconds'].sum():.1f}",
        f"  total (validation-only): {total:.1f}",
        "", f"TRAINING LOG, last 5 epochs", table_text(log.tail(5)),
        "", f"THRESHOLDS (Youden, fold {cfg.VALIDATION_FOLD})", table_text(thr_table),
        "", f"METRICS, FOLD {cfg.VALIDATION_FOLD} (validation)", table_text(m9),
        "", f"FOLD {cfg.TEST_FOLD}: not loaded, not scored (validation-only run)."]
    RESULTS_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def run_full(started):
    for p in [MODEL_PT, FOLD9_PRED_CSV, THRESHOLDS_CSV, METRICS9_CSV, TRAINING_LOG_CSV, RESULTS_TXT]:
        if not p.exists():
            fail(f"Run with --validation-only first; missing {p.name}")
    df = load_cohort(drop_test=False)
    train, val, X_train, X_val, mean, sd, load_s = load_train_val(df)

    # Saved model source checks, before predicting anything.
    saved = torch.load(MODEL_PT, map_location="cpu", weights_only=True)
    train_ids = sorted(int(i) for i in train[cfg.ID_COLUMN])
    checks = []
    if saved.get("script") != SCRIPT_NAME:
        fail(f"model_final.pt was not written by {SCRIPT_NAME} (stored script {saved.get('script')!r})")
    checks.append(f"stored script name: {saved['script']} (OK)")
    if list(saved.get("train_ecg_ids", [])) != train_ids or saved.get("n_train") != len(train_ids):
        fail("Stored training ecg_ids differ from folds 1 to 8 of run2.csv")
    checks.append(f"stored training ecg_ids equal folds {cfg.TRAIN_FOLDS} of run2.csv exactly (n_train {saved['n_train']}) (OK)")
    if saved.get("scaler_mean") != mean or saved.get("scaler_sd") != sd:
        fail(f"Stored scaler ({saved.get('scaler_mean')!r}, {saved.get('scaler_sd')!r}) differs from recomputed ({mean!r}, {sd!r})")
    checks.append(f"stored mean and SD equal those recomputed from the Run 2 training folds: {mean!r}, {sd!r} (OK)")
    checks.append(source_guard(MODEL_PT, saved, train))

    set_seeds()
    model = FcnWang(cfg.CNN_LEADS, len(cfg.OUTCOMES))
    model.load_state_dict(saved["state_dict"])
    length = X_train.shape[2]
    del X_train

    # Fold 9 must equal the validation-only files exactly.
    Y_val = val[cfg.OUTCOMES].to_numpy(dtype=np.int64)
    _, _, _, scores = evaluate(model, X_val, Y_val, length)
    val_probs = probs_frame(scores)
    val_pred = predictions_table(val, val_probs)
    thr_table, thresholds = fold9_thresholds(val, val_probs)
    old_pred = pd.read_csv(FOLD9_PRED_CSV, float_precision="round_trip")
    old_thr = pd.read_csv(THRESHOLDS_CSV, float_precision="round_trip")
    if not (old_pred[cfg.ID_COLUMN].equals(val_pred[cfg.ID_COLUMN])
            and np.array_equal(old_pred[PROB_COLUMNS].to_numpy(), val_pred[PROB_COLUMNS].to_numpy())):
        n_diff = int((old_pred[PROB_COLUMNS].to_numpy() != val_pred[PROB_COLUMNS].to_numpy()).sum()) \
            if len(old_pred) == len(val_pred) else -1
        fail(f"Recomputed fold 9 probabilities differ from fold9_predictions.csv ({n_diff} values differ)")
    checks.append(f"fold {cfg.VALIDATION_FOLD} probabilities equal fold9_predictions.csv exactly (OK)")
    if not np.array_equal(old_thr["threshold"].to_numpy(), thr_table["threshold"].to_numpy()):
        fail("Recomputed fold 9 thresholds differ from thresholds.csv")
    checks.append(f"fold {cfg.VALIDATION_FOLD} thresholds equal thresholds.csv exactly (OK)")
    for line in checks:
        print("Check: " + line, flush=True)

    # Fold 10, once. Predictions written first.
    test = fold_frame(df, [cfg.TEST_FOLD])
    X_test = read_signals(test, "test")
    apply_scaler(X_test, mean, sd)
    Y_test = test[cfg.OUTCOMES].to_numpy(dtype=np.int64)
    _, _, _, tscores = evaluate(model, X_test, Y_test, length)
    test_probs = probs_frame(tscores)
    test_pred = predictions_table(test, test_probs)
    write_csv(test_pred, FOLD10_PRED_CSV,
              f"Fold {cfg.TEST_FOLD} (test) predicted probabilities, evaluated once, one row per ECG: ecg_id, patient_id, "
              f"sex (0 = male, 1 = female), age_band, the 5 true labels, prob_<superclass> (max over windows).",
              [f"ECGs: {len(test_pred)}"] + [f"Positives {c}: {int(test[c].sum())}" for c in cfg.OUTCOMES])
    m10 = metrics_table(test, test_probs, thresholds)
    write_csv(m10, METRICS10_CSV,
              f"Fold {cfg.TEST_FOLD} (test) metrics per superclass, evaluated once: AUROC, AUPRC (average precision), and "
              f"at the fold {cfg.VALIDATION_FOLD} Youden thresholds: sensitivity, specificity, TP, FP, TN, FN. Macro row: "
              f"unweighted mean of the 5 AUROCs and of the 5 AUPRCs.", [f"ECGs: {len(test)}"])
    pngs = plot_curves(test, test_probs, thresholds)
    for p in pngs:
        kind = "ROC curve" if p.name.startswith("roc_") else "precision-recall curve (prevalence dashed)"
        write_note(p, f"{p.stem.split('_', 1)[1]}: {kind}, fold {cfg.TEST_FOLD}, with the fold {cfg.VALIDATION_FOLD} "
                      f"threshold (plot_curves copied unchanged from 04_run2_lasso.py).")

    lines = ["", "=" * 80] + header_lines(started[0], f"full (fold {cfg.TEST_FOLD} evaluated once; no retraining)") + [
        f"Model loaded: {MODEL_REL} (stored training count n_train {saved['n_train']})"] + \
        [f"Check: {c}" for c in checks] + [
        f"Test rows (fold {cfg.TEST_FOLD}): {len(test)}",
        f"Patients shared between test fold and other folds: "
        f"{len(set(test[cfg.PATIENT_COLUMN]) & set(df[df[cfg.FOLD_COLUMN] != cfg.TEST_FOLD][cfg.PATIENT_COLUMN]))}",
        f"Curves written: {len(pngs)} PNG files",
        f"Full-run time: {time.perf_counter() - started[1]:.1f} s",
        "", f"METRICS, FOLD {cfg.TEST_FOLD} (test, evaluated once, at fold {cfg.VALIDATION_FOLD} thresholds)",
        table_text(m10)]
    with open(RESULTS_TXT, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(mode):
    started = (datetime.datetime.now(), time.perf_counter())
    print(f"Run 2, Model 3 CNN: {mode}", flush=True)
    if FOLD10_PRED_CSV.exists():
        fail(f"{FOLD10_PRED_CSV} already exists: fold {cfg.TEST_FOLD} has been evaluated. Not re-running.")
    torch.set_num_threads(cfg.CNN2_TORCH_THREADS)
    if mode == "time":
        time_only()
        return
    with KeepAwake():
        if mode == "validation":
            run_validation(started)
        else:
            run_full(started)
    print(f"\nOutputs in {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--time-only", action="store_true",
                       help="time one epoch and one fold 9 evaluation (folds 1 to 9 only); writes nothing")
    group.add_argument("--validation-only", action="store_true",
                       help="train 50 epochs on folds 1 to 8, write fold 9 outputs; fold 10 discarded after reading")
    args = parser.parse_args()
    try:
        main("time" if args.time_only else "validation" if args.validation_only else "full")
    except (Cnn2Error, run1.CnnError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
