#!/usr/bin/env python3
"""Run 2, POST HOC: the paired AUROC difference between XGBoost and the CNN on fold 10.

Purpose : descriptive, post hoc. AUROC of XGBoost minus AUROC of the CNN on fold 10, macro and per
          class, with a 95% patient-level bootstrap interval and a two-sided bootstrap p-value. The
          macro row is the comparison of interest; the five class rows are descriptive and carry no
          multiplicity correction. Not pre-specified (config.PAIRED_STATUS).
Method  : nothing is retrained, fold 10 is not re-evaluated and no resample is drawn. Both models'
          saved fold 10 probabilities are read as they are, and the patient-level resamples of
          13_bootstrap.py (config.PAIRED_RESAMPLES: 10,000, seed 50, patients drawn within each sex)
          are reused unchanged. The difference is paired: in every resample both models are scored
          on the same drawn patients, and the difference is taken inside that resample, so the
          interval and the p-value account for the correlation between the two models.
Inputs  : fold10_predictions.csv and metrics_fold10.csv of both models in config.PAIRED_MODELS (read
          through the loader of 13, which reads every model of config.BOOT_MODELS);
          config.PAIRED_RESAMPLES; results/bootstrap/layer2_selection.csv. Settings from
          scripts/config.py (sections 18, 19 and 26).
Outputs : in config.PAIRED_OUTPUT_DIR (results/bootstrap/): config.PAIRED_CSV, a .txt note for it,
          and config.PAIRED_RESULTS_TXT. Stops if any target already exists.
Usage   : .venv\\Scripts\\python.exe scripts/25_xgb_vs_cnn_fold10_posthoc.py
Rules   : - No resample is drawn here. The comparison must rest on the same patient draws as every
            other fold 10 interval, so the saved file is read and its seed, fold, shape, patient
            list and sex list are checked against the predictions (13_bootstrap.py l.149 to 160;
            the checks of 14_layer2.py l.116 to 139, reused by import).
          - Fold 10 is read, never re-evaluated: the probabilities come from the saved
            fold10_predictions.csv of each model (CLAUDE.md: fold 10 is evaluated once per model).
          - The full-fold AUROC and AUPRC of both models must equal their metrics_fold10.csv
            exactly before anything is written. A mismatch would mean the probabilities or the
            metric code are not the ones the reported results came from.
          - The p-value follows config.PAIRED_P_RULE exactly: ties count in both tails, the value
            is capped at 1, and a row with an empty tail is marked p_at_floor instead of being
            reported as zero. It inverts the percentile interval and is not a null-centred test,
            so the 95% interval is the primary summary.
          - No per-ECG value is printed or written; every output is an aggregate.
          - No existing file is changed and nothing is downloaded.
"""
import datetime
import platform
import sys
import time
from pathlib import Path

import importlib.util
import joblib
import numpy as np
import pandas as pd
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg  # all settings; this script defines none of its own

# Shared functions of 13 (input loader, metrics, macro, resample metrics, percentile interval,
# keep-awake) and the saved-resample loader of 14. Both guard their main code with
# __name__ == "__main__", so importing them runs nothing and writes nothing.
_s13 = importlib.util.spec_from_file_location("boot13", Path(__file__).with_name("13_bootstrap.py"))
boot = importlib.util.module_from_spec(_s13)
_s13.loader.exec_module(boot)
_s14 = importlib.util.spec_from_file_location("layer2_14", Path(__file__).with_name("14_layer2.py"))
lay2 = importlib.util.module_from_spec(_s14)
_s14.loader.exec_module(lay2)

SCRIPT = "scripts/25_xgb_vs_cnn_fold10_posthoc.py"
OUT = cfg.PAIRED_OUTPUT_DIR
FOLD = cfg.PAIRED_FOLD
A, A_DIR = cfg.PAIRED_MODELS[0]              # XGBoost: the left side of the difference
B, B_DIR = cfg.PAIRED_MODELS[1]              # CNN: the right side
CLASSES = list(cfg.OUTCOMES)
ROWS = CLASSES + [cfg.PAIRED_OF_INTEREST]    # five classes, then macro
METRIC = cfg.PAIRED_METRIC
TARGETS = [cfg.PAIRED_CSV, Path(cfg.PAIRED_CSV).with_suffix(".txt").name, cfg.PAIRED_RESULTS_TXT]
# Settings lines of 13 that describe the shared resampling method, repeated word for word. Its
# Models line lists all four Layer 1 models, so this script writes its own in its place.
REUSED_LABELS = ["Resamples", "Unit", "Strata", "Interval", "Undefined metric", "AUROC", "AUPRC"]


class PairedError(Exception):
    pass


def fail(msg):
    raise PairedError(msg)


def rel(p):
    return boot.rel(p)


def header(started):
    # Same two lines as 13, 14 and 24, with this script's name and the versions actually used.
    return [f"Date run: {started:%Y-%m-%d %H:%M:%S}",
            f"Script: {SCRIPT} (Python {platform.python_version()}, numpy {np.__version__}, "
            f"pandas {pd.__version__}, scikit-learn {sklearn.__version__}, joblib {joblib.__version__})"]


# ---------------------------------------------------------------- step 1: inputs
def load_pair():
    # boot.load_fold reads every model of config.BOOT_MODELS with its own checks (columns present,
    # no missing values, key columns identical across models, no duplicate ecg_id, one sex per
    # patient, labels 0/1). Only the two compared models are kept, in config.PAIRED_MODELS order,
    # so the difference is always the first minus the second.
    ref, P_all, mets = boot.load_fold(FOLD)
    idx = []
    for name, folder in cfg.PAIRED_MODELS:
        if (name, folder) not in cfg.BOOT_MODELS:
            fail(f"{name}: not in config.BOOT_MODELS, so 13_bootstrap.py did not load it")
        idx.append(boot.MODELS.index(name))
    P = P_all[idx]                                       # 2 x ECGs x classes, A first then B
    return ref, P, {A: mets[A], B: mets[B]}


def check_full_fold(Y, P, mets):
    # The full-fold metrics must reproduce both published metrics_fold10.csv exactly. AUPRC is
    # computed by the same call, so it is checked too even though only AUROC is compared.
    full = boot.class_metrics(Y, P)                      # 2 x classes x 2 (AUROC, AUPRC)
    bad = []
    for mi, m in enumerate([A, B]):
        for k, met in enumerate(boot.METRICS):
            for ci, c in enumerate(CLASSES):
                if not full[mi, ci, k] == mets[m].loc[c, met]:
                    bad.append(f"{m} {c} {met}: {full[mi, ci, k]!r} vs {mets[m].loc[c, met]!r}")
            mv = boot.macro(full[mi, :, k])
            if not mv == mets[m].loc["macro", met]:
                bad.append(f"{m} macro {met}: {mv!r} vs {mets[m].loc['macro', met]!r}")
    if bad:
        fail(f"full-fold metrics differ from metrics_fold{FOLD}.csv: " + "; ".join(bad))
    n = 2 * 2 * (len(CLASSES) + 1)
    return full, (f"Step 2: full-fold AUROC and AUPRC of {A} and {B} equal metrics_fold{FOLD}.csv exactly, "
                  f"per class and macro ({n} values) (OK)")


# ---------------------------------------------------------------- step 4: differences and p-value
def differences(full, bt, k):
    # Per class, the difference within each resample; for macro, each model's macro is formed first
    # (boot.macro, the unweighted mean of the five classes, as in 13 and 14) and then subtracted,
    # so macro is not the mean of the class differences when a class is undefined somewhere.
    out = {}
    for ci, c in enumerate(CLASSES):
        out[c] = (full[0, ci, k] - full[1, ci, k], bt[:, 0, ci, k] - bt[:, 1, ci, k])
    out[cfg.PAIRED_OF_INTEREST] = (boot.macro(full[0, :, k]) - boot.macro(full[1, :, k]),
                                   boot.macro(bt[:, 0, :, k]) - boot.macro(bt[:, 1, :, k]))
    return out


def p_value(d):
    # config.PAIRED_P_RULE: 2 x the smaller tail share over the defined resamples; a difference of
    # exactly 0 counts in both tails (conservative), so the value is capped at 1; an empty tail
    # would give 0, which this rule cannot support, so it is reported at the floor 2 / n instead.
    ok = d[~np.isnan(d)]
    n = int(len(ok))
    if n == 0:
        return np.nan, np.nan, False, 0
    p_min = cfg.PAIRED_P_TAILS / n
    smaller = min((ok <= 0).sum(), (ok >= 0).sum()) / n
    p = min(cfg.PAIRED_P_TAILS * smaller, 1.0)
    at_floor = bool(p < p_min)                           # true only when one tail holds no resample
    return (p_min if at_floor else float(p)), float(p_min), at_floor, n


def build_table(ref, full, bt):
    k = boot.METRICS.index(METRIC)                       # the compared metric's slot in class_metrics
    Y = ref[CLASSES].to_numpy()
    diffs = differences(full, bt, k)
    n_ecgs, n_patients = len(ref), int(ref[cfg.PATIENT_COLUMN].nunique())
    rows = []
    for c in ROWS:
        point, d = diffs[c]
        lo, hi, n_skip, flag = boot.interval(d)          # percentile interval of 13, over the defined ones
        p, p_min, at_floor, n_def = p_value(d)
        pos = int(Y[:, CLASSES.index(c)].sum()) if c in CLASSES else np.nan
        rows.append({"class": c, "metric": METRIC,
                     f"{METRIC}_{A}": float(boot.macro(full[0, :, k]) if c not in CLASSES
                                            else full[0, CLASSES.index(c), k]),
                     f"{METRIC}_{B}": float(boot.macro(full[1, :, k]) if c not in CLASSES
                                            else full[1, CLASSES.index(c), k]),
                     "difference": float(point), "ci_low": lo, "ci_high": hi,
                     "p_value": p, "p_at_floor": at_floor, "p_min": p_min,
                     "n_resamples_defined": n_def, "n_skipped": n_skip, "flag": flag,
                     "n_ecgs": n_ecgs, "n_patients": n_patients, "positives": pos,
                     "of_interest": c == cfg.PAIRED_OF_INTEREST})
    t = pd.DataFrame(rows)
    t["positives"] = t["positives"].astype("Int64")      # empty for macro, which has no single label
    return t


# ---------------------------------------------------------------- notes
def settings_lines():
    reused = boot.settings_lines()
    # A label that 13 no longer writes would silently drop a setting from these notes.
    for label in REUSED_LABELS:
        if not any(line.split(":")[0].strip() == label for line in reused):
            fail(f"13_bootstrap.py settings no longer has a '{label}' line; the notes would lose it")
    kept = [line for line in reused if line.split(":")[0].strip() in REUSED_LABELS]
    return [f"Status            : {cfg.PAIRED_STATUS}",
            f"Comparison        : {METRIC} of {A} minus {METRIC} of {B}, fold {FOLD}, whole cohort "
            f"(config.PAIRED_MODELS order sets the direction)",
            f"Models            : {A} ({rel(A_DIR)}); {B} ({rel(B_DIR)})",
            f"Predictions       : {rel(A_DIR / f'fold{FOLD}_predictions.csv')} and "
            f"{rel(B_DIR / f'fold{FOLD}_predictions.csv')}, written by the single fold {FOLD} evaluation of each "
            f"model; read as they are, nothing retrained and fold {FOLD} not re-evaluated",
            f"Pairing           : both models are scored on the same drawn patients inside each resample and the "
            f"difference is taken there, so the interval accounts for the correlation between the two models",
            f"Resample file     : {rel(cfg.PAIRED_RESAMPLES)}, reused unchanged; no new draws",
            f"p-value           : {cfg.PAIRED_P_RULE}",
            "Multiplicity      : no correction; the five class rows are descriptive and their intervals and "
            "p-values are not adjusted for the number of classes",
            f"Of interest       : the {cfg.PAIRED_OF_INTEREST} row (of_interest = True); the class rows are "
            f"descriptive",
            "Method            : the loader, metric, macro, resample-metric and interval functions of "
            "scripts/13_bootstrap.py and the saved-resample loader of scripts/14_layer2.py, imported and not "
            "copied, so the settings below are 13's own:",
            *kept]


def columns_line():
    return ("Columns           : class (5 superclasses and macro); metric (AUROC); "
            f"{METRIC}_{A} and {METRIC}_{B} (full-fold point estimates, equal to metrics_fold10.csv); "
            "difference (first minus second, full fold); ci_low, ci_high (95% percentile interval of the "
            "difference computed within each resample); p_value, p_at_floor, p_min (the rule above); "
            "n_resamples_defined; n_skipped (resamples where the difference is undefined); flag (skipped share "
            f"> {cfg.BOOT_SKIP_FLAG}); n_ecgs, n_patients (whole fold {FOLD} cohort); positives (empty for "
            "macro); of_interest (True on the macro row only)")


# ---------------------------------------------------------------- main
def main():
    started = datetime.datetime.now()
    t0 = time.perf_counter()
    # Step 0: never overwrite an existing fold 10 output (CLAUDE.md).
    for t in TARGETS:
        if (OUT / t).exists():
            fail(f"{rel(OUT / t)} already exists; not overwritten")
    checks = [lay2.check_selection()]
    print(checks[-1], flush=True)

    # Step 1: the saved fold 10 predictions of both compared models.
    ref, P, mets = load_pair()
    Y = ref[CLASSES].to_numpy()
    checks.append(f"Step 1: fold {FOLD} predictions of {A} and {B}: {', '.join(boot.KEY_COLUMNS)} identical "
                  f"(values and order); no duplicate {cfg.ID_COLUMN}; every patient has one sex; labels 0/1 (OK). "
                  f"{len(ref)} ECGs, {ref[cfg.PATIENT_COLUMN].nunique()} patients")
    print(checks[-1], flush=True)

    # Step 2: the published fold 10 metrics must come back exactly.
    full, msg = check_full_fold(Y, P, mets)
    checks.append(msg)
    print(checks[-1], flush=True)

    # Step 3: the saved resamples of 13, reused unchanged; 14's loader does the checks.
    draws, pid, order, starts, counts, msg = lay2.load_resamples(ref)
    if len(draws) != cfg.BOOT_N:
        fail(f"{rel(cfg.PAIRED_RESAMPLES)} holds {len(draws)} draws, expected {cfg.BOOT_N}")
    checks.append(msg.replace("Step 1:", "Step 3:"))
    print(checks[-1], flush=True)

    # Step 4: both models scored in every resample, then the paired differences.
    t = time.perf_counter()
    bt = boot.boot_metrics(draws, Y, P, order, starts, counts)   # resamples x 2 models x classes x 2
    t_boot = time.perf_counter() - t
    print(f"Resample metrics: {t_boot:.1f} s", flush=True)
    table = build_table(ref, full, bt)
    if len(table) != len(ROWS):
        fail(f"{len(table)} rows, expected {len(ROWS)}")
    # The full-fold difference must equal the difference of the two published point estimates.
    k = boot.METRICS.index(METRIC)
    want = boot.macro(full[0, :, k]) - boot.macro(full[1, :, k])
    got = float(table.loc[table["class"] == cfg.PAIRED_OF_INTEREST, "difference"].iloc[0])
    if not got == want:
        fail(f"macro difference {got!r} is not {want!r}")
    checks.append(f"Step 4: the {cfg.PAIRED_OF_INTEREST} {METRIC} difference equals the difference of the two "
                  f"published {METRIC} values in metrics_fold{FOLD}.csv ({got:.6f}) (OK)")
    print(checks[-1], flush=True)

    # Step 5: the table, its note and the log.
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / cfg.PAIRED_CSV, index=False)
    elapsed = time.perf_counter() - t0
    boot.write_text(OUT / Path(cfg.PAIRED_CSV).with_suffix(".txt").name, [
        f"{cfg.PAIRED_CSV}: POST HOC. Paired {METRIC} difference, {A} minus {B}, fold {FOLD}, with 95% "
        f"patient-level bootstrap intervals and two-sided bootstrap p-values",
        *header(started), cfg.PAIRED_STATUS,
        f"Rows              : {len(ROWS)}, one per superclass ({', '.join(CLASSES)}) and one for "
        f"{cfg.PAIRED_OF_INTEREST}",
        columns_line(), *settings_lines()])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        lines = [f"Run 2, POST HOC: {A} minus {B}, paired {METRIC} difference, fold {FOLD}", *header(started),
                 f"Run time: {elapsed:.1f} s (resample metrics {t_boot:.1f} s)", "", "SETTINGS", *settings_lines(),
                 "", "CHECKS", *checks, "", f"PAIRED DIFFERENCE ({cfg.PAIRED_CSV})", table.to_string(index=False)]
    boot.write_text(OUT / cfg.PAIRED_RESULTS_TXT, lines)
    print(f"Run time: {elapsed:.1f} s", flush=True)


if __name__ == "__main__":
    try:
        with boot.KeepAwake():
            main()
    except (PairedError, lay2.Layer2Error, boot.BootError) as e:
        print(f"STOPPED: {e}", flush=True)
        sys.exit(1)
