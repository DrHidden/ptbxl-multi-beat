#!/usr/bin/env python3
"""Run 2, Layer 2, POST HOC: the sex gap of the baseline model on fold 10.

Purpose : descriptive, post hoc. Per-class and macro AUROC and AUPRC of the Run 2 baseline (plain
          logistic regression on the four printout features) in women and in men on fold 10, and
          the women minus men gap, by exactly the Layer 2 method of 14_layer2.py. This model was
          not in the pre-specified Layer 2 plan, so nothing here is primary and no multiplicity
          correction is applied (config.POSTHOC_STATUS).
Method  : nothing is retrained and fold 10 is not re-evaluated. The baseline's saved fold 10
          probabilities are read as they are, and the patient-level resamples that 13_bootstrap.py
          drew (config.LAYER2_RESAMPLES: 10,000, seed 50, patients drawn within each sex) are
          reused unchanged. The metric, interval and table functions are imported from 13 and 14
          rather than copied, so these numbers come from the same code as layer2_sex_gap.csv.
Inputs  : fold10_predictions.csv and metrics_fold10.csv of config.POSTHOC_BASELINE_MODEL and of
          config.POSTHOC_CHECK_MODEL; config.LAYER2_RESAMPLES; results/bootstrap/layer2_selection.csv;
          config.POSTHOC_CHECK_SOURCE. Settings from scripts/config.py (sections 6, 18, 19 and 25).
Outputs : in config.POSTHOC_OUTPUT_DIR (results/layer2/): config.POSTHOC_SEX_CSV,
          config.POSTHOC_GAP_CSV, a .txt note for each, and config.POSTHOC_RESULTS_TXT.
          Stops if any target already exists.
Usage   : .venv\\Scripts\\python.exe scripts/24_layer2_baseline_sex_gap_posthoc.py
Rules   : - No resample is drawn here. The gap must rest on the same patient draws as every other
            Layer 2 interval, so the saved file is read and its seed, fold, shape, patient list and
            sex list are checked against the predictions (13_bootstrap.py l.149 to 160; the checks
            of 14_layer2.py l.116 to 139, reused by import).
          - Fold 10 is read, never re-evaluated: the probabilities come from the saved
            fold10_predictions.csv of each model (CLAUDE.md: fold 10 is evaluated once per model).
          - The whole-cohort full-fold metrics must equal each model's metrics_fold10.csv exactly,
            and the recomputed XGBoost gaps must equal config.POSTHOC_CHECK_SOURCE exactly, before
            anything is written. Either mismatch would mean this script is not running the Layer 2
            method, so the baseline numbers could not be compared with the published ones.
          - primary is False on every row (config.POSTHOC_PRIMARY), because this is post hoc.
          - No per-ECG value is printed or written; every output is an aggregate.
          - No existing file is changed and nothing is downloaded.
"""
import datetime
import importlib.util
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg  # all settings; this script defines none of its own

# Shared functions of 13 (metrics, macro, percentile interval, keep-awake) and of 14 (resample
# checks, group and gap tables). Both guard their main code with __name__ == "__main__", so
# importing them runs nothing and writes nothing.
_s13 = importlib.util.spec_from_file_location("boot13", Path(__file__).with_name("13_bootstrap.py"))
boot = importlib.util.module_from_spec(_s13)
_s13.loader.exec_module(boot)
_s14 = importlib.util.spec_from_file_location("layer2_14", Path(__file__).with_name("14_layer2.py"))
lay2 = importlib.util.module_from_spec(_s14)
_s14.loader.exec_module(lay2)

SCRIPT = "scripts/24_layer2_baseline_sex_gap_posthoc.py"
OUT = cfg.POSTHOC_OUTPUT_DIR
FOLD = cfg.LAYER2_FOLD                      # fold 10, the reported fold (section 19)
BASELINE, BASE_DIR = cfg.POSTHOC_BASELINE_MODEL
CHECK, CHECK_DIR = cfg.POSTHOC_CHECK_MODEL
MODELS = [BASELINE, CHECK]                  # model axis order of P, full and bt, everywhere below
# Column lists, classes, metrics and sex codes come from 14, so they cannot drift apart from it.
CLASSES, METRICS = lay2.CLASSES, lay2.METRICS
KEY_COLUMNS, PROB_COLUMNS = lay2.KEY_COLUMNS, lay2.PROB_COLUMNS
AGE_COLUMN = lay2.AGE_COLUMN
WOMEN, MEN = lay2.WOMEN, lay2.MEN
NOTE = {name: Path(name).with_suffix(".txt").name for name in (cfg.POSTHOC_SEX_CSV, cfg.POSTHOC_GAP_CSV)}
TARGETS = [cfg.POSTHOC_SEX_CSV, NOTE[cfg.POSTHOC_SEX_CSV], cfg.POSTHOC_GAP_CSV,
           NOTE[cfg.POSTHOC_GAP_CSV], cfg.POSTHOC_RESULTS_TXT]
# Settings lines of 14 that describe the shared method and so must be repeated word for word here.
# Its Models, Primary, Age bands and Status lines are left out: they describe the pre-specified
# Layer 2 run, not this one, and this script writes its own in their place.
REUSED_LABELS = ["Fold", "Sex", "Resamples", "Interval", "Undefined metric", "AUROC", "AUPRC"]
GAP_COLUMNS = ("Columns           : model; class (5 superclasses and macro); metric; gap (women minus men, full "
               "fold); ci_low, ci_high (gap computed within each resample); n_skipped; flag; primary (False on "
               "every row: this analysis is post hoc)")


class PostHocError(Exception):
    pass


def fail(msg):
    raise PostHocError(msg)


def rel(p):
    return lay2.rel(p)


def header(started):
    # Same two lines as 13 and 14, with this script's name and the versions actually used.
    return [f"Date run: {started:%Y-%m-%d %H:%M:%S}",
            f"Script: {SCRIPT} (Python {platform.python_version()}, numpy {np.__version__}, "
            f"pandas {pd.__version__}, scikit-learn {sklearn.__version__}, joblib {joblib.__version__})"]


# ---------------------------------------------------------------- step 1: inputs
def load_predictions():
    # Same checks as 14_layer2.py l.84 to 113, which cannot be reused directly because it reads
    # cfg.LAYER2_MODELS (XGBoost and CNN) and so cannot load the baseline.
    frames, probs, mets = {}, {}, {}
    for name, folder in (cfg.POSTHOC_BASELINE_MODEL, cfg.POSTHOC_CHECK_MODEL):
        pp, mp = folder / f"fold{FOLD}_predictions.csv", folder / f"metrics_fold{FOLD}.csv"
        for p in (pp, mp):
            if not p.exists():
                fail(f"{name}: missing {rel(p)}")
        pred = pd.read_csv(pp, float_precision="round_trip")
        missing = [c for c in KEY_COLUMNS + PROB_COLUMNS if c not in pred.columns]
        if missing:
            fail(f"{name}: {rel(pp)} lacks {missing}")
        if pred[KEY_COLUMNS + PROB_COLUMNS].isna().any().any():
            fail(f"{name}: missing values in {rel(pp)}")
        frames[name] = pred[KEY_COLUMNS].reset_index(drop=True)
        probs[name] = pred[PROB_COLUMNS].to_numpy(dtype=float)
        mets[name] = pd.read_csv(mp, float_precision="round_trip").set_index("superclass")
    ref = frames[BASELINE]
    # The two files must describe the same ECGs in the same order: the resamples are row indices.
    for col in KEY_COLUMNS:
        if not frames[CHECK][col].equals(ref[col]):
            fail(f"Column {col} (values or order) differs between {BASELINE} and {CHECK}")
    if ref[cfg.ID_COLUMN].duplicated().any():
        fail(f"duplicated {cfg.ID_COLUMN} in the fold {FOLD} predictions")
    bad_bands = sorted(set(ref[AGE_COLUMN]) - set(cfg.LAYER2_AGE_BANDS))
    if bad_bands:
        fail(f"age_band values not in config.AGE_BANDS: {bad_bands}")
    if not set(ref[cfg.SEX_COLUMN].unique()) <= {WOMEN, MEN}:
        fail(f"sex values outside {[WOMEN, MEN]} (config.SEX_CODING)")
    if (ref.groupby(cfg.PATIENT_COLUMN)[cfg.SEX_COLUMN].nunique() != 1).any():
        fail("a patient has more than one sex value")
    P = np.stack([probs[m] for m in MODELS])                     # models x ECGs x classes
    return ref, P, mets


def check_full_fold(P, Y, mets):
    # Step 5 of 14: the whole-cohort full-fold metrics must reproduce each published
    # metrics_fold10.csv exactly, otherwise the probabilities or the metric code are not the ones
    # the reported results came from.
    whole = boot.class_metrics(Y, P)
    bad = []
    for mi, m in enumerate(MODELS):
        for k, met in enumerate(METRICS):
            for ci, c in enumerate(CLASSES):
                if not whole[mi, ci, k] == mets[m].loc[c, met]:
                    bad.append(f"{m} {c} {met}: {whole[mi, ci, k]!r} vs {mets[m].loc[c, met]!r}")
            mv = boot.macro(whole[mi, :, k])
            if not mv == mets[m].loc["macro", met]:
                bad.append(f"{m} macro {met}: {mv!r} vs {mets[m].loc['macro', met]!r}")
    if bad:
        fail(f"whole-cohort full-fold metrics differ from metrics_fold{FOLD}.csv: " + "; ".join(bad))
    n = len(MODELS) * 2 * (len(CLASSES) + 1)
    return (f"Step 2: whole-cohort full-fold AUROC and AUPRC of {' and '.join(MODELS)} equal "
            f"metrics_fold{FOLD}.csv exactly, per class and macro ({n} values) (OK)")


# ---------------------------------------------------------------- step 4: the built-in check
def check_against_stored(gap_all):
    # The XGBoost gaps recomputed here must equal the stored ones of 14 exactly. If they do not,
    # this script is not reproducing the Layer 2 method and its baseline numbers would not be
    # comparable with the published ones, so nothing is written.
    p = cfg.POSTHOC_CHECK_SOURCE
    if not p.exists():
        fail(f"missing {rel(p)}")
    stored = pd.read_csv(p, float_precision="round_trip")
    stored = stored[stored["model"] == CHECK].set_index(["class", "metric"]).sort_index()
    mine = gap_all[gap_all["model"] == CHECK].set_index(["class", "metric"]).sort_index()
    if list(stored.index) != list(mine.index):
        fail(f"{rel(p)}: {CHECK} rows are {list(stored.index)}; recomputed {list(mine.index)}")
    expected = 2 * (len(CLASSES) + 1)
    if len(mine) != expected:
        fail(f"{CHECK}: {len(mine)} gap rows, expected {expected}")
    bad = []
    for key in mine.index:
        for col in ("gap", "ci_low", "ci_high", "n_skipped", "flag"):
            a, b = mine.loc[key, col], stored.loc[key, col]
            if not a == b:
                bad.append(f"{key[0]} {key[1]} {col}: {a!r} vs {b!r}")
    if bad:
        fail(f"recomputed {CHECK} gaps differ from {rel(p)}: " + "; ".join(bad))
    m = mine.loc[(cfg.LAYER2_PRIMARY[0], cfg.LAYER2_PRIMARY[1])]
    return (f"Step 4: the {CHECK} gaps recomputed by this script equal {rel(p)} exactly "
            f"({expected} rows x gap, ci_low, ci_high, n_skipped, flag), including macro AUROC "
            f"{m['gap']:.3f} ({m['ci_low']:.3f} to {m['ci_high']:.3f}) (OK)")


# ---------------------------------------------------------------- notes
def settings_lines():
    reused = lay2.settings_lines()
    # A label that 14 no longer writes would silently drop a setting from these notes.
    for label in REUSED_LABELS:
        if not any(line.split(":")[0].strip() == label for line in reused):
            fail(f"14_layer2.py settings no longer has a '{label}' line; the notes would lose it")
    kept = [line for line in reused if line.split(":")[0].strip() in REUSED_LABELS]
    return [f"Status            : {cfg.POSTHOC_STATUS}",
            f"Model             : {BASELINE} ({rel(BASE_DIR)}); post hoc, not one of the pre-specified Layer 2 "
            f"models in config.LAYER2_MODELS",
            f"Predictions       : {rel(BASE_DIR / f'fold{FOLD}_predictions.csv')}, written by the single fold "
            f"{FOLD} evaluation; read as they are, nothing retrained and fold {FOLD} not re-evaluated",
            "Primary           : none; the primary column is False on every row (config.POSTHOC_PRIMARY)",
            "Multiplicity      : no correction; the intervals are not adjusted for the number of classes, "
            "metrics or models",
            f"Check             : the {CHECK} gaps were recomputed by this script and equal "
            f"{rel(cfg.POSTHOC_CHECK_SOURCE)} exactly before these outputs were written",
            "Method            : the metric, interval and table functions of scripts/13_bootstrap.py and "
            "scripts/14_layer2.py, imported and not copied, so the settings below are 14's own:",
            *kept]


# ---------------------------------------------------------------- main
def main():
    started = datetime.datetime.now()
    t0 = time.perf_counter()
    # Step 0: never overwrite an existing fold 10 output (CLAUDE.md).
    for t in TARGETS:
        if (OUT / t).exists():
            fail(f"{rel(OUT / t)} already exists; not overwritten")
    # The selection check of 14 reads its own MODELS, so it runs before the model axis is swapped.
    checks = [lay2.check_selection()]
    print(checks[-1], flush=True)
    # 14's group_table and gap_table read the module-level MODELS of 14 to label and index the
    # model axis. Setting it here lets both functions be reused as they are instead of copied
    # (Pauleen, 2026-12-03). This changes the imported module in memory only; scripts/14_layer2.py
    # is untouched, and its own run sets MODELS from config.LAYER2_MODELS at its line 43.
    lay2.MODELS = MODELS

    # Step 1: the saved fold 10 predictions of the baseline and of the check model.
    ref, P, mets = load_predictions()
    Y = ref[CLASSES].to_numpy()
    sex = ref[cfg.SEX_COLUMN].to_numpy()
    band = ref[AGE_COLUMN].to_numpy()
    checks.append(f"Step 1: fold {FOLD} predictions of {' and '.join(MODELS)}: {', '.join(KEY_COLUMNS)} identical "
                  f"(values and order); age_band values within config.AGE_BANDS; every patient has one sex (OK). "
                  f"{len(ref)} ECGs, {ref[cfg.PATIENT_COLUMN].nunique()} patients")
    print(checks[-1], flush=True)

    # Step 2: the published fold 10 metrics must come back exactly.
    checks.append(check_full_fold(P, Y, mets))
    print(checks[-1], flush=True)

    # Step 3: the saved resamples of 13, reused unchanged; 14's own loader does the checks.
    draws, pid, order, starts, counts, msg = lay2.load_resamples(ref)
    checks.append(msg.replace("Step 1:", "Step 3:"))
    print(checks[-1], flush=True)

    # Step 4: metrics within each sex, full fold and in every resample, then the tables of 14.
    full = lay2.group_metrics(Y, P, sex, band)                   # groups x models x classes x 2
    t = time.perf_counter()
    bt = lay2.boot_metrics(draws, Y, P, sex, band, order, starts, counts)
    t_boot = time.perf_counter() - t
    print(f"Resample metrics: {t_boot:.1f} s", flush=True)
    sex_all = lay2.group_table("sex", ref, full, bt)
    gap_all = lay2.gap_table(full, bt)
    checks.append(check_against_stored(gap_all))
    print(checks[-1], flush=True)

    # Step 5: keep the baseline rows only, and mark every row as not primary (post hoc).
    sex_t = sex_all[sex_all["model"] == BASELINE].reset_index(drop=True).copy()
    gap_t = gap_all[gap_all["model"] == BASELINE].reset_index(drop=True).copy()
    gap_t["primary"] = cfg.POSTHOC_PRIMARY
    expected_sex = 2 * (len(CLASSES) + 1)                        # two sexes x (5 classes + macro)
    expected_gap = 2 * (len(CLASSES) + 1)                        # two metrics x (5 classes + macro)
    if len(sex_t) != expected_sex or len(gap_t) != expected_gap:
        fail(f"baseline rows: {len(sex_t)} by sex and {len(gap_t)} gaps; expected {expected_sex} and {expected_gap}")

    OUT.mkdir(parents=True, exist_ok=True)
    sex_t.to_csv(OUT / cfg.POSTHOC_SEX_CSV, index=False)
    gap_t.to_csv(OUT / cfg.POSTHOC_GAP_CSV, index=False)
    elapsed = time.perf_counter() - t0

    # Step 6: a note for each CSV, then the full log.
    lay2.write_text(OUT / NOTE[cfg.POSTHOC_SEX_CSV], [
        f"{cfg.POSTHOC_SEX_CSV}: POST HOC. {BASELINE} AUROC and AUPRC by sex, fold {FOLD}, with 95% "
        f"patient-level bootstrap intervals",
        *header(started), cfg.POSTHOC_STATUS, lay2.PREVALENCE,
        lay2.table_cols("sex (code and label)"), *settings_lines()])
    lay2.write_text(OUT / NOTE[cfg.POSTHOC_GAP_CSV], [
        f"{cfg.POSTHOC_GAP_CSV}: POST HOC. {BASELINE} sex gap (women minus men), fold {FOLD}, with 95% "
        f"patient-level bootstrap intervals",
        *header(started), cfg.POSTHOC_STATUS, lay2.PREVALENCE, GAP_COLUMNS, *settings_lines()])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        lines = [f"Run 2 Layer 2, POST HOC: {BASELINE} sex gap, fold {FOLD}", *header(started),
                 f"Run time: {elapsed:.1f} s (resample metrics {t_boot:.1f} s)", "", "SETTINGS",
                 *settings_lines(), "", "CHECKS", *checks, "",
                 f"SEX GAP ({cfg.POSTHOC_GAP_CSV})", gap_t.to_string(index=False), "",
                 f"BY SEX ({cfg.POSTHOC_SEX_CSV})", sex_t.to_string(index=False)]
    lay2.write_text(OUT / cfg.POSTHOC_RESULTS_TXT, lines)
    print(f"Run time: {elapsed:.1f} s", flush=True)


if __name__ == "__main__":
    try:
        with boot.KeepAwake():
            main()
    except (PostHocError, lay2.Layer2Error, boot.BootError) as e:
        print(f"STOPPED: {e}", flush=True)
        sys.exit(1)
