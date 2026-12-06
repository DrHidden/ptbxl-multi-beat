#!/usr/bin/env python3
"""Run 2: Layer 2 on fold 10, by sex and by age band, for XGBoost and the CNN.

Purpose : Layer 2 analysis (working doc): the macro AUROC sex gap (women minus men) per model is
          primary; per-class results by sex, the other sex gaps and all age-band results are
          descriptive (estimates with 95% intervals, no significance testing).
Method  : reuses the shared patient-level resamples of 13 (results/bootstrap/resamples_fold10.npz);
          no new draws. In each resample, rows = all ECGs of the drawn patients, once per draw; the
          metrics are computed within each sex and each age band, and the sex gap within the same
          resample. Metrics as in 03 to 08 and 13: sklearn roc_auc_score and average_precision_score
          per class; macro = unweighted mean of the 5 classes, undefined if any class is undefined in
          that group. A metric undefined in a resample is skipped there only.
Inputs  : fold10_predictions.csv and metrics_fold10.csv of each model in config.LAYER2_MODELS;
          results/bootstrap/layer2_selection.csv; config.LAYER2_RESAMPLES. Settings from
          scripts/config.py (sections 6, 18 and 19).
Outputs : config.LAYER2_OUTPUT_DIR (results/layer2/): layer2_sex.csv, layer2_sex_gap.csv,
          layer2_age.csv, each with a .txt note, and layer2_results.txt. Stops if any target exists.
Usage   : .venv\\Scripts\\python.exe scripts/14_layer2.py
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

import config as cfg  # all settings; this script defines none of its own

# Shared functions of 13 (metric functions, resample rows, percentile interval, keep-awake); its main
# code is guarded by __name__ == "__main__" and does not run on import.
_spec = importlib.util.spec_from_file_location("boot13", Path(__file__).with_name("13_bootstrap.py"))
boot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(boot)

SCRIPT = "scripts/14_layer2.py"
OUT = cfg.LAYER2_OUTPUT_DIR
FOLD = cfg.LAYER2_FOLD
MODELS = [name for name, _ in cfg.LAYER2_MODELS]
CLASSES = list(cfg.OUTCOMES)
PROB_COLUMNS = [f"prob_{c}" for c in CLASSES]
METRICS = ["AUROC", "AUPRC"]
AGE_COLUMN = "age_band"
KEY_COLUMNS = [cfg.ID_COLUMN, cfg.PATIENT_COLUMN, cfg.SEX_COLUMN, AGE_COLUMN] + CLASSES
WOMEN, MEN = cfg.LAYER2_SEX_GAP
SEXES = [WOMEN, MEN]
# Groups, in output order: each sex, then each age band.
GROUPS = [("sex", s) for s in SEXES] + [("age_band", b) for b in cfg.LAYER2_AGE_BANDS]
TARGETS = ["layer2_sex.csv", "layer2_sex.txt", "layer2_sex_gap.csv", "layer2_sex_gap.txt",
           "layer2_age.csv", "layer2_age.txt", "layer2_results.txt"]
DESCRIPTIVE = ("Only the macro AUROC sex gap (women minus men) per model is primary. All other sex and age-band "
               "results are descriptive: estimates with 95% intervals, no significance testing.")
PREVALENCE = "AUPRC is reported with prevalence because it depends on prevalence."


class Layer2Error(Exception):
    pass


def fail(msg):
    raise Layer2Error(msg)


def rel(p):
    return p.relative_to(cfg.ROOT).as_posix()


# ---------------------------------------------------------------- step 0 and 1: inputs
def check_selection():
    p = cfg.BOOT_OUTPUT_DIR / "layer2_selection.csv"
    if not p.exists():
        fail(f"missing {rel(p)}")
    sel = pd.read_csv(p)
    chosen = sel.loc[sel["selected"].astype(bool), "candidate"].tolist()
    if chosen != ["XGBoost"] or MODELS[0] != "XGBoost":
        fail(f"{rel(p)}: selected = {chosen}; LAYER2_MODELS expects XGBoost")
    return f"Step 0: {rel(p)} has exactly one selected candidate, XGBoost, as in config.LAYER2_MODELS (OK)"


def load_inputs():
    frames, probs, mets = {}, {}, {}
    for name, folder in cfg.LAYER2_MODELS:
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
    ref = frames[MODELS[0]]
    for name in MODELS[1:]:
        for col in KEY_COLUMNS:
            if not frames[name][col].equals(ref[col]):
                fail(f"Column {col} (values or order) differs between {MODELS[0]} and {name}")
    bad_bands = sorted(set(ref[AGE_COLUMN]) - set(cfg.LAYER2_AGE_BANDS))
    if bad_bands:
        fail(f"age_band values not in config.AGE_BANDS: {bad_bands}")
    if not set(ref[cfg.SEX_COLUMN].unique()) <= set(SEXES):
        fail(f"sex values outside {SEXES}")
    if (ref.groupby(cfg.PATIENT_COLUMN)[cfg.SEX_COLUMN].nunique() != 1).any():
        fail("a patient has more than one sex value")
    P = np.stack([probs[m] for m in MODELS])                         # models x ECGs x classes
    return ref, P, mets


def load_resamples(ref):
    p = cfg.LAYER2_RESAMPLES
    if not p.exists():
        fail(f"missing {rel(p)}")
    with np.load(p) as z:
        draws, pid, psex = z["draws"], z["patient_id"], z["sex"]
        seed, fold = int(z["seed"]), int(z["fold"])
    pat = ref[[cfg.PATIENT_COLUMN, cfg.SEX_COLUMN]].drop_duplicates().sort_values(
        [cfg.SEX_COLUMN, cfg.PATIENT_COLUMN]).reset_index(drop=True)
    if seed != cfg.BOOT_SEED or fold != FOLD or draws.shape != (cfg.BOOT_N, len(pat)):
        fail(f"{rel(p)}: seed {seed}, fold {fold}, shape {draws.shape}; expected {cfg.BOOT_SEED}, {FOLD}, "
             f"({cfg.BOOT_N}, {len(pat)})")
    if not (np.array_equal(pid, pat[cfg.PATIENT_COLUMN].to_numpy())
            and np.array_equal(psex, pat[cfg.SEX_COLUMN].to_numpy())):
        fail(f"{rel(p)}: stored patient_id / sex list differs from the fold {FOLD} predictions")
    # ECG rows of each stored patient (same construction as 13).
    pos = pd.Series(np.arange(len(pid)), index=pid)
    pidx = pos.loc[ref[cfg.PATIENT_COLUMN].to_numpy()].to_numpy()
    order = np.argsort(pidx, kind="stable")
    counts = np.bincount(pidx, minlength=len(pid))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return draws, pid, order, starts, counts, (f"Step 1: resamples {rel(p)}: seed {seed}, fold {fold}, "
                                               f"{draws.shape[0]} x {draws.shape[1]}; stored patient_id and sex "
                                               f"equal the fold {FOLD} patients (OK)")


# ---------------------------------------------------------------- step 2 and 3: metrics
def group_masks(sex, band):
    return [(sex == v) if kind == "sex" else (band == v) for kind, v in GROUPS]


def group_metrics(Y, P, sex, band):
    # groups x models x classes x 2 (AUROC, AUPRC); NaN where undefined.
    return np.stack([boot.class_metrics(Y[m], P[:, m]) for m in group_masks(sex, band)])


def run_chunk(draws, Y, P, sex, band, order, starts, counts):
    out = np.empty((len(draws), len(GROUPS), P.shape[0], Y.shape[1], 2))
    for i, d in enumerate(draws):
        r = boot.resample_rows(d, order, starts, counts)
        out[i] = group_metrics(Y[r], P[:, r], sex[r], band[r])
    return out


def boot_metrics(draws, Y, P, sex, band, order, starts, counts):
    n_jobs = joblib.cpu_count() if cfg.BOOT_N_JOBS == -1 else cfg.BOOT_N_JOBS
    chunks = np.array_split(np.arange(len(draws)), max(1, 4 * n_jobs))
    res = joblib.Parallel(n_jobs=cfg.BOOT_N_JOBS)(
        joblib.delayed(run_chunk)(draws[ix], Y, P, sex, band, order, starts, counts) for ix in chunks)
    return np.concatenate(res)                         # iterations x groups x models x classes x 2


# ---------------------------------------------------------------- tables
def group_table(kind, ref, full, bt):
    Y = ref[CLASSES].to_numpy()
    rows = []
    for gi, (k, v) in enumerate(GROUPS):
        if k != kind:
            continue
        mask = (ref[cfg.SEX_COLUMN] if k == "sex" else ref[AGE_COLUMN]).to_numpy() == v
        n_ecg, n_pat = int(mask.sum()), int(ref.loc[mask, cfg.PATIENT_COLUMN].nunique())
        for mi, m in enumerate(MODELS):
            for ci, c in enumerate(CLASSES + ["macro"]):
                row = {"model": m, "class": c}
                row[kind] = f"{v} ({cfg.SEX_CODING[v]})" if k == "sex" else v
                pos = int(Y[mask, ci].sum()) if c != "macro" else np.nan
                row.update({"n_ecgs": n_ecg, "n_patients": n_pat, "positives": pos,
                            "prevalence": pos / n_ecg if c != "macro" else np.nan})
                for k2, met in enumerate(METRICS):
                    if c == "macro":
                        est, vals = boot.macro(full[gi, mi, :, k2]), boot.macro(bt[:, gi, mi, :, k2])
                    else:
                        est, vals = full[gi, mi, ci, k2], bt[:, gi, mi, ci, k2]
                    lo, hi, n_skip, flag = boot.interval(vals)
                    row.update({met: float(est), f"{met}_ci_low": lo, f"{met}_ci_high": hi,
                                f"{met}_n_skipped": n_skip, f"{met}_flag": flag})
                rows.append(row)
    t = pd.DataFrame(rows)
    t["positives"] = t["positives"].astype("Int64")
    return t


def gap_table(full, bt):
    gw, gm = GROUPS.index(("sex", WOMEN)), GROUPS.index(("sex", MEN))
    rows = []
    for mi, m in enumerate(MODELS):
        for ci, c in enumerate(CLASSES + ["macro"]):
            for k2, met in enumerate(METRICS):
                if c == "macro":
                    fw, fm = boot.macro(full[gw, mi, :, k2]), boot.macro(full[gm, mi, :, k2])
                    vals = boot.macro(bt[:, gw, mi, :, k2]) - boot.macro(bt[:, gm, mi, :, k2])
                else:
                    fw, fm = full[gw, mi, ci, k2], full[gm, mi, ci, k2]
                    vals = bt[:, gw, mi, ci, k2] - bt[:, gm, mi, ci, k2]
                lo, hi, n_skip, flag = boot.interval(vals)
                rows.append({"model": m, "class": c, "metric": met, "gap": float(fw - fm), "ci_low": lo,
                             "ci_high": hi, "n_skipped": n_skip, "flag": flag,
                             "primary": (c, met) == cfg.LAYER2_PRIMARY})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- notes
def header(started):
    return [f"Date run: {started:%Y-%m-%d %H:%M:%S}",
            f"Script: {SCRIPT} (Python {platform.python_version()}, numpy {np.__version__}, "
            f"pandas {pd.__version__}, scikit-learn {sklearn.__version__}, joblib {joblib.__version__})"]


def settings_lines():
    return [f"Models            : " + "; ".join(f"{n} ({rel(f)})" for n, f in cfg.LAYER2_MODELS)
            + "; XGBoost = selected classical model (results/bootstrap/layer2_selection.csv)",
            f"Fold              : {FOLD}",
            f"Sex               : {cfg.SEX_COLUMN}, {WOMEN} = {cfg.SEX_CODING[WOMEN]}, {MEN} = {cfg.SEX_CODING[MEN]}; "
            f"gap = women minus men",
            f"Primary           : {cfg.LAYER2_PRIMARY[0]} {cfg.LAYER2_PRIMARY[1]} sex gap per model",
            f"Age bands         : {AGE_COLUMN} column, {cfg.LAYER2_AGE_BANDS} (config.AGE_BANDS); age band is per "
            "ECG, so a patient with ECGs in two bands counts in both bands' n_patients",
            f"Resamples         : {rel(cfg.LAYER2_RESAMPLES)} from 13 ({cfg.BOOT_N:,}, default_rng({cfg.BOOT_SEED}), "
            f"patients drawn within each sex); no new draws; rows = all ECGs of the drawn patients, once per draw; "
            "age-band sizes vary across resamples (not stratified by age)",
            f"Interval          : percentile, {cfg.BOOT_CI[0]} and {cfg.BOOT_CI[1]} (numpy percentile, linear), over "
            "the resamples where the value is defined",
            f"Undefined metric  : skipped in that resample only (group with no positives or no negatives; macro "
            f"undefined if any class is undefined; a gap is undefined if either sex's value is); "
            f"flag = skipped share > {cfg.BOOT_SKIP_FLAG}",
            "AUROC             : sklearn roc_auc_score; macro = unweighted mean of the 5 classes",
            "AUPRC             : sklearn average_precision_score; macro = unweighted mean of the 5 classes",
            f"Status            : {DESCRIPTIVE}", f"AUPRC             : {PREVALENCE}"]


def table_cols(kind):
    return (f"Columns           : model; class (5 superclasses and macro); {kind}; n_ecgs; n_patients; positives and "
            "prevalence (positives / n_ecgs; empty for macro); for AUROC and AUPRC: estimate (full fold), "
            "_ci_low, _ci_high, _n_skipped (resamples where undefined), _flag (skipped share > "
            f"{cfg.BOOT_SKIP_FLAG})")


def write_text(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- main
def main():
    started = datetime.datetime.now()
    t0 = time.perf_counter()
    for t in TARGETS:
        if (OUT / t).exists():
            fail(f"{rel(OUT / t)} already exists; not overwritten")
    checks = [check_selection()]
    print(checks[-1], flush=True)

    ref, P, mets = load_inputs()
    checks.append(f"Step 1: fold {FOLD} predictions of {', '.join(MODELS)}: {', '.join(KEY_COLUMNS)} identical "
                  f"(values and order); age_band values within config.AGE_BANDS; every patient has one sex (OK). "
                  f"{len(ref)} ECGs, {ref[cfg.PATIENT_COLUMN].nunique()} patients")
    print(checks[-1], flush=True)
    draws, pid, order, starts, counts, msg = load_resamples(ref)
    checks.append(msg)
    print(msg, flush=True)

    Y = ref[CLASSES].to_numpy()
    sex = ref[cfg.SEX_COLUMN].to_numpy()
    band = ref[AGE_COLUMN].to_numpy()

    # Step 5: whole cohort, full fold, against metrics_fold10.csv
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
        fail(f"Step 5: whole-cohort full-fold metrics differ from metrics_fold{FOLD}.csv: " + "; ".join(bad))
    checks.append(f"Step 5: whole-cohort full-fold macro AUROC of each model equals metrics_fold{FOLD}.csv exactly; "
                  f"so do all per-class and macro AUROC and AUPRC ({len(CLASSES) + 1} x 2 = "
                  f"{2 * (len(CLASSES) + 1)} values per model, {len(MODELS) * 2 * (len(CLASSES) + 1)} in all) (OK)")
    print(checks[-1], flush=True)

    # Steps 2 to 4
    full = group_metrics(Y, P, sex, band)                    # groups x models x classes x 2
    t = time.perf_counter()
    bt = boot_metrics(draws, Y, P, sex, band, order, starts, counts)
    t_boot = time.perf_counter() - t
    print(f"Resample metrics: {t_boot:.1f} s", flush=True)

    sex_t = group_table("sex", ref, full, bt)
    age_t = group_table("age_band", ref, full, bt)
    gap_t = gap_table(full, bt)
    OUT.mkdir(parents=True, exist_ok=True)
    sex_t.to_csv(OUT / "layer2_sex.csv", index=False)
    gap_t.to_csv(OUT / "layer2_sex_gap.csv", index=False)
    age_t.to_csv(OUT / "layer2_age.csv", index=False)
    elapsed = time.perf_counter() - t0

    write_text(OUT / "layer2_sex.txt", [
        f"layer2_sex.csv: AUROC and AUPRC by sex, fold {FOLD}, with 95% patient-level bootstrap intervals",
        *header(started), DESCRIPTIVE, PREVALENCE, table_cols("sex (code and label)"), *settings_lines()])
    write_text(OUT / "layer2_sex_gap.txt", [
        f"layer2_sex_gap.csv: sex gap (women minus men), fold {FOLD}, with 95% patient-level bootstrap intervals",
        *header(started), DESCRIPTIVE, PREVALENCE,
        "Columns           : model; class (5 superclasses and macro); metric; gap (women minus men, full fold); "
        "ci_low, ci_high (gap computed within each resample); n_skipped; flag; primary (True only for macro AUROC)",
        *settings_lines()])
    write_text(OUT / "layer2_age.txt", [
        f"layer2_age.csv: AUROC and AUPRC by age band, fold {FOLD}, with 95% patient-level bootstrap intervals",
        *header(started), DESCRIPTIVE, PREVALENCE, table_cols("age_band"), *settings_lines()])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        lines = [f"Run 2 Layer 2: sex and age band, fold {FOLD}", *header(started),
                 f"Run time: {elapsed:.1f} s (resample metrics {t_boot:.1f} s)", "", "SETTINGS", *settings_lines(),
                 "", "CHECKS", *checks, "", "SEX GAP (layer2_sex_gap.csv)", gap_t.to_string(index=False), "",
                 "BY SEX (layer2_sex.csv)", sex_t.to_string(index=False), "",
                 "BY AGE BAND (layer2_age.csv)", age_t.to_string(index=False)]
    write_text(OUT / "layer2_results.txt", lines)
    print(f"Run time: {elapsed:.1f} s", flush=True)


if __name__ == "__main__":
    try:
        with boot.KeepAwake():
            main()
    except (Layer2Error, boot.BootError) as e:
        print(f"STOPPED: {e}", flush=True)
        sys.exit(1)
