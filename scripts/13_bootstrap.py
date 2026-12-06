#!/usr/bin/env python3
"""Run 2: shared patient-level bootstrap, Layer 1 intervals and the Layer 2 selection.

Purpose : (1) build and save the shared patient-level bootstrap resamples of folds 9 and 10
          (config.VALIDATION_FOLD, config.TEST_FOLD), reused by every model and by Layer 2;
          (2) 95% percentile intervals of per-class and macro AUROC and AUPRC for every Layer 1
          model on folds 9 and 10; (3) the pre-specified Layer 2 selection on fold 9.
          No subgroup analysis here. Reads only existing predictions and metrics; nothing is refitted.
Method  : patients (config.BOOT_UNIT) are drawn with replacement within each sex (config.BOOT_STRATA),
          each sex keeping its own patient count; all ECGs of a drawn patient enter together, once per
          draw. One numpy default_rng(config.BOOT_SEED): fold 9 first, then fold 10. Metrics as in 03 to
          08: sklearn roc_auc_score and average_precision_score per class; macro = unweighted mean of
          the 5 classes, undefined in a resample if any class is undefined there. A metric undefined
          in a resample (no positives or no negatives) is skipped in that resample only.
Inputs  : <folder>/fold9_predictions.csv, fold10_predictions.csv, metrics_fold9.csv, metrics_fold10.csv
          for each (model, folder) in config.BOOT_MODELS. Settings from scripts/config.py (sections 2, 7, 18).
Outputs : config.BOOT_OUTPUT_DIR (results/bootstrap/): layer1_intervals.csv/.txt,
          layer2_selection.csv/.txt, resamples_fold9.npz, resamples_fold10.npz (kept local),
          bootstrap_results.txt. Stops if any target already exists.
Usage   : .venv\\Scripts\\python.exe scripts/13_bootstrap.py
"""
import ctypes
import datetime
import platform
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score

import config as cfg  # all settings; this script defines none of its own

SCRIPT = "scripts/13_bootstrap.py"
OUT = cfg.BOOT_OUTPUT_DIR
FOLDS = [cfg.VALIDATION_FOLD, cfg.TEST_FOLD]          # resample order: fold 9 first, then fold 10
MODELS = [name for name, _ in cfg.BOOT_MODELS]
CLASSES = list(cfg.OUTCOMES)
PROB_COLUMNS = [f"prob_{c}" for c in CLASSES]
METRICS = ["AUROC", "AUPRC"]
KEY_COLUMNS = [cfg.ID_COLUMN, cfg.PATIENT_COLUMN, cfg.SEX_COLUMN] + CLASSES
TARGETS = ["layer1_intervals.csv", "layer1_intervals.txt", "layer2_selection.csv", "layer2_selection.txt",
           "resamples_fold9.npz", "resamples_fold10.npz", "bootstrap_results.txt"]


class BootError(Exception):
    pass


def fail(msg):
    raise BootError(msg)


def rel(p):
    return p.relative_to(cfg.ROOT).as_posix()


# ---------------------------------------------------------------- keep Windows awake
class KeepAwake:
    # Same mechanism as 05_run2_xgboost.py: SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    # = 0x80000001 from the main thread for the whole run, released with ES_CONTINUOUS alone after
    # config.BOOT_KEEP_AWAKE_GRACE_MINUTES. Power settings are not changed. The display may still turn off.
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
        mins = cfg.BOOT_KEEP_AWAKE_GRACE_MINUTES
        print(f"Run ended at {datetime.datetime.now():%Y-%m-%d %H:%M:%S}"
              f"{' with an error' if exc_type else ''}; keep-awake grace period {mins} min", flush=True)
        try:
            time.sleep(mins * 60)
        except KeyboardInterrupt:
            print("Grace period interrupted", flush=True)
        finally:
            r = self.f(self.ES_CONTINUOUS)
            print(f"Keep-awake RELEASED at {datetime.datetime.now():%Y-%m-%d %H:%M:%S}: "
                  f"SetThreadExecutionState(0x80000000) returned 0x{r:08X}", flush=True)
        return False  # errors are not swallowed


# ---------------------------------------------------------------- step 1: inputs
def load_fold(fold):
    # Returns the shared key frame, probabilities (models x ECGs x classes) and each model's metrics table.
    frames, probs, mets = {}, {}, {}
    for name, folder in cfg.BOOT_MODELS:
        pp, mp = folder / f"fold{fold}_predictions.csv", folder / f"metrics_fold{fold}.csv"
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
                fail(f"Fold {fold}: column {col} (values or order) differs between {MODELS[0]} and {name}")
    if ref[cfg.ID_COLUMN].duplicated().any():
        fail(f"Fold {fold}: duplicated {cfg.ID_COLUMN}")
    n_sex = ref.groupby(cfg.PATIENT_COLUMN)[cfg.SEX_COLUMN].nunique()
    if (n_sex != 1).any():
        fail(f"Fold {fold}: {(n_sex != 1).sum()} patients have more than one sex value")
    for c in CLASSES:
        if not set(ref[c].unique()) <= {0, 1}:
            fail(f"Fold {fold}: label {c} is not 0/1")
    P = np.stack([probs[m] for m in MODELS])                        # models x ECGs x classes
    return ref, P, mets


def patient_layout(ref):
    # Patients ordered by sex, then patient_id. Returns the patient list, their sex, the per-sex blocks
    # (offset, count) and, for every patient, the rows of its ECGs (as starts/counts into `order`).
    pat = ref[[cfg.PATIENT_COLUMN, cfg.SEX_COLUMN]].drop_duplicates().sort_values(
        [cfg.SEX_COLUMN, cfg.PATIENT_COLUMN]).reset_index(drop=True)
    pid = pat[cfg.PATIENT_COLUMN].to_numpy()
    psex = pat[cfg.SEX_COLUMN].to_numpy()
    sexes = sorted(np.unique(psex).tolist())
    blocks = [(int(np.searchsorted(psex, s, "left")), int((psex == s).sum())) for s in sexes]
    pos = pd.Series(np.arange(len(pid)), index=pid)
    pidx = pos.loc[ref[cfg.PATIENT_COLUMN].to_numpy()].to_numpy()   # patient index of each ECG row
    order = np.argsort(pidx, kind="stable")                           # rows grouped by patient, file order within
    counts = np.bincount(pidx, minlength=len(pid))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return pid, psex, sexes, blocks, order, starts, counts


# ---------------------------------------------------------------- step 2: resamples
def draw_resamples(rng, blocks, n_pat):
    # For each iteration, for each sex in sorted order: n_s draws with replacement from that sex's patients.
    draws = np.empty((cfg.BOOT_N, n_pat), dtype=np.int32)
    for b in range(cfg.BOOT_N):
        for off, n in blocks:
            draws[b, off:off + n] = off + rng.integers(0, n, size=n)
    return draws


def all_draws(seed, layouts):
    rng = np.random.default_rng(seed)
    return {f: draw_resamples(rng, layouts[f][3], len(layouts[f][0])) for f in FOLDS}


# ---------------------------------------------------------------- step 3: metrics
def class_metrics(Y, P):
    # Y: ECGs x classes (0/1); P: models x ECGs x classes. Returns models x classes x 2 (AUROC, AUPRC);
    # NaN where the class has no positives or no negatives.
    out = np.full((P.shape[0], Y.shape[1], 2), np.nan)
    for ci in range(Y.shape[1]):
        y = Y[:, ci]
        if y.min() == y.max():
            continue
        for mi in range(P.shape[0]):
            out[mi, ci, 0] = roc_auc_score(y, P[mi, :, ci])
            out[mi, ci, 1] = average_precision_score(y, P[mi, :, ci])
    return out


def macro(values):
    # Unweighted mean over the class axis (last), as pandas Series.mean in 03 to 08 (sum / 5);
    # NaN if any class is NaN.
    return values.sum(axis=-1) / values.shape[-1]


def resample_rows(d, order, starts, counts):
    # Rows of all ECGs of the drawn patients d, once per draw.
    c = counts[d]
    off = np.cumsum(c) - c
    return order[np.arange(c.sum()) - np.repeat(off, c) + np.repeat(starts[d], c)]


def run_chunk(draws, Y, P, order, starts, counts):
    out = np.empty((len(draws), P.shape[0], Y.shape[1], 2))
    for i, d in enumerate(draws):
        r = resample_rows(d, order, starts, counts)
        out[i] = class_metrics(Y[r], P[:, r])
    return out


def boot_metrics(draws, Y, P, order, starts, counts):
    n_jobs = joblib.cpu_count() if cfg.BOOT_N_JOBS == -1 else cfg.BOOT_N_JOBS
    chunks = np.array_split(np.arange(cfg.BOOT_N), max(1, 4 * n_jobs))
    res = joblib.Parallel(n_jobs=cfg.BOOT_N_JOBS)(
        joblib.delayed(run_chunk)(draws[ix], Y, P, order, starts, counts) for ix in chunks)
    return np.concatenate(res)                                       # iterations x models x classes x 2


def interval(values):
    # values: one metric across resamples (NaN = undefined there). Percentile interval over the defined ones.
    ok = values[~np.isnan(values)]
    n_skip = int(len(values) - len(ok))
    lo, hi = (np.percentile(ok, cfg.BOOT_CI) if len(ok) else (np.nan, np.nan))
    return float(lo), float(hi), n_skip, bool(n_skip / len(values) > cfg.BOOT_SKIP_FLAG)


# ---------------------------------------------------------------- notes
def header(started):
    return [f"Date run: {started:%Y-%m-%d %H:%M:%S}",
            f"Script: {SCRIPT} (Python {platform.python_version()}, numpy {np.__version__}, "
            f"pandas {pd.__version__}, scikit-learn {sklearn.__version__}, joblib {joblib.__version__})"]


def settings_lines():
    return [f"Resamples         : {cfg.BOOT_N:,}; numpy default_rng({cfg.BOOT_SEED}), one generator, "
            f"fold {FOLDS[0]} first, then fold {FOLDS[1]}",
            f"Unit              : {cfg.BOOT_UNIT}; all ECGs of a drawn patient enter together, once per draw",
            f"Strata            : {cfg.BOOT_STRATA}; patients drawn with replacement within each sex, "
            f"each sex keeping its own patient count",
            f"Interval          : percentile, {cfg.BOOT_CI[0]} and {cfg.BOOT_CI[1]} (numpy percentile, linear)",
            f"Undefined metric  : skipped in that resample only (no positives or no negatives; macro undefined "
            f"if any class is undefined); flag = skipped share > {cfg.BOOT_SKIP_FLAG}",
            "AUROC             : sklearn roc_auc_score; macro = unweighted mean of the 5 classes",
            "AUPRC             : sklearn average_precision_score; macro = unweighted mean of the 5 classes",
            "Models            : " + "; ".join(f"{n} ({rel(f)})" for n, f in cfg.BOOT_MODELS)]


def write_text(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- main
def main():
    started = datetime.datetime.now()
    t0 = time.perf_counter()
    for t in TARGETS:
        if (OUT / t).exists():
            fail(f"{rel(OUT / t)} already exists; not overwritten")
    checks = []

    # Step 1
    data, layouts = {}, {}
    for f in FOLDS:
        ref, P, mets = load_fold(f)
        data[f] = (ref, P, mets)
        layouts[f] = patient_layout(ref)
        pid, psex, sexes, blocks = layouts[f][:4]
        per_sex = ", ".join(f"sex {s}: {n}" for s, (_, n) in zip(sexes, blocks))
        checks.append(f"Step 1, fold {f}: {', '.join(KEY_COLUMNS)} identical (values and order) across "
                      f"{', '.join(MODELS)}; every patient has one sex (OK). {len(ref)} ECGs, {len(pid)} patients "
                      f"({per_sex})")
        print(checks[-1], flush=True)

    # Step 2
    draws = all_draws(cfg.BOOT_SEED, layouts)
    OUT.mkdir(parents=True, exist_ok=True)
    for f in FOLDS:
        pid, psex = layouts[f][:2]
        np.savez_compressed(OUT / f"resamples_fold{f}.npz", draws=draws[f], patient_id=pid, sex=psex,
                            seed=cfg.BOOT_SEED, fold=f)
    again = all_draws(cfg.BOOT_SEED, layouts)
    for f in FOLDS:
        with np.load(OUT / f"resamples_fold{f}.npz") as z:
            saved = z["draws"]
            same_ids = np.array_equal(z["patient_id"], layouts[f][0]) and np.array_equal(z["sex"], layouts[f][1])
        if not (np.array_equal(again[f], draws[f]) and np.array_equal(saved, draws[f]) and same_ids):
            fail(f"Step 2, fold {f}: regenerated or reloaded resamples differ from the saved ones")
        blocks = layouts[f][3]
        inside = all(((draws[f][:, o:o + n] >= o) & (draws[f][:, o:o + n] < o + n)).all() for o, n in blocks)
        if not inside:
            fail(f"Step 2, fold {f}: a draw falls outside its sex stratum")
        checks.append(f"Step 2, fold {f}: resamples ({draws[f].shape[0]} x {draws[f].shape[1]}) regenerated from "
                      f"seed {cfg.BOOT_SEED} and reloaded from resamples_fold{f}.npz are identical; every draw stays "
                      f"within its sex stratum (OK)")
        print(checks[-1], flush=True)

    # Step 3: full-fold check against each model's metrics CSV, then the resamples
    full, boot = {}, {}
    for f in FOLDS:
        ref, P, mets = data[f]
        Y = ref[CLASSES].to_numpy()
        full[f] = class_metrics(Y, P)
        bad = []
        for mi, m in enumerate(MODELS):
            for k, met in enumerate(METRICS):
                for ci, c in enumerate(CLASSES):
                    if not full[f][mi, ci, k] == mets[m].loc[c, met]:
                        bad.append(f"{m} {c} {met}: {full[f][mi, ci, k]!r} vs {mets[m].loc[c, met]!r}")
                mv = macro(full[f][mi, :, k])
                if not mv == mets[m].loc["macro", met]:
                    bad.append(f"{m} macro {met}: {mv!r} vs {mets[m].loc['macro', met]!r}")
        if bad:
            fail(f"Step 3, fold {f}: full-fold metrics differ from metrics_fold{f}.csv: " + "; ".join(bad))
        checks.append(f"Step 3, fold {f}: full-fold per-class and macro AUROC and AUPRC of all {len(MODELS)} models "
                      f"equal metrics_fold{f}.csv exactly ({len(MODELS) * 2 * (len(CLASSES) + 1)} values, OK)")
        print(checks[-1], flush=True)
    for f in FOLDS:
        t = time.perf_counter()
        ref, P, _ = data[f]
        order, starts, counts = layouts[f][4:]
        boot[f] = boot_metrics(draws[f], ref[CLASSES].to_numpy(), P, order, starts, counts)
        print(f"Fold {f} resample metrics: {time.perf_counter() - t:.1f} s", flush=True)

    # Step 4: Layer 1 intervals
    rows = []
    for mi, m in enumerate(MODELS):
        for f in FOLDS:
            for k, met in enumerate(METRICS):
                for ci, c in enumerate(CLASSES + ["macro"]):
                    if c == "macro":
                        est, vals = macro(full[f][mi, :, k]), macro(boot[f][:, mi, :, k])
                    else:
                        est, vals = full[f][mi, ci, k], boot[f][:, mi, ci, k]
                    lo, hi, n_skip, flag = interval(vals)
                    rows.append({"model": m, "fold": f, "class": c, "metric": met, "estimate": float(est),
                                 "ci_low": lo, "ci_high": hi, "n_skipped": n_skip, "flag": flag})
    l1 = pd.DataFrame(rows)
    l1.to_csv(OUT / "layer1_intervals.csv", index=False)

    # Step 5: Layer 2 selection on fold 9 (paired; same resamples for every candidate)
    f9 = cfg.VALIDATION_FOLD
    ci_idx = {m: MODELS.index(m) for m in cfg.LAYER2_CANDIDATES}
    m_full = {m: float(macro(full[f9][ci_idx[m], :, 0])) for m in cfg.LAYER2_CANDIDATES}
    m_boot = {m: macro(boot[f9][:, ci_idx[m], :, 0]) for m in cfg.LAYER2_CANDIDATES}
    best = max(cfg.LAYER2_CANDIDATES, key=lambda m: m_full[m])
    rows, selected = [], None
    for m in cfg.LAYER2_CANDIDATES:
        diff = m_boot[m] - m_boot[best]                               # NaN if either macro is undefined
        lo, hi, n_skip, flag = interval(diff)
        inc = bool(lo <= 0 <= hi)
        sel = selected is None and inc
        if sel:
            selected = m
        rows.append({"candidate": m, f"fold{f9}_macro_auroc": m_full[m],
                     "difference_from_best": m_full[m] - m_full[best], "ci_low": lo, "ci_high": hi,
                     "n_skipped": n_skip, "flag": flag, "includes_zero": inc, "selected": sel})
    l2 = pd.DataFrame(rows)
    l2.to_csv(OUT / "layer2_selection.csv", index=False)
    if selected is None:
        fail("Step 5: no candidate's interval includes 0 (the best candidate's always should)")

    elapsed = time.perf_counter() - t0
    # Notes
    write_text(OUT / "layer1_intervals.txt", [
        "layer1_intervals.csv: 95% patient-level bootstrap intervals, every Layer 1 model, folds "
        f"{FOLDS[0]} and {FOLDS[1]}", *header(started), *settings_lines(),
        "Columns           : model; fold; class (5 superclasses and macro); metric (AUROC, AUPRC); estimate (full "
        "fold, no resampling; equals metrics_fold<fold>.csv); ci_low, ci_high (percentile interval over the "
        "resamples where the metric is defined); n_skipped (resamples where it is undefined); flag (True if "
        f"n_skipped / {cfg.BOOT_N} > {cfg.BOOT_SKIP_FLAG}: interval unreliable)",
        f"Resamples         : resamples_fold<fold>.npz (shared by every model and by Layer 2; kept local)"])
    write_text(OUT / "layer2_selection.txt", [
        f"layer2_selection.csv: pre-specified Layer 2 model selection on fold {f9}", *header(started),
        f"Rule              : candidates in order of simplicity {cfg.LAYER2_CANDIDATES}; metric {cfg.LAYER2_METRIC} "
        f"on fold {f9}; best = candidate with the highest full-fold value; for every candidate, difference = "
        "candidate - best in each resample (paired: same resamples for all candidates); selected = first "
        "candidate in order whose 95% percentile interval includes 0",
        f"Columns           : candidate; fold{f9}_macro_auroc (full fold); difference_from_best (full fold); "
        "ci_low, ci_high; n_skipped (resamples where either macro AUROC is undefined); flag; includes_zero; selected",
        f"Best              : {best}",
        f"Selected          : {selected}",
        f"Note              : XGBoost's fold {f9} AUROC includes fold {f9} early stopping (fold {f9} was used to "
        "choose the number of boosting rounds).",
        *settings_lines()])
    l1_10 = l1[l1["fold"] == cfg.TEST_FOLD]
    lines = [f"Run 2 bootstrap: shared resamples, Layer 1 intervals, Layer 2 selection", *header(started),
             f"Run time: {elapsed:.1f} s", "", "SETTINGS", *settings_lines(), "",
             "RESAMPLE FILES (kept local; *.npz is git-ignored)",
             *[f"resamples_fold{f}.npz: draws ({cfg.BOOT_N} x n patients, int32: index into patient_id; columns "
               f"grouped by sex, sorted), patient_id, sex (patients sorted by sex, then patient_id), seed, fold"
               for f in FOLDS], "", "CHECKS", *checks, "",
             f"LAYER 1, fold {cfg.TEST_FOLD} (all rows in layer1_intervals.csv)",
             l1_10.to_string(index=False), "",
             f"LAYER 2, fold {f9}", l2.to_string(index=False), f"Best: {best}; selected: {selected}",
             f"Note: XGBoost's fold {f9} AUROC includes fold {f9} early stopping."]
    write_text(OUT / "bootstrap_results.txt", lines)
    print("\n".join(lines[-(len(l2) + len(l1_10) + 8):]), flush=True)
    print(f"Run time: {elapsed:.1f} s", flush=True)


if __name__ == "__main__":
    try:
        with KeepAwake():
            main()
    except BootError as e:
        print(f"STOPPED: {e}", flush=True)
        sys.exit(1)
