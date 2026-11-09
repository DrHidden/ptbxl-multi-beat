#!/usr/bin/env python3
"""Run 2, Model 1: LASSO (L1-penalised) logistic regression on the 776 12SL features.

Purpose : fits one L1-penalised logistic regression per diagnostic superclass (binary relevance)
          on config.FEATURES. C is tuned per superclass by 8-fold cross-validation over
          strat_fold 1 to 8 (each fold held out once), on AUROC, over a 30-value log grid.
          Fitting is pathwise (warm starts): within each split, the split's own scaler is fitted
          on its training folds only, then the 30 C values are fitted in increasing order, each
          starting from the previous solution (Friedman, Hastie and Tibshirani, J Stat Softw 2010).
          Each class is then refitted on folds 1 to 8 along the same path up to its best C, so the
          final model is reproducible. Fold 9 gives probabilities,
          AUROC, AUPRC and a Youden threshold per class. Fold 10 is evaluated once, at the fold 9
          thresholds.
Inputs  : config.RUN2_COHORT_CSV (data/cleaned/run2.csv). Every setting comes from
          scripts/config.py (sections 2, 4, 5, 7 and 11); this script defines none of its own.
Outputs : in config.LASSO_OUTPUT_DIR (results/run2_lasso/), each CSV with a .txt note:
            --time-only       : nothing written; prints one timed warm-start path and an estimate.
            --validation-only : cv_results.csv, best_c.csv, feature_stability.csv,
                                coefficients.csv, fold9_predictions.csv, thresholds.csv,
                                metrics_fold9.csv, lasso_results.txt.
            full run          : reads best_c.csv (no re-tuning), refits, checks fold 9 matches the
                                validation-only files exactly, then writes fold10_predictions.csv,
                                metrics_fold10.csv, roc_<class>.png, pr_<class>.png, and appends
                                the fold 10 section to lasso_results.txt.
Usage   : python scripts/04_run2_lasso.py --time-only          (step 0: run-time estimate)
          python scripts/04_run2_lasso.py --validation-only    (step 1: tuning and fold 9)
          python scripts/04_run2_lasso.py                      (step 2: fold 10, once)
Rules   : - Fold 10 is never used for tuning, fitting or thresholds (stop with an error otherwise).
          - Fold 10 is evaluated once: stop if fold10_predictions.csv already exists.
          - In --time-only and --validation-only modes fold 10 rows are discarded right after
            reading the cohort file, before any other step.
          - No patient_id may appear in two folds (Model 1 row 8); stop otherwise.
          - Any fit that does not converge stops the script.
          - Best C at either end of the grid for any class: stop and report; grid not widened.
          - No bootstrap here.
"""
import argparse
import datetime
import platform
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as cfg  # all settings; this script defines none of its own

OUT = cfg.LASSO_OUTPUT_DIR
CV_RESULTS_CSV = OUT / "cv_results.csv"
BEST_C_CSV = OUT / "best_c.csv"
STABILITY_CSV = OUT / "feature_stability.csv"
COEF_CSV = OUT / "coefficients.csv"
FOLD9_PRED_CSV = OUT / "fold9_predictions.csv"
FOLD10_PRED_CSV = OUT / "fold10_predictions.csv"
THRESHOLDS_CSV = OUT / "thresholds.csv"
METRICS9_CSV = OUT / "metrics_fold9.csv"
METRICS10_CSV = OUT / "metrics_fold10.csv"
RESULTS_TXT = OUT / "lasso_results.txt"

ID_COLUMNS = [cfg.ID_COLUMN, cfg.PATIENT_COLUMN, cfg.SEX_COLUMN, "age_band"]
PROB_COLUMNS = [f"prob_{c}" for c in cfg.OUTCOMES]

# C grid: 30 log-spaced values from LASSO_C_MIN to LASSO_C_MAX (Model 1 row 9).
C_GRID = np.logspace(np.log10(cfg.LASSO_C_MIN), np.log10(cfg.LASSO_C_MAX), cfg.LASSO_N_C)

# Plot colours: dataviz skill reference palette (same as 03_run2_baseline.py).
PLOT_SURFACE = "#fcfcfb"
PLOT_SERIES = "#2a78d6"
PLOT_TEXT = "#0b0b0b"
PLOT_TEXT_2 = "#52514e"
PLOT_GRID = "#e4e3df"


class LassoError(Exception):
    pass


def fail(msg):
    raise LassoError(msg)


# ---------------------------------------------------------------- 0. settings checks
def check_settings():
    # The script supports exactly the design in config section 11; stop on anything else.
    if cfg.LASSO_PENALTY != "l1":
        fail(f"LASSO_PENALTY must be 'l1' (Model 1 rows 1, 12); got {cfg.LASSO_PENALTY!r}")
    if cfg.LASSO_STANDARDISE is not True:
        fail("LASSO_STANDARDISE must be True (Model 1 row 7)")
    if cfg.LASSO_SOLVER != "saga" or cfg.LASSO_WARM_START is not True:
        fail("This script implements saga with warm starts along the C path only "
             f"(LASSO_SOLVER = {cfg.LASSO_SOLVER!r}, LASSO_WARM_START = {cfg.LASSO_WARM_START!r})")
    if not np.all(np.diff(C_GRID) > 0):
        fail("C grid must be strictly increasing for the warm-start path")
    if cfg.LASSO_TUNING_METRIC != "roc_auc":
        fail(f"LASSO_TUNING_METRIC {cfg.LASSO_TUNING_METRIC!r} not supported; only 'roc_auc'")
    if cfg.THRESHOLD_RULE != "youden":
        fail(f"THRESHOLD_RULE {cfg.THRESHOLD_RULE!r} not supported; only 'youden'")
    if list(cfg.LASSO_CV_FOLDS) != list(cfg.TRAIN_FOLDS):
        fail("LASSO_CV_FOLDS must equal TRAIN_FOLDS (Model 1 row 9)")
    if cfg.TEST_FOLD in cfg.TRAIN_FOLDS or cfg.TEST_FOLD == cfg.VALIDATION_FOLD:
        fail("config folds: TEST_FOLD overlaps TRAIN_FOLDS or VALIDATION_FOLD")
    if cfg.VALIDATION_FOLD in cfg.TRAIN_FOLDS:
        fail("config folds: VALIDATION_FOLD is inside TRAIN_FOLDS")
    # Age and sex are not inputs (Model 1 row 18).
    banned = {cfg.AGE_COLUMN, cfg.SEX_COLUMN, "age_band", "age_recoded"}
    clash = [f for f in cfg.FEATURES if f in banned]
    if clash:
        fail(f"Age or sex columns found in FEATURES: {clash}")
    if len(cfg.FEATURES) != cfg.N_FEATURES:
        fail(f"FEATURES has {len(cfg.FEATURES)} names, expected {cfg.N_FEATURES}")


def make_pipeline_for(C):
    # Scaler inside the pipeline, so it is fitted on the training part of every split only (row 7).
    # LASSO_PENALTY = "l1" is passed as l1_ratio = 1: in the installed scikit-learn (1.9.1) the
    # 'penalty' argument is deprecated (since 1.8, removed in 1.10).
    # warm_start = LASSO_WARM_START: each fit starts from the previous fit's coefficients.
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, l1_ratio=1.0,
                           solver=cfg.LASSO_SOLVER,
                           max_iter=cfg.LASSO_MAX_ITER,
                           tol=cfg.LASSO_TOL,
                           class_weight=cfg.LASSO_CLASS_WEIGHT,
                           warm_start=cfg.LASSO_WARM_START,
                           random_state=cfg.SEED))


def fit_path(X, y, Cs, X_eval=None, y_eval=None):
    # Warm-start path on one training set: ONE pipeline; for each C in increasing order, set C and
    # refit. The scaler is refitted on the same training rows each time (identical result), and
    # the logistic regression starts from the previous C's solution. Convergence is reported back,
    # not assumed: a ConvergenceWarning or n_iter_ at the cap counts as not converged, and the path
    # stops there (later C values would start from an unconverged solution).
    # Returns one record per C fitted (C, n_iter, converged, seconds, AUROC on the evaluation rows
    # if given, coefficients) and the pipeline at the last C fitted.
    pipe = make_pipeline_for(Cs[0])
    records = []
    for C in Cs:
        pipe.set_params(logisticregression__C=C)
        t0 = time.perf_counter()
        converged = True
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                pipe.fit(X, y)
            except ConvergenceWarning:
                converged = False
        seconds = time.perf_counter() - t0
        lr = pipe[-1]
        n_iter = int(np.max(lr.n_iter_)) if converged and hasattr(lr, "n_iter_") else cfg.LASSO_MAX_ITER
        if n_iter >= cfg.LASSO_MAX_ITER:
            converged = False
        rec = {"C": float(C), "n_iter": n_iter, "converged": converged, "seconds": seconds,
               "AUROC": np.nan, "coef": None}
        if converged:
            rec["coef"] = lr.coef_[0].copy()
            if X_eval is not None:
                rec["AUROC"] = roc_auc_score(y_eval, pipe.predict_proba(X_eval)[:, 1])
        records.append(rec)
        if not converged:
            break
    return records, pipe


# ---------------------------------------------------------------- 1. data
def load_cohort(drop_test):
    # Read only the columns needed from run2.csv.
    path = cfg.RUN2_COHORT_CSV
    if not path.exists():
        fail(f"Cohort file missing: {path}")
    needed = ID_COLUMNS + [cfg.FOLD_COLUMN] + cfg.OUTCOMES + cfg.FEATURES
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in needed if c not in header]
    if missing:
        fail(f"Columns missing from {path.name}: {missing[:10]} ({len(missing)} in total)")
    df = pd.read_csv(path, usecols=needed)[needed]

    # Drop fold 10 immediately in --time-only and --validation-only modes (rule above).
    if drop_test:
        df = df[df[cfg.FOLD_COLUMN] != cfg.TEST_FOLD].reset_index(drop=True)

    # No missing values (run2.csv was built complete; 01_prepare_data.py step 8).
    if df.isna().any().any():
        bad = df.columns[df.isna().any()].tolist()
        fail(f"Missing values in columns: {bad[:10]}")
    for c in cfg.OUTCOMES:
        if not set(df[c].unique()) <= {0, 1}:
            fail(f"Outcome {c} has values other than 0/1")
    if df[cfg.ID_COLUMN].duplicated().any():
        fail("Duplicate ecg_id in cohort file")
    return df


def check_patient_separation(df):
    # Folds are patient-separated (Model 1 row 8): no patient_id may appear in two folds.
    n_folds = df.groupby(cfg.PATIENT_COLUMN)[cfg.FOLD_COLUMN].nunique()
    shared = n_folds[n_folds > 1]
    if len(shared):
        fail(f"{len(shared)} patient_id values appear in more than one fold, e.g. {shared.index[:5].tolist()}")
    return sorted(df[cfg.FOLD_COLUMN].unique())


def split(df, drop_test):
    # Train = folds 1 to 8, validation = fold 9, test = fold 10 (full run only).
    folds = df[cfg.FOLD_COLUMN]
    train = df[folds.isin(cfg.TRAIN_FOLDS)].reset_index(drop=True)
    val = df[folds == cfg.VALIDATION_FOLD].reset_index(drop=True)
    test = None if drop_test else df[folds == cfg.TEST_FOLD].reset_index(drop=True)
    expected = set(cfg.TRAIN_FOLDS) | {cfg.VALIDATION_FOLD} | (set() if drop_test else {cfg.TEST_FOLD})
    if set(folds.unique()) - expected:
        fail(f"Unexpected fold values: {sorted(set(folds.unique()) - expected)}")
    assert_not_test(train, "tuning and fitting", allowed=set(cfg.TRAIN_FOLDS))
    assert_not_test(val, "thresholds", allowed={cfg.VALIDATION_FOLD})
    for name, part in [("train", train), ("validation", val)] + ([("test", test)] if test is not None else []):
        for c in cfg.OUTCOMES:
            if part[c].nunique() != 2:
                fail(f"{name} split has only one class for {c}")
    return train, val, test


def assert_not_test(frame, purpose, allowed):
    # Stop if a fold 10 row (or any row outside the allowed folds) is used for this purpose.
    folds = set(frame[cfg.FOLD_COLUMN].unique())
    if cfg.TEST_FOLD in folds:
        fail(f"Fold {cfg.TEST_FOLD} rows found in data used for {purpose}")
    if not folds <= allowed:
        fail(f"Data used for {purpose} contains folds {sorted(folds - allowed)}; allowed {sorted(allowed)}")


# ---------------------------------------------------------------- 2. timing (--time-only)
def time_only(train):
    # Times one warm-start path (all 30 C values) on one class (first outcome) with fold 8 held
    # out, i.e. one real CV split. Writes nothing; prints per-C timings and an estimate.
    cls = cfg.OUTCOMES[0]
    held = cfg.TRAIN_FOLDS[-1]
    tr = train[train[cfg.FOLD_COLUMN] != held]
    te = train[train[cfg.FOLD_COLUMN] == held]
    print(f"Timed warm-start path: class {cls}, training folds {sorted(tr[cfg.FOLD_COLUMN].unique())} "
          f"({len(tr)} rows, {len(cfg.FEATURES)} features), {len(C_GRID)} C values")
    records, _ = fit_path(tr[cfg.FEATURES].to_numpy(dtype=float), tr[cls].to_numpy(), C_GRID,
                          te[cfg.FEATURES].to_numpy(dtype=float), te[cls].to_numpy())
    for i, r in enumerate(records):
        print(f"  C[{i + 1:2d}] = {r['C']!r}: {r['seconds']:.2f} s, n_iter {r['n_iter']}, converged {r['converged']}")
    path_sec = sum(r["seconds"] for r in records)
    n_paths = len(cfg.LASSO_CV_FOLDS) * len(cfg.OUTCOMES)
    print(f"One path: {path_sec / 60:.1f} min. {n_paths} paths over {cfg.LASSO_N_JOBS} jobs: "
          f"about {np.ceil(n_paths / cfg.LASSO_N_JOBS) * path_sec / 60:.1f} min, plus refits.")
    print("Note: one class and one split only; others may converge faster or slower.")


# ---------------------------------------------------------------- 3. tuning
def cv_path_task(X, Y, folds, k, cls_index):
    # One CV split for one class: warm-start path over all C on folds 1 to 8 except k (the
    # split's own scaler, fitted on those folds only), AUROC on fold k. Runs in a worker process.
    tr, te = folds != k, folds == k
    records, _ = fit_path(X[tr], Y[tr, cls_index], C_GRID, X[te], Y[te, cls_index])
    return cls_index, k, records


def tune(train):
    # 8-fold CV over strat_fold 1 to 8 (each held out once), every class, every C (row 9):
    # one warm-start path per class and split, 40 paths in parallel.
    assert_not_test(train, "tuning", allowed=set(cfg.TRAIN_FOLDS))
    X = train[cfg.FEATURES].to_numpy(dtype=float)
    Y = train[cfg.OUTCOMES].to_numpy()
    folds = train[cfg.FOLD_COLUMN].to_numpy()
    tasks = [(ci, k) for ci in range(len(cfg.OUTCOMES)) for k in cfg.LASSO_CV_FOLDS]
    t0 = time.perf_counter()
    out = joblib.Parallel(n_jobs=cfg.LASSO_N_JOBS, verbose=10)(
        joblib.delayed(cv_path_task)(X, Y, folds, k, ci) for ci, k in tasks)
    seconds = time.perf_counter() - t0

    # Long table: one row per class, C and held-out fold. A path that stopped early (not
    # converged) has rows only up to the failing C.
    rows, coefs = [], {}
    for ci, k, records in out:
        for r in records:
            rows.append({"superclass": cfg.OUTCOMES[ci], "C": r["C"], "held_out_fold": k, "AUROC": r["AUROC"],
                         "n_iter": r["n_iter"], "converged": r["converged"], "seconds": r["seconds"]})
            if r["coef"] is not None:
                coefs[(cfg.OUTCOMES[ci], r["C"], k)] = r["coef"]
    long = pd.DataFrame(rows)
    return long, coefs, seconds


def cv_wide(long):
    # cv_results.csv: per class and C, the AUROC of each split, the mean and SD, max n_iter.
    wide = long.pivot_table(index=["superclass", "C"], columns="held_out_fold", values="AUROC")
    wide.columns = [f"AUROC_fold{k}" for k in wide.columns]
    split_cols = list(wide.columns)
    wide["AUROC_mean"] = wide[split_cols].mean(axis=1)
    wide["AUROC_sd"] = wide[split_cols].std(axis=1, ddof=1)
    it = long.groupby(["superclass", "C"])["n_iter"].max().rename("max_n_iter")
    ok = long.groupby(["superclass", "C"])["converged"].all().rename("all_converged")
    wide = wide.join(it).join(ok).reset_index()
    wide["C_index"] = wide["C"].map({C: i + 1 for i, C in enumerate(C_GRID)})
    wide["superclass"] = pd.Categorical(wide["superclass"], cfg.OUTCOMES, ordered=True)
    wide = wide.sort_values(["superclass", "C"]).reset_index(drop=True)
    wide["superclass"] = wide["superclass"].astype(str)
    return wide[["superclass", "C_index", "C"] + split_cols + ["AUROC_mean", "AUROC_sd", "max_n_iter", "all_converged"]]


def choose_best(wide):
    # Best C per class: highest mean CV AUROC; exact ties take the smallest C (sparser model).
    rows = []
    for c in cfg.OUTCOMES:
        w = wide[wide["superclass"] == c]
        best_mean = w["AUROC_mean"].max()
        tied = w[w["AUROC_mean"] == best_mean]
        pick = tied.sort_values("C").iloc[0]
        rows.append({"superclass": c, "best_C": float(pick["C"]), "C_index": int(pick["C_index"]),
                     "AUROC_mean": float(pick["AUROC_mean"]), "AUROC_sd": float(pick["AUROC_sd"]),
                     "n_C_tied": len(tied)})
    return pd.DataFrame(rows)


def stability_table(best, coefs):
    # Rows = features, columns = superclasses; cell = number of the 8 CV fits at that class's
    # best C with a non-zero coefficient (exactly != 0.0; saga's L1 step gives exact zeros) (row 14).
    table = pd.DataFrame({"feature": cfg.FEATURES})
    for r in best.itertuples():
        stack = np.vstack([coefs[(r.superclass, r.best_C, k)] for k in cfg.LASSO_CV_FOLDS])
        table[r.superclass] = (stack != 0.0).sum(axis=0)
    return table


# ---------------------------------------------------------------- 4. final models
def refit_task(X, y, best_C):
    # Final model for one class: warm-start path on folds 1 to 8 from the smallest C up to and
    # including best C (same pathwise procedure as tuning). Runs in a worker process.
    idx = int(np.flatnonzero(C_GRID == best_C)[0])
    return fit_path(X, y, C_GRID[:idx + 1])


def refit(train, best):
    # Refit each class on all of folds 1 to 8 at its best C, 5 classes in parallel.
    # Non-convergence anywhere on the path stops the script.
    assert_not_test(train, "fitting", allowed=set(cfg.TRAIN_FOLDS))
    X = train[cfg.FEATURES].to_numpy(dtype=float)
    for r in best.itertuples():
        if not np.any(C_GRID == r.best_C):
            fail(f"best C for {r.superclass} ({r.best_C!r}) is not a grid value")
    out = joblib.Parallel(n_jobs=cfg.LASSO_N_JOBS)(
        joblib.delayed(refit_task)(X, train[r.superclass].to_numpy(), r.best_C) for r in best.itertuples())
    models, info = {}, {}
    for r, (records, pipe) in zip(best.itertuples(), out):
        last = records[-1]
        if not all(x["converged"] for x in records) or last["C"] != r.best_C:
            fail(f"Final model path for {r.superclass} did not converge (stopped at C = {last['C']!r}, "
                 f"n_iter {last['n_iter']})")
        models[r.superclass] = pipe
        info[r.superclass] = {"n_iter": last["n_iter"], "seconds": sum(x["seconds"] for x in records),
                              "path_max_n_iter": max(x["n_iter"] for x in records)}
    return models, info


def predict(frame, models):
    # Predicted probability of the positive class, per record and superclass.
    X = frame[cfg.FEATURES].to_numpy(dtype=float)
    return pd.DataFrame({f"prob_{c}": models[c].predict_proba(X)[:, 1] for c in cfg.OUTCOMES})


def coefficients_table(models, info):
    # Per class: intercept and 776 standardised coefficients, odds ratio per 1 SD = exp(beta),
    # with the training mean and SD from the pipeline's scaler (row 15). Intercept: no odds ratio.
    rows = []
    for c in cfg.OUTCOMES:
        scaler, lr = models[c][0], models[c][-1]
        rows.append({"superclass": c, "term": "intercept", "coefficient": float(lr.intercept_[0]),
                     "odds_ratio_per_1SD": np.nan, "nonzero": True,
                     "train_mean": np.nan, "train_sd": np.nan})
        for i, f in enumerate(cfg.FEATURES):
            beta = float(lr.coef_[0, i])
            rows.append({"superclass": c, "term": f, "coefficient": beta,
                         "odds_ratio_per_1SD": float(np.exp(beta)), "nonzero": beta != 0.0,
                         "train_mean": float(scaler.mean_[i]), "train_sd": float(scaler.scale_[i])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 5. thresholds, metrics, plots
# The functions in this section, predictions_table and table_text are copied unchanged from
# scripts/03_run2_baseline.py (tested; plotting checked on fold 9 on 2026-11-08), so the
# baseline script stays exactly as it ran.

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


# ---------------------------------------------------------------- 6. notes and report
def settings_lines():
    return [
        f"Model             : L1-penalised logistic regression, one per superclass (binary relevance), outcomes {cfg.OUTCOMES}",
        f"Inputs            : config.FEATURES, {len(cfg.FEATURES)} 12SL columns (age and sex not inputs)",
        f"Penalty           : config.LASSO_PENALTY = {cfg.LASSO_PENALTY!r} -> l1_ratio = 1 "
        f"(scikit-learn {sklearn.__version__}: 'penalty' deprecated since 1.8)",
        f"C grid            : {cfg.LASSO_N_C} log-spaced values, {cfg.LASSO_C_MIN!r} to {cfg.LASSO_C_MAX!r}",
        f"Tuning            : {len(cfg.LASSO_CV_FOLDS)}-fold CV over strat_fold {cfg.LASSO_CV_FOLDS}, each held out once; "
        f"metric {cfg.LASSO_TUNING_METRIC}; best = highest mean AUROC, ties -> smallest C",
        f"Solver / max_iter / tol : {cfg.LASSO_SOLVER} / {cfg.LASSO_MAX_ITER} / {cfg.LASSO_TOL!r} (implementation choices)",
        f"Warm start        : {cfg.LASSO_WARM_START} (implementation choice): per split, C fitted in increasing order, each "
        f"from the previous solution; final models along the same path up to the best C",
        f"Class weight      : {cfg.LASSO_CLASS_WEIGHT}",
        f"Standardise       : {cfg.LASSO_STANDARDISE} (StandardScaler inside the pipeline, refit on the training part of every split)",
        f"Threshold rule    : {cfg.THRESHOLD_RULE} on fold {cfg.VALIDATION_FOLD} "
        f"(max sensitivity + specificity - 1; ties -> highest threshold; positive if prob >= threshold)",
        f"Seed              : {cfg.SEED} (random_state of every fit)",
        f"Parallel jobs     : {cfg.LASSO_N_JOBS}",
        f"Folds             : train {cfg.TRAIN_FOLDS}, validation {cfg.VALIDATION_FOLD}, test {cfg.TEST_FOLD}",
        f"AUPRC             : sklearn average_precision_score; macro = unweighted mean of the 5 classes",
        f"Cohort file       : {cfg.RUN2_COHORT_CSV}",
    ]


def write_csv(df, path, what, extra=()):
    # CSV with full-precision floats (pandas default), and a matching .txt note.
    df.to_csv(path, index=False)
    lines = [f"{path.name}", f"Written: {datetime.datetime.now():%Y-%m-%d %H:%M:%S} by scripts/04_run2_lasso.py",
             "", "WHAT IT IS", what, "", "ROWS AND COLUMNS",
             f"Rows: {len(df)}", f"Columns: {', '.join(df.columns) if len(df.columns) <= 20 else str(len(df.columns)) + ' columns: ' + ', '.join(df.columns[:6]) + ', ...'}"]
    lines += list(extra)
    lines += ["", "SETTINGS"] + settings_lines()
    path.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def fold_counts(df):
    # ECGs and positives per class, per fold present in the loaded data.
    g = df.groupby(cfg.FOLD_COLUMN)
    out = g.size().rename("ECGs").to_frame()
    for c in cfg.OUTCOMES:
        out[c] = g[c].sum()
    return out.reset_index()


def header_lines(started, mode):
    return ["Run 2, Model 1: LASSO logistic regression",
            f"Mode: {mode}",
            f"Date run: {started:%Y-%m-%d %H:%M:%S}",
            f"Script: scripts/04_run2_lasso.py (Python {platform.python_version()}, scikit-learn {sklearn.__version__}, "
            f"pandas {pd.__version__}, numpy {np.__version__}, joblib {joblib.__version__})"]


# ---------------------------------------------------------------- 7. modes
def summary_lines(state):
    # Short summary for the top of lasso_results.txt: what ran, timings, best C, non-zero features,
    # fold 9 AUROC and AUPRC, any stop and why. Exact values; no interpretation.
    lines = ["SUMMARY", f"What ran: --validation-only, {state['started']:%Y-%m-%d %H:%M:%S}; saga with warm starts "
             f"along {len(C_GRID)} C values, 8-fold CV over strat_fold {cfg.LASSO_CV_FOLDS}, "
             f"{len(cfg.OUTCOMES)} classes; fold {cfg.TEST_FOLD} not loaded."]
    lines += [f"Timing, {k}: {v:.1f} s ({v / 3600:.2f} h)" for k, v in state.get("timings", {}).items()]
    if "best" in state:
        b = state["best"]
        lines.append("Best C per class: " + "; ".join(f"{r.superclass} {r.best_C!r} (grid {r.C_index})" for r in b.itertuples()))
        if "n_nonzero_final" in b.columns:
            lines.append(f"Non-zero features per class (of {len(cfg.FEATURES)}): "
                         + "; ".join(f"{r.superclass} {r.n_nonzero_final}" for r in b.itertuples()))
    if "m9" in state:
        m = state["m9"]
        lines.append(f"Fold {cfg.VALIDATION_FOLD} AUROC: " + "; ".join(f"{r.superclass} {r.AUROC!r}" for r in m.itertuples()))
        lines.append(f"Fold {cfg.VALIDATION_FOLD} AUPRC: " + "; ".join(f"{r.superclass} {r.AUPRC!r}" for r in m.itertuples()))
    lines.append(f"Stop: {state['stop']}" if state.get("stop") else "Stop: none; run completed.")
    return lines + [""]


STATE = {}


def write_stop_report(error):
    # Called if --validation-only stops with an error: lasso_results.txt holds the summary and the reason.
    STATE["stop"] = str(error)
    if "timings" in STATE and "total" not in STATE["timings"]:
        STATE["timings"]["total (until stop)"] = time.perf_counter() - started_perf
    OUT.mkdir(parents=True, exist_ok=True)
    lines = summary_lines(STATE) + header_lines(STATE["started"], "validation-only (STOPPED)") + ["", "SETTINGS"] + settings_lines()
    RESULTS_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_validation(started, df, train, val, folds_seen):
    timings = {}
    STATE.update({"started": started, "timings": timings})
    # Step 2: tuning.
    long, coefs, timings["tuning (wall, parallel)"] = tune(train)
    wide = cv_wide(long)
    best = choose_best(wide)
    STATE["best"] = best
    split_cols = [f"AUROC_fold{k}" for k in cfg.LASSO_CV_FOLDS]
    write_csv(wide, CV_RESULTS_CSV,
              f"8-fold cross-validation over strat_fold {cfg.LASSO_CV_FOLDS} (each fold held out once): AUROC on the "
              f"held-out fold for every superclass and every C in the {cfg.LASSO_N_C}-value grid, the mean and SD "
              f"(ddof = 1) over the 8 splits, the largest saga n_iter over the 8 fits and whether all converged.",
              [f"Superclasses: {len(cfg.OUTCOMES)}; C values: {len(C_GRID)}; fits: {len(long)}",
               f"Fits not converged: {int((~long['converged']).sum())}",
               f"Tuning wall time: {timings['tuning (wall, parallel)']:.1f} s; summed fit time: {long['seconds'].sum():.1f} s"])

    # Stop if any CV fit failed to converge.
    bad = long[~long["converged"]]
    if len(bad):
        fail(f"{len(bad)} CV fits did not converge, e.g.\n{bad.head(10).to_string(index=False)}\n"
             f"cv_results.csv written for inspection.")

    # Stop if the best C is at either end of the grid for any class; grid not widened.
    edge = best[best["C_index"].isin([1, len(C_GRID)])]
    if len(edge):
        write_csv(best, BEST_C_CSV, "Best C per superclass (STOPPED: best C at the edge of the grid; no refit done).")
        fail(f"Best C at the edge of the grid for: {edge[['superclass', 'best_C', 'C_index']].to_dict('records')}. "
             f"Stopped; grid not widened. cv_results.csv and best_c.csv written.")

    # Step 3: stability table, refit, coefficients.
    stability = stability_table(best, coefs)
    t0 = time.perf_counter()
    models, info = refit(train, best)
    timings["refits (wall, parallel)"] = time.perf_counter() - t0
    coef = coefficients_table(models, info)
    nonzero = coef[coef["term"] != "intercept"].groupby("superclass", sort=False)["nonzero"].sum()
    best["n_nonzero_final"] = best["superclass"].map(nonzero).astype(int)
    best["final_n_iter"] = best["superclass"].map({c: info[c]["n_iter"] for c in cfg.OUTCOMES})

    # Step 4: fold 9.
    val_probs = predict(val, models)
    val_pred = predictions_table(val, val_probs)
    thr_table, thresholds = fold9_thresholds(val, val_probs)
    m9 = metrics_table(val, val_probs, thresholds)
    STATE["m9"] = m9

    # Step 5: outputs and notes.
    write_csv(best, BEST_C_CSV,
              f"Best C per superclass: highest mean CV AUROC over the 8 splits; exact ties take the smallest C "
              f"(n_C_tied = number of C values at the maximum). C_index is the 1-based position in the grid "
              f"(1 to {len(C_GRID)}). n_nonzero_final: non-zero coefficients (of {len(cfg.FEATURES)}) in the final "
              f"model refitted on folds {cfg.TRAIN_FOLDS}; final_n_iter: its saga iterations.")
    write_csv(stability, STABILITY_CSV,
              f"Feature stability: one row per feature ({len(cfg.FEATURES)}), one column per superclass; each cell is "
              f"the number of the {len(cfg.LASSO_CV_FOLDS)} CV fits, at that class's best C, in which the feature's "
              f"coefficient is non-zero (exactly != 0.0).",
              [f"Features non-zero in all 8 fits: " + ", ".join(f"{c} {int((stability[c] == 8).sum())}" for c in cfg.OUTCOMES),
               f"Features non-zero in at least 1 fit: " + ", ".join(f"{c} {int((stability[c] >= 1).sum())}" for c in cfg.OUTCOMES)])
    write_csv(coef, COEF_CSV,
              f"Final-model coefficients per superclass (refitted on folds {cfg.TRAIN_FOLDS} at the best C): intercept "
              f"and {len(cfg.FEATURES)} standardised coefficients (per 1 SD of the feature in the training folds), odds "
              f"ratio per 1 SD = exp(coefficient); nonzero = coefficient != 0.0. train_mean and train_sd are the "
              f"pipeline scaler's mean and SD (ddof = 0). The intercept has no odds ratio per 1 SD (empty). Fitted with "
              f"class_weight = {cfg.LASSO_CLASS_WEIGHT}, so the intercept reflects the reweighted classes.",
              [f"Rows per superclass: {1 + len(cfg.FEATURES)}",
               "Non-zero coefficients: " + ", ".join(f"{c} {int(nonzero[c])}" for c in cfg.OUTCOMES)])
    write_csv(val_pred, FOLD9_PRED_CSV,
              f"Fold {cfg.VALIDATION_FOLD} predicted probabilities, one row per ECG: ecg_id, patient_id, sex "
              f"(0 = male, 1 = female), age_band, the 5 true labels, prob_<superclass> for the 5 final models.",
              [f"ECGs: {len(val_pred)}"] + [f"Positives {c}: {int(val[c].sum())}" for c in cfg.OUTCOMES])
    write_csv(thr_table, THRESHOLDS_CSV,
              f"Youden threshold per superclass, set on fold {cfg.VALIDATION_FOLD}: the predicted probability "
              f"that maximises sensitivity + specificity - 1 on the fold {cfg.VALIDATION_FOLD} ROC curve "
              f"(all distinct probabilities considered). If several tie, the highest is taken; "
              f"n_thresholds_tied gives the number tied. A record is positive if prob >= threshold.",
              [f"Ties: {r.superclass} {r.n_thresholds_tied} threshold(s) at the maximum J" for r in thr_table.itertuples()])
    write_csv(m9, METRICS9_CSV,
              f"Fold {cfg.VALIDATION_FOLD} metrics per superclass: AUROC, AUPRC (average precision), and at the "
              f"fold {cfg.VALIDATION_FOLD} Youden threshold: sensitivity, specificity, TP, FP, TN, FN. "
              f"Macro row: unweighted mean of the 5 AUROCs and of the 5 AUPRCs; other macro cells empty.",
              [f"ECGs: {len(val)}"])

    # Step 6: report.
    timings["total"] = time.perf_counter() - started_perf
    lines = summary_lines(STATE) + header_lines(started, "validation-only (fold 10 not loaded)")
    lines += ["", "SETTINGS"] + settings_lines() + [
        "", "COUNTS PER FOLD (ECGs and positives per superclass)", table_text(fold_counts(df)),
        "", f"Training rows (folds {cfg.TRAIN_FOLDS}): {len(train)}",
        f"Validation rows (fold {cfg.VALIDATION_FOLD}): {len(val)}",
        f"Test rows (fold {cfg.TEST_FOLD}): not loaded (validation-only)",
        f"Patient separation checked over folds {folds_seen}: no patient_id in two folds",
        "", "TIMINGS (seconds)"] + [f"  {k}: {v:.1f}" for k, v in timings.items()] + [
        f"  summed CV fit time (serial equivalent): {long['seconds'].sum():.1f}",
        f"  CV fits: {len(long)}, all converged; largest n_iter: {int(long['n_iter'].max())}",
        "", "BEST C PER SUPERCLASS", table_text(best),
        "", "FEATURE STABILITY SUMMARY (of 8 CV fits at the best C)",
        "  non-zero in all 8 fits: " + ", ".join(f"{c} {int((stability[c] == 8).sum())}" for c in cfg.OUTCOMES),
        "  non-zero in >= 1 fit : " + ", ".join(f"{c} {int((stability[c] >= 1).sum())}" for c in cfg.OUTCOMES),
        "", f"THRESHOLDS (Youden, fold {cfg.VALIDATION_FOLD})", table_text(thr_table),
        "", f"METRICS, FOLD {cfg.VALIDATION_FOLD} (validation)", table_text(m9),
        "", f"FOLD {cfg.TEST_FOLD}: not loaded, not scored (validation-only run)."]
    RESULTS_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def run_full(started, train, val, test):
    # Full run: no re-tuning. Read best_c.csv, refit, check fold 9 matches exactly, then fold 10.
    for p in [BEST_C_CSV, THRESHOLDS_CSV, FOLD9_PRED_CSV, RESULTS_TXT]:
        if not p.exists():
            fail(f"Run with --validation-only first; missing {p.name}")
    best = pd.read_csv(BEST_C_CSV, float_precision="round_trip")
    if list(best["superclass"]) != cfg.OUTCOMES or "n_nonzero_final" not in best.columns:
        fail("best_c.csv is incomplete (validation-only run did not finish)")
    # The stored C must be the grid value at its index (guards against an edited file).
    for r in best.itertuples():
        if r.best_C != C_GRID[r.C_index - 1]:
            fail(f"best_c.csv: C for {r.superclass} is not grid value {r.C_index}")
    models, info = refit(train, best[["superclass", "best_C"]])
    val_probs = predict(val, models)
    val_pred = predictions_table(val, val_probs)
    thr_table, thresholds = fold9_thresholds(val, val_probs)
    old_thr = pd.read_csv(THRESHOLDS_CSV, float_precision="round_trip")
    old_pred = pd.read_csv(FOLD9_PRED_CSV, float_precision="round_trip")
    if not np.array_equal(old_thr["threshold"].to_numpy(), thr_table["threshold"].to_numpy()):
        fail("Refitted fold 9 thresholds differ from the validation-only thresholds.csv")
    if not (old_pred[cfg.ID_COLUMN].equals(val_pred[cfg.ID_COLUMN])
            and np.array_equal(old_pred[PROB_COLUMNS].to_numpy(), val_pred[PROB_COLUMNS].to_numpy())):
        fail("Refitted fold 9 probabilities differ from the validation-only fold9_predictions.csv")

    # Fold 10, once. Predictions are written first, so a later failure still counts as the evaluation.
    assert_not_test(train, "fitting", allowed=set(cfg.TRAIN_FOLDS))
    test_probs = predict(test, models)
    test_pred = predictions_table(test, test_probs)
    write_csv(test_pred, FOLD10_PRED_CSV,
              f"Fold {cfg.TEST_FOLD} (test) predicted probabilities, evaluated once, one row per ECG: ecg_id, "
              f"patient_id, sex (0 = male, 1 = female), age_band, the 5 true labels, prob_<superclass>.",
              [f"ECGs: {len(test_pred)}"] + [f"Positives {c}: {int(test[c].sum())}" for c in cfg.OUTCOMES])
    m10 = metrics_table(test, test_probs, thresholds)
    write_csv(m10, METRICS10_CSV,
              f"Fold {cfg.TEST_FOLD} (test) metrics per superclass, evaluated once: AUROC, AUPRC (average "
              f"precision), and at the fold {cfg.VALIDATION_FOLD} Youden thresholds: sensitivity, specificity, "
              f"TP, FP, TN, FN. Macro row: unweighted mean of the 5 AUROCs and of the 5 AUPRCs.",
              [f"ECGs: {len(test)}"])
    pngs = plot_curves(test, test_probs, thresholds)

    # Append the fold 10 section to the validation-only report.
    lines = ["", "=" * 80] + header_lines(started, "full (fold 10 evaluated once; tuning not repeated)") + [
        f"Best C read from best_c.csv; refit on folds {cfg.TRAIN_FOLDS}; fold 9 probabilities and thresholds "
        f"checked identical to the validation-only files.",
        f"Test rows (fold {cfg.TEST_FOLD}): {len(test)}",
        f"Patients shared between test fold and other folds: "
        f"{len(set(test[cfg.PATIENT_COLUMN]) & (set(train[cfg.PATIENT_COLUMN]) | set(val[cfg.PATIENT_COLUMN])))}",
        f"Curves written: {len(pngs)} PNG files",
        f"Full-run time: {time.perf_counter() - started_perf:.1f} s",
        "", f"METRICS, FOLD {cfg.TEST_FOLD} (test, evaluated once, at fold {cfg.VALIDATION_FOLD} thresholds)",
        table_text(m10)]
    with open(RESULTS_TXT, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(mode):
    global started_perf
    started_perf = time.perf_counter()
    started = datetime.datetime.now()
    print(f"Run 2, Model 1 LASSO: {mode}")

    # Step 0: fold 10 is evaluated once; if it has been, stop before doing anything.
    if FOLD10_PRED_CSV.exists():
        fail(f"{FOLD10_PRED_CSV} already exists: fold {cfg.TEST_FOLD} has been evaluated. Not re-running.")
    check_settings()

    # Step 1: load, check patient separation, split.
    drop_test = mode != "full"
    df = load_cohort(drop_test)
    folds_seen = check_patient_separation(df)
    train, val, test = split(df, drop_test)
    print(f"Rows: train {len(train)}, validation {len(val)}, test {len(test) if test is not None else 'not loaded'}; "
          f"no patient_id in two folds (folds {folds_seen})")

    if mode == "time":
        time_only(train)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if mode == "validation":
        try:
            run_validation(started, df, train, val, folds_seen)
        except LassoError as e:
            write_stop_report(e)
            raise
    else:
        run_full(started, train, val, test)
    print(f"\nOutputs in {OUT}")


started_perf = None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--time-only", action="store_true",
                       help="time single fits and estimate the run time; writes nothing")
    group.add_argument("--validation-only", action="store_true",
                       help="tune on folds 1 to 8, refit, write fold 9 outputs; fold 10 is not loaded or scored")
    args = parser.parse_args()
    try:
        main("time" if args.time_only else "validation" if args.validation_only else "full")
    except LassoError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
