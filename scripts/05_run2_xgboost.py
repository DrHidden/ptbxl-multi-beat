#!/usr/bin/env python3
"""Run 2, Model 2: XGBoost on the 772 distinct 12SL features.

Purpose : fits one gradient-boosted tree model per diagnostic superclass (binary relevance) on
          config.XGB_INPUTS (= FEATURES_DISTINCT, 772 columns). Hyperparameters are tuned per
          superclass by randomized search: 50 combinations, sampled once with config.SEED and
          shared by every class, each scored by 8-fold cross-validation over strat_fold 1 to 8
          (each fold held out once) on AUROC. Every fit uses early stopping on fold 9 and predicts
          at its best iteration. Each class is then refitted on folds 1 to 8 with its best
          combination (early stopping on fold 9). Fold 9 gives probabilities, AUROC, AUPRC and a
          Youden threshold per class. Fold 10 is evaluated once, at the fold 9 thresholds.
          Working doc, Model 2 table; row numbers are given in the comments.
Inputs  : config.RUN2_COHORT_CSV (data/cleaned/run2.csv). Every setting comes from
          scripts/config.py (sections 2, 4, 5, 7, 10 and 12); this script defines none of its own.
Outputs : in config.XGB_OUTPUT_DIR (results/run2_xgboost/), each CSV with a .txt note:
            --time-only       : nothing written; prints one timed CV fit and an estimate.
            --validation-only : search_space.csv, cv_results.csv, best_params.csv,
                                fold9_predictions.csv, thresholds.csv, metrics_fold9.csv,
                                models/xgb_<class>.json (final models, XGBoost native JSON),
                                xgboost_results.txt.
            full run          : reads best_params.csv (no re-tuning), refits, checks fold 9 matches the
                                validation-only files exactly, then writes fold10_predictions.csv,
                                metrics_fold10.csv, roc_<class>.png, pr_<class>.png, and appends
                                the fold 10 section to xgboost_results.txt.
Usage   : .venv\\Scripts\\python.exe scripts/05_run2_xgboost.py --time-only        (step 0: run-time estimate)
          .venv\\Scripts\\python.exe scripts/05_run2_xgboost.py --validation-only  (step 1: tuning and fold 9)
          .venv\\Scripts\\python.exe scripts/05_run2_xgboost.py                    (step 2: fold 10, once)
Rules   : - Fold 10 is never used for tuning, fitting, early stopping or thresholds (stop otherwise).
          - Fold 10 is evaluated once: stop if fold10_predictions.csv already exists.
          - In --time-only and --validation-only modes fold 10 rows are discarded right after
            reading the cohort file, before any other step.
          - No patient_id may appear in two folds; stop otherwise.
          - Each config.DUPLICATES pair must be exactly equal on the rows read; stop otherwise.
          - Age and sex are not inputs (row 2); stop if any age or sex column is an input.
          - Final model with best_iteration within XGB_CEILING_MARGIN rounds of the XGB_N_ESTIMATORS
            ceiling: flagged in --validation-only; the full run stops before fold 10.
          - Search ranges are never widened by this script; the edge check only reports.
          - Long modes (--validation-only, full) block Windows sleep for the run plus a grace period.
          - SHAP is not computed here (later, separate step, from the saved models).
          - No bootstrap here.
"""
import argparse
import ctypes
import datetime
import platform
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)

import config as cfg  # all settings; this script defines none of its own

OUT = cfg.XGB_OUTPUT_DIR
MODELS = cfg.XGB_MODELS_DIR
SEARCH_CSV = OUT / "search_space.csv"
CV_RESULTS_CSV = OUT / "cv_results.csv"
BEST_CSV = OUT / "best_params.csv"
FOLD9_PRED_CSV = OUT / "fold9_predictions.csv"
FOLD10_PRED_CSV = OUT / "fold10_predictions.csv"
THRESHOLDS_CSV = OUT / "thresholds.csv"
METRICS9_CSV = OUT / "metrics_fold9.csv"
METRICS10_CSV = OUT / "metrics_fold10.csv"
RESULTS_TXT = OUT / "xgboost_results.txt"

ID_COLUMNS = [cfg.ID_COLUMN, cfg.PATIENT_COLUMN, cfg.SEX_COLUMN, "age_band"]
PROB_COLUMNS = [f"prob_{c}" for c in cfg.OUTCOMES]
INPUTS = list(cfg.XGB_INPUTS)
DUP_DROPPED = [d for d, _ in cfg.DUPLICATES]          # read only for the equality check, never inputs
PARAM_NAMES = list(cfg.XGB_SEARCH_SPACE)               # sampling order (config section 12)
CEILING_LIMIT = cfg.XGB_N_ESTIMATORS - cfg.XGB_CEILING_MARGIN  # best_iteration >= this = near the ceiling

# Plot colours: dataviz skill reference palette (same as 03_run2_baseline.py and 04_run2_lasso.py).
PLOT_SURFACE = "#fcfcfb"
PLOT_SERIES = "#2a78d6"
PLOT_TEXT = "#0b0b0b"
PLOT_TEXT_2 = "#52514e"
PLOT_GRID = "#e4e3df"


class XgbError(Exception):
    pass


def fail(msg):
    raise XgbError(msg)


# ---------------------------------------------------------------- 0. settings checks
def check_settings():
    # The script supports exactly the design in config section 12; stop on anything else.
    if INPUTS != cfg.FEATURES_DISTINCT:
        fail("XGB_INPUTS must be exactly FEATURES_DISTINCT (Model 2 row 2)")
    if len(INPUTS) != cfg.N_FEATURES_DISTINCT:
        fail(f"Inputs have {len(INPUTS)} names, expected {cfg.N_FEATURES_DISTINCT}")
    # Age and sex are not inputs (row 2).
    banned = {cfg.AGE_COLUMN, cfg.SEX_COLUMN, "age_band", "age_recoded"}
    clash = [f for f in INPUTS if f in banned]
    if clash:
        fail(f"Age or sex columns found in the inputs: {clash}")
    clash = [d for d in DUP_DROPPED if d in INPUTS]
    if clash:
        fail(f"Dropped duplicate columns found in the inputs: {clash}")
    if cfg.XGB_STANDARDISE is not False:
        fail("XGB_STANDARDISE must be False (row 3)")
    if cfg.XGB_SCALE_POS_WEIGHT != "neg/pos":
        fail(f"XGB_SCALE_POS_WEIGHT {cfg.XGB_SCALE_POS_WEIGHT!r} not supported; only 'neg/pos' (row 4)")
    if list(cfg.XGB_CV_FOLDS) != list(cfg.TRAIN_FOLDS):
        fail("XGB_CV_FOLDS must equal TRAIN_FOLDS (row 5)")
    if cfg.XGB_EARLY_STOPPING_FOLD != cfg.VALIDATION_FOLD:
        fail("XGB_EARLY_STOPPING_FOLD must be VALIDATION_FOLD (rows 6, 7)")
    if cfg.THRESHOLD_RULE != "youden":
        fail(f"THRESHOLD_RULE {cfg.THRESHOLD_RULE!r} not supported; only 'youden'")
    if cfg.TEST_FOLD in cfg.TRAIN_FOLDS or cfg.TEST_FOLD == cfg.VALIDATION_FOLD:
        fail("config folds: TEST_FOLD overlaps TRAIN_FOLDS or VALIDATION_FOLD")
    if cfg.VALIDATION_FOLD in cfg.TRAIN_FOLDS:
        fail("config folds: VALIDATION_FOLD is inside TRAIN_FOLDS")
    if cfg.XGB_TIME_CLASS not in cfg.OUTCOMES:
        fail(f"XGB_TIME_CLASS {cfg.XGB_TIME_CLASS!r} is not in OUTCOMES")
    scales = {s for _, s in cfg.XGB_SEARCH_SPACE.values()}
    if not scales <= {"uniform", "integer", "log-uniform"}:
        fail(f"Unknown sampling scales in XGB_SEARCH_SPACE: {sorted(scales)}")


# ---------------------------------------------------------------- 1. search space
def sample_search_space():
    # Sampled ONCE with numpy's generator seeded with SEED; the same combinations serve every class
    # (row 5). One vector of XGB_N_SEARCH values per parameter, drawn in XGB_SEARCH_SPACE order, so
    # the table is fully determined by the config.
    rng = np.random.default_rng(cfg.SEED)
    n = cfg.XGB_N_SEARCH
    table = {"combination": np.arange(1, n + 1)}
    for name, ((lo, hi), scale) in cfg.XGB_SEARCH_SPACE.items():
        if scale == "uniform":
            table[name] = rng.uniform(lo, hi, n)
        elif scale == "integer":
            table[name] = rng.integers(lo, hi, size=n, endpoint=True)  # both ends included
        else:  # log-uniform: uniform on the log scale
            table[name] = np.exp(rng.uniform(np.log(lo), np.log(hi), n))
    return pd.DataFrame(table)


def params_of(row):
    # The 5 tuned hyperparameters of one combination, as plain Python numbers.
    return {name: (int(row[name]) if name == "max_depth" else float(row[name])) for name in PARAM_NAMES}


def position(name, value):
    # Position of a value inside its range on the sampling scale: 0 = low edge, 1 = high edge.
    (lo, hi), scale = cfg.XGB_SEARCH_SPACE[name]
    if scale == "log-uniform":
        return (np.log(value) - np.log(lo)) / (np.log(hi) - np.log(lo))
    return (value - lo) / (hi - lo)


# ---------------------------------------------------------------- 2. one fit
def fit_one(X_train, y_train, X_stop, y_stop, params, X_eval=None):
    # One XGBoost fit. scale_pos_weight = negatives / positives on THESE training rows only (row 4).
    # Early stopping on the fold 9 rows (X_stop, y_stop): eval metric AUC, 100 rounds without
    # improvement, ceiling XGB_N_ESTIMATORS rounds (row 6). XGBoost keeps the first round with the
    # best fold 9 AUC as best_iteration. Predictions always use rounds 0 to best_iteration.
    # Objective: XGBClassifier default for 0/1 labels, binary:logistic. reg_lambda, reg_alpha and
    # gamma are not set (XGBoost defaults, row 5). No monotonic constraints (row 9). Single-threaded
    # (XGB_THREADS_PER_FIT) and seeded, so the result does not depend on scheduling.
    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    spw = n_neg / n_pos
    model = xgb.XGBClassifier(
        n_estimators=cfg.XGB_N_ESTIMATORS,
        early_stopping_rounds=cfg.XGB_EARLY_STOPPING_ROUNDS,
        eval_metric=cfg.XGB_EVAL_METRIC,
        tree_method=cfg.XGB_TREE_METHOD,
        n_jobs=cfg.XGB_THREADS_PER_FIT,
        random_state=cfg.SEED,
        scale_pos_weight=spw,
        **params)
    t0 = time.perf_counter()
    model.fit(X_train, y_train, eval_set=[(X_stop, y_stop)], verbose=False)
    seconds = time.perf_counter() - t0
    best_it = int(model.best_iteration)
    prob = None if X_eval is None else predict_model(model, best_it, X_eval)
    return {"model": model, "best_iteration": best_it, "seconds": seconds,
            "scale_pos_weight": spw, "prob": prob}


def predict_model(model, best_it, X):
    # Probability of the positive class at the best iteration (rounds 0 to best_iteration).
    return model.predict_proba(X, iteration_range=(0, best_it + 1))[:, 1].astype(np.float64)


# ---------------------------------------------------------------- 3. data
def load_cohort(drop_test):
    # Read only the columns needed from run2.csv. The dropped copy of each DUPLICATES pair is read
    # only for the equality check below; it is never an input.
    path = cfg.RUN2_COHORT_CSV
    if not path.exists():
        fail(f"Cohort file missing: {path}")
    needed = ID_COLUMNS + [cfg.FOLD_COLUMN] + cfg.OUTCOMES + INPUTS + DUP_DROPPED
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


def check_duplicates(df):
    # Each DUPLICATES pair must be exactly equal on the rows read (config section 5), otherwise
    # dropping one copy would remove information.
    for dropped, kept in cfg.DUPLICATES:
        if not df[dropped].equals(df[kept]):
            n_diff = int((df[dropped] != df[kept]).sum())
            fail(f"DUPLICATES pair ({dropped}, {kept}) is not exactly equal on the {len(df)} rows read "
                 f"({n_diff} rows differ)")
    return len(df)


# check_patient_separation, split and assert_not_test: copied unchanged from scripts/04_run2_lasso.py.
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


def arrays(train, val):
    # Inputs as float64 arrays (no scaling, row 3), labels as an (n, 5) integer array.
    # Fold 9 is used only for early stopping here (rows 6, 7).
    assert_not_test(train, "tuning and fitting", allowed=set(cfg.TRAIN_FOLDS))
    assert_not_test(val, "early stopping", allowed={cfg.XGB_EARLY_STOPPING_FOLD})
    return (train[INPUTS].to_numpy(dtype=float), train[cfg.OUTCOMES].to_numpy(),
            train[cfg.FOLD_COLUMN].to_numpy(),
            val[INPUTS].to_numpy(dtype=float), val[cfg.OUTCOMES].to_numpy())


# ---------------------------------------------------------------- 4. timing (--time-only)
def time_only(train, val):
    # Times ONE real CV fit: class XGB_TIME_CLASS, last CV fold held out, the slowest-looking
    # combination (lowest learning rate, then deepest trees). Writes nothing.
    space = sample_search_space()
    pick = space.sort_values(["learning_rate", "max_depth", "combination"],
                             ascending=[True, False, True]).iloc[0]
    params = params_of(pick)
    cls = cfg.XGB_TIME_CLASS
    ci = cfg.OUTCOMES.index(cls)
    held = cfg.XGB_CV_FOLDS[-1]
    X, Y, folds, Xs, Ys = arrays(train, val)
    tr, te = folds != held, folds == held
    print(f"Timed CV fit: class {cls}, training folds {sorted(int(f) for f in set(folds[tr]))} ({int(tr.sum())} rows, "
          f"{len(INPUTS)} features), held-out fold {held} ({int(te.sum())} rows), early stopping on fold "
          f"{cfg.XGB_EARLY_STOPPING_FOLD} ({len(Ys)} rows)")
    print(f"Combination {int(pick['combination'])} of {cfg.XGB_N_SEARCH}: "
          + ", ".join(f"{k} = {v!r}" for k, v in params.items()))
    r = fit_one(X[tr], Y[tr, ci], Xs, Ys[:, ci], params, X[te])
    auc = roc_auc_score(Y[te, ci], r["prob"])
    print(f"Seconds: {r['seconds']:.2f}; best_iteration: {r['best_iteration']} (ceiling {cfg.XGB_N_ESTIMATORS}); "
          f"scale_pos_weight: {r['scale_pos_weight']!r}; held-out AUROC: {auc!r}")
    n_fits = len(cfg.OUTCOMES) * cfg.XGB_N_SEARCH * len(cfg.XGB_CV_FOLDS)
    cv_sec = n_fits * r["seconds"] / cfg.XGB_N_JOBS
    refit_sec = np.ceil(len(cfg.OUTCOMES) / cfg.XGB_N_JOBS) * r["seconds"]
    print(f"Estimate: {n_fits} CV fits over {cfg.XGB_N_JOBS} workers: about {cv_sec / 3600:.2f} h; "
          f"plus {len(cfg.OUTCOMES)} refits (parallel): about {refit_sec / 60:.1f} min. "
          f"Total about {(cv_sec + refit_sec) / 3600:.2f} h.")
    print("Note: one class, one split, the slowest-looking combination; other fits may be faster or slower.")


# ---------------------------------------------------------------- 5. tuning
def cv_task(X, Y, folds, Xs, Ys, ci, combo, params, k):
    # One CV fit: class ci, one combination, fold k held out. Fits on the 7 other training folds,
    # early stopping on fold 9, AUROC on fold k (row 5). Runs in a worker process.
    tr, te = folds != k, folds == k
    r = fit_one(X[tr], Y[tr, ci], Xs, Ys[:, ci], params, X[te])
    return {"ci": ci, "combination": combo, "held_out_fold": k,
            "AUROC": roc_auc_score(Y[te, ci], r["prob"]),
            "best_iteration": r["best_iteration"], "seconds": r["seconds"]}


def tune(train, val, space):
    # 8 splits x 50 combinations x 5 classes = 2,000 fits, over XGB_N_JOBS workers (row 5).
    X, Y, folds, Xs, Ys = arrays(train, val)
    tasks = [(ci, int(row["combination"]), params_of(row), k)
             for ci in range(len(cfg.OUTCOMES)) for _, row in space.iterrows() for k in cfg.XGB_CV_FOLDS]
    t0 = time.perf_counter()
    out = joblib.Parallel(n_jobs=cfg.XGB_N_JOBS, verbose=10)(
        joblib.delayed(cv_task)(X, Y, folds, Xs, Ys, ci, combo, params, k) for ci, combo, params, k in tasks)
    seconds = time.perf_counter() - t0
    long = pd.DataFrame(out)
    long.insert(0, "superclass", [cfg.OUTCOMES[i] for i in long["ci"]])
    long = long.drop(columns="ci")
    long["near_ceiling"] = long["best_iteration"] >= CEILING_LIMIT
    return long, seconds


def cv_wide(long, space):
    # cv_results.csv: per class and combination, the 5 hyperparameters, AUROC of each split, mean,
    # SD (ddof = 1), best_iteration of each split and the number of fits near the ceiling.
    auc = long.pivot_table(index=["superclass", "combination"], columns="held_out_fold", values="AUROC")
    auc.columns = [f"AUROC_fold{k}" for k in auc.columns]
    auc_cols = list(auc.columns)
    auc["AUROC_mean"] = auc[auc_cols].mean(axis=1)
    auc["AUROC_sd"] = auc[auc_cols].std(axis=1, ddof=1)
    it = long.pivot_table(index=["superclass", "combination"], columns="held_out_fold", values="best_iteration")
    it.columns = [f"best_iteration_fold{k}" for k in it.columns]
    near = long.groupby(["superclass", "combination"])["near_ceiling"].sum().rename("n_near_ceiling")
    wide = auc.join(it.astype(int)).join(near.astype(int)).reset_index()
    wide = wide.merge(space, on="combination", how="left")
    wide["superclass"] = pd.Categorical(wide["superclass"], cfg.OUTCOMES, ordered=True)
    wide = wide.sort_values(["superclass", "combination"]).reset_index(drop=True)
    wide["superclass"] = wide["superclass"].astype(str)
    return wide[["superclass", "combination"] + PARAM_NAMES + auc_cols + ["AUROC_mean", "AUROC_sd"]
                + list(it.columns) + ["n_near_ceiling"]]


def ranked(wide, c):
    # Combinations of one class, best first: highest mean AUROC, exact ties -> lowest combination number.
    w = wide[wide["superclass"] == c]
    return w.sort_values(["AUROC_mean", "combination"], ascending=[False, True])


def choose_best(wide):
    # Best combination per class (row 5); ties reported as n_combinations_tied.
    rows = []
    for c in cfg.OUTCOMES:
        r = ranked(wide, c)
        pick = r.iloc[0]
        rows.append({"superclass": c, "combination": int(pick["combination"]), **params_of(pick),
                     "AUROC_mean": float(pick["AUROC_mean"]), "AUROC_sd": float(pick["AUROC_sd"]),
                     "n_combinations_tied": int((r["AUROC_mean"] == pick["AUROC_mean"]).sum())})
    return pd.DataFrame(rows)


def edge_check_lines(wide, space):
    # Edge check (row 5): for each class, the best and top XGB_EDGE_TOP_N combinations, each
    # hyperparameter's value and its position in the range on the sampling scale (0 = low edge,
    # 1 = high edge). Reported only; ranges are never widened by this script.
    lines = [f"Position = (value - low) / (high - low) on the sampling scale (log scale for log-uniform); "
             f"0 = low edge, 1 = high edge. Rank 1 is the best combination."]
    lines.append("Ranges and sampled values (all 50 combinations):")
    for name, ((lo, hi), scale) in cfg.XGB_SEARCH_SPACE.items():
        v = space[name]
        lines.append(f"  {name}: range {lo!r} to {hi!r} ({scale}); sampled min {v.min()!r} (position "
                     f"{position(name, v.min())!r}), max {v.max()!r} (position {position(name, v.max())!r})")
    for c in cfg.OUTCOMES:
        top = ranked(wide, c).head(cfg.XGB_EDGE_TOP_N)
        rows = []
        for rank, r in enumerate(top.itertuples(), start=1):
            row = {"rank": rank, "combination": int(r.combination), "AUROC_mean": float(r.AUROC_mean)}
            for name in PARAM_NAMES:
                v = getattr(r, name)
                row[name] = int(v) if name == "max_depth" else float(v)
                row[f"pos_{name}"] = float(position(name, v))
            rows.append(row)
        lines += ["", f"{c}:", table_text(pd.DataFrame(rows))]
    return lines


# ---------------------------------------------------------------- 6. final models
def refit_task(X, y, Xs, ys, params):
    # Final model for one class: folds 1 to 8, its best combination, early stopping on fold 9.
    return fit_one(X, y, Xs, ys, params)


def refit(train, val, best):
    # Refit each class on all of folds 1 to 8 with its best combination, 5 classes in parallel.
    X, Y, _, Xs, Ys = arrays(train, val)
    out = joblib.Parallel(n_jobs=cfg.XGB_N_JOBS)(
        joblib.delayed(refit_task)(X, Y[:, cfg.OUTCOMES.index(r["superclass"])], Xs,
                                   Ys[:, cfg.OUTCOMES.index(r["superclass"])], params_of(r))
        for _, r in best.iterrows())
    return {r["superclass"]: o for (_, r), o in zip(best.iterrows(), out)}


def predict(frame, fits):
    # Predicted probability of the positive class at each final model's best iteration.
    X = frame[INPUTS].to_numpy(dtype=float)
    return pd.DataFrame({f"prob_{c}": predict_model(fits[c]["model"], fits[c]["best_iteration"], X)
                         for c in cfg.OUTCOMES})


# ---------------------------------------------------------------- 7. thresholds, metrics, plots
# The functions in this section (predictions_table, youden_threshold, thresholded, metrics_table,
# table_text, plot_curves, fold9_thresholds) are copied unchanged from scripts/04_run2_lasso.py
# (itself copied from 03_run2_baseline.py), so all models are scored identically.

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


# ---------------------------------------------------------------- 8. notes and report
def settings_lines():
    ranges = "; ".join(f"{n} {lo!r} to {hi!r} ({s})" for n, ((lo, hi), s) in cfg.XGB_SEARCH_SPACE.items())
    return [
        f"Model             : XGBoost (XGBClassifier, binary:logistic), one per superclass (binary relevance), outcomes {cfg.OUTCOMES}",
        f"Inputs            : config.XGB_INPUTS = FEATURES_DISTINCT, {len(INPUTS)} 12SL columns (age and sex not inputs; "
        f"duplicates removed: {[d for d, _ in cfg.DUPLICATES]})",
        f"Scaling           : none (XGB_STANDARDISE = {cfg.XGB_STANDARDISE})",
        f"Class imbalance   : scale_pos_weight = negatives / positives on the training rows of each fit",
        f"Search            : randomized, {cfg.XGB_N_SEARCH} combinations sampled once with numpy default_rng(SEED = {cfg.SEED}), "
        f"same for every class; {ranges}; reg_lambda, reg_alpha, gamma at XGBoost defaults",
        f"Tuning            : {len(cfg.XGB_CV_FOLDS)}-fold CV over strat_fold {cfg.XGB_CV_FOLDS}, each held out once; AUROC on the "
        f"held-out fold; best = highest mean AUROC, ties -> lowest combination number",
        f"Early stopping    : eval_set fold {cfg.XGB_EARLY_STOPPING_FOLD}, eval_metric {cfg.XGB_EVAL_METRIC!r}, "
        f"early_stopping_rounds {cfg.XGB_EARLY_STOPPING_ROUNDS}, n_estimators ceiling {cfg.XGB_N_ESTIMATORS}; "
        f"predictions at best_iteration; near ceiling = best_iteration >= {CEILING_LIMIT}",
        f"tree_method / threads per fit / workers : {cfg.XGB_TREE_METHOD} / {cfg.XGB_THREADS_PER_FIT} / {cfg.XGB_N_JOBS} "
        f"(implementation choices)",
        f"Threshold rule    : {cfg.THRESHOLD_RULE} on fold {cfg.VALIDATION_FOLD} "
        f"(max sensitivity + specificity - 1; ties -> highest threshold; positive if prob >= threshold)",
        f"Seed              : {cfg.SEED} (search sampling and random_state of every fit)",
        f"Folds             : train {cfg.TRAIN_FOLDS}, validation {cfg.VALIDATION_FOLD}, test {cfg.TEST_FOLD}",
        f"AUPRC             : sklearn average_precision_score; macro = unweighted mean of the 5 classes",
        f"Cohort file       : {cfg.repo_path(cfg.RUN2_COHORT_CSV)}",
    ]


def write_csv(df, path, what, extra=()):
    # CSV with full-precision floats (pandas default), and a matching .txt note.
    df.to_csv(path, index=False)
    lines = [f"{path.name}", f"Written: {datetime.datetime.now():%Y-%m-%d %H:%M:%S} by scripts/05_run2_xgboost.py",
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
    return ["Run 2, Model 2: XGBoost",
            f"Mode: {mode}",
            f"Date run: {started:%Y-%m-%d %H:%M:%S}",
            f"Script: scripts/05_run2_xgboost.py (Python {platform.python_version()} at {cfg.repo_path(sys.executable)}, "
            f"xgboost {xgb.__version__}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}, "
            f"numpy {np.__version__}, joblib {joblib.__version__})"]


# ---------------------------------------------------------------- 9. keep Windows awake
class KeepAwake:
    # Blocks Windows sleep for a long run: SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    # = 0x80000001 from the main thread (which stays alive for the whole run). On exit, success or
    # error, the request is kept for XGB_KEEP_AWAKE_GRACE_MINUTES, then released with ES_CONTINUOUS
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
        mins = cfg.XGB_KEEP_AWAKE_GRACE_MINUTES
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


# ---------------------------------------------------------------- 10. modes
def summary_lines(state):
    # Short summary for the top of xgboost_results.txt: what ran, timings, best combinations,
    # ceiling counts, fold 9 AUROC and AUPRC, any stop and why. Exact values; no interpretation.
    lines = ["SUMMARY", f"What ran: --validation-only, {state['started']:%Y-%m-%d %H:%M:%S}; randomized search, "
             f"{cfg.XGB_N_SEARCH} combinations x {len(cfg.XGB_CV_FOLDS)} CV splits x {len(cfg.OUTCOMES)} classes; "
             f"fold {cfg.TEST_FOLD} not loaded."]
    lines += [f"Timing, {k}: {v:.1f} s ({v / 3600:.2f} h)" for k, v in state.get("timings", {}).items()]
    if "best" in state:
        b = state["best"]
        lines.append("Best combination per class: " + "; ".join(f"{r.superclass} {r.combination}" for r in b.itertuples()))
        if "final_best_iteration" in b.columns:
            lines.append("Final best_iteration: " + "; ".join(f"{r.superclass} {r.final_best_iteration}" for r in b.itertuples()))
            flagged = b[b["final_near_ceiling"]]["superclass"].tolist()
            lines.append(f"FINAL MODELS NEAR THE CEILING (best_iteration >= {CEILING_LIMIT}): "
                         + (", ".join(flagged) if flagged else "none"))
    if "long" in state:
        n = state["long"].groupby("superclass", sort=False)["near_ceiling"].sum()
        lines.append(f"CV fits near the ceiling (of {cfg.XGB_N_SEARCH * len(cfg.XGB_CV_FOLDS)} per class): "
                     + "; ".join(f"{c} {int(n.get(c, 0))}" for c in cfg.OUTCOMES))
    if "m9" in state:
        m = state["m9"]
        lines.append(f"Fold {cfg.VALIDATION_FOLD} AUROC: " + "; ".join(f"{r.superclass} {r.AUROC!r}" for r in m.itertuples()))
        lines.append(f"Fold {cfg.VALIDATION_FOLD} AUPRC: " + "; ".join(f"{r.superclass} {r.AUPRC!r}" for r in m.itertuples()))
    lines.append(f"Stop: {state['stop']}" if state.get("stop") else "Stop: none; run completed.")
    return lines + [""]


STATE = {}


def write_stop_report(error):
    # Called if --validation-only stops with an error: xgboost_results.txt holds the summary and the reason.
    STATE["stop"] = str(error)
    if "timings" in STATE and "total" not in STATE["timings"]:
        STATE["timings"]["total (until stop)"] = time.perf_counter() - started_perf
    OUT.mkdir(parents=True, exist_ok=True)
    lines = summary_lines(STATE) + header_lines(STATE["started"], "validation-only (STOPPED)") + ["", "SETTINGS"] + settings_lines()
    RESULTS_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_validation(started, df, train, val, folds_seen, n_dup_rows):
    timings = {}
    STATE.update({"started": started, "timings": timings})
    MODELS.mkdir(parents=True, exist_ok=True)

    # Step 2: search space, sampled once, written before any fit.
    space = sample_search_space()
    write_csv(space, SEARCH_CSV,
              f"The {cfg.XGB_N_SEARCH} hyperparameter combinations of the randomized search (row 5), sampled once with "
              f"numpy.random.default_rng({cfg.SEED}): one vector of {cfg.XGB_N_SEARCH} values per parameter, drawn in "
              f"the order {PARAM_NAMES}. uniform = rng.uniform(low, high); integer = rng.integers(low, high, "
              f"endpoint=True); log-uniform = exp(rng.uniform(ln low, ln high)). The same combinations are used for "
              f"every superclass.")

    # Step 3: tuning.
    long, timings["tuning (wall, parallel)"] = tune(train, val, space)
    STATE["long"] = long
    wide = cv_wide(long, space)
    best = choose_best(wide)
    STATE["best"] = best
    near_per_class = long.groupby("superclass", sort=False)["near_ceiling"].sum()
    write_csv(wide, CV_RESULTS_CSV,
              f"{len(cfg.XGB_CV_FOLDS)}-fold cross-validation over strat_fold {cfg.XGB_CV_FOLDS} (each fold held out "
              f"once): for every superclass and combination, the 5 hyperparameters, AUROC on each held-out fold, the "
              f"mean and SD (ddof = 1) over the 8 splits, the best_iteration of each fit (early stopping on fold "
              f"{cfg.XGB_EARLY_STOPPING_FOLD}; 0-based) and the number of the 8 fits near the ceiling "
              f"(best_iteration >= {CEILING_LIMIT}).",
              [f"Superclasses: {len(cfg.OUTCOMES)}; combinations: {cfg.XGB_N_SEARCH}; fits: {len(long)}",
               "CV fits near the ceiling: " + ", ".join(f"{c} {int(near_per_class.get(c, 0))}" for c in cfg.OUTCOMES),
               f"Tuning wall time: {timings['tuning (wall, parallel)']:.1f} s; summed fit time: {long['seconds'].sum():.1f} s"])

    # Step 4: refit on folds 1 to 8, save the final models.
    t0 = time.perf_counter()
    fits = refit(train, val, best)
    timings["refits (wall, parallel)"] = time.perf_counter() - t0
    best["final_scale_pos_weight"] = best["superclass"].map({c: fits[c]["scale_pos_weight"] for c in cfg.OUTCOMES})
    best["final_best_iteration"] = best["superclass"].map({c: fits[c]["best_iteration"] for c in cfg.OUTCOMES})
    best["final_near_ceiling"] = best["final_best_iteration"] >= CEILING_LIMIT
    for c in cfg.OUTCOMES:
        fits[c]["model"].save_model(MODELS / f"xgb_{c}.json")

    # Step 5: fold 9.
    val_probs = predict(val, fits)
    val_pred = predictions_table(val, val_probs)
    thr_table, thresholds = fold9_thresholds(val, val_probs)
    m9 = metrics_table(val, val_probs, thresholds)
    STATE["m9"] = m9

    # Step 6: outputs and notes.
    write_csv(best, BEST_CSV,
              f"Best combination per superclass: highest mean CV AUROC over the 8 splits; exact ties take the lowest "
              f"combination number (n_combinations_tied = number at the maximum). final_*: the final model refitted on "
              f"folds {cfg.TRAIN_FOLDS} with that combination, early stopping on fold {cfg.XGB_EARLY_STOPPING_FOLD}: "
              f"its scale_pos_weight (negatives / positives in folds {cfg.TRAIN_FOLDS}), best_iteration (0-based; "
              f"predictions use rounds 0 to best_iteration) and whether best_iteration >= {CEILING_LIMIT}. The final "
              f"models are saved in models/xgb_<superclass>.json (XGBoost native JSON, all trees fitted, including the "
              f"{cfg.XGB_EARLY_STOPPING_ROUNDS} after best_iteration; use iteration_range = (0, best_iteration + 1)).")
    write_csv(val_pred, FOLD9_PRED_CSV,
              f"Fold {cfg.VALIDATION_FOLD} predicted probabilities, one row per ECG: ecg_id, patient_id, sex "
              f"(0 = male, 1 = female), age_band, the 5 true labels, prob_<superclass> for the 5 final models "
              f"(at best_iteration). Fold {cfg.VALIDATION_FOLD} was also the early-stopping set of these models.",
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

    # Step 7: report.
    timings["total"] = time.perf_counter() - started_perf
    near_combo = long[long["near_ceiling"]].groupby(["superclass", "combination"]).size()
    lines = summary_lines(STATE) + header_lines(started, "validation-only (fold 10 not loaded)")
    lines += ["", "SETTINGS"] + settings_lines() + [
        "", "COUNTS PER FOLD (ECGs and positives per superclass)", table_text(fold_counts(df)),
        "", f"Training rows (folds {cfg.TRAIN_FOLDS}): {len(train)}",
        f"Validation rows (fold {cfg.VALIDATION_FOLD}): {len(val)}",
        f"Test rows (fold {cfg.TEST_FOLD}): not loaded (validation-only)",
        f"Patient separation checked over folds {folds_seen}: no patient_id in two folds",
        f"DUPLICATES equality checked on the {n_dup_rows} rows read: all {len(cfg.DUPLICATES)} pairs exactly equal",
        "", "TIMINGS (seconds)"] + [f"  {k}: {v:.1f}" for k, v in timings.items()] + [
        f"  summed CV fit time (serial equivalent): {long['seconds'].sum():.1f}",
        f"  CV fits: {len(long)}; best_iteration min {int(long['best_iteration'].min())}, "
        f"median {float(long['best_iteration'].median())!r}, max {int(long['best_iteration'].max())}",
        "", f"CV FITS NEAR THE CEILING (best_iteration >= {CEILING_LIMIT}, of {cfg.XGB_N_SEARCH * len(cfg.XGB_CV_FOLDS)} per class)",
        "  " + ", ".join(f"{c} {int(near_per_class.get(c, 0))}" for c in cfg.OUTCOMES),
        "  per class and combination (count of the 8 fits): "
        + ("; ".join(f"{c} #{k} {int(v)}" for (c, k), v in near_combo.items()) if len(near_combo) else "none"),
        "", "BEST COMBINATION PER SUPERCLASS", table_text(best),
        "", f"EDGE CHECK (best and top {cfg.XGB_EDGE_TOP_N} combinations per class; ranges not widened)"]
    lines += edge_check_lines(wide, space) + [
        "", f"THRESHOLDS (Youden, fold {cfg.VALIDATION_FOLD})", table_text(thr_table),
        "", f"METRICS, FOLD {cfg.VALIDATION_FOLD} (validation)", table_text(m9),
        "", f"FOLD {cfg.TEST_FOLD}: not loaded, not scored (validation-only run)."]
    RESULTS_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def run_full(started, train, val, test):
    # Full run: no re-tuning. Read best_params.csv, refit, check fold 9 matches exactly, then fold 10.
    for p in [SEARCH_CSV, BEST_CSV, THRESHOLDS_CSV, FOLD9_PRED_CSV, RESULTS_TXT]:
        if not p.exists():
            fail(f"Run with --validation-only first; missing {p.name}")
    best = pd.read_csv(BEST_CSV, float_precision="round_trip")
    if list(best["superclass"]) != cfg.OUTCOMES or "final_best_iteration" not in best.columns:
        fail("best_params.csv is incomplete (validation-only run did not finish)")
    # The stored search space must be the one sampled from the config, and each best combination's
    # parameters must be that combination's row (guards against an edited file).
    space = sample_search_space()
    old_space = pd.read_csv(SEARCH_CSV, float_precision="round_trip")
    if not (list(old_space.columns) == list(space.columns)
            and np.array_equal(old_space.to_numpy(dtype=float), space.to_numpy(dtype=float))):
        fail("search_space.csv differs from the search space sampled from config")
    for _, r in best.iterrows():
        row = space[space["combination"] == r["combination"]].iloc[0]
        if params_of(row) != params_of(r):
            fail(f"best_params.csv: parameters for {r['superclass']} are not combination {r['combination']}")

    fits = refit(train, val, best)
    for _, r in best.iterrows():
        if fits[r["superclass"]]["best_iteration"] != r["final_best_iteration"]:
            fail(f"Refitted best_iteration for {r['superclass']} differs from best_params.csv")
    val_probs = predict(val, fits)
    val_pred = predictions_table(val, val_probs)
    thr_table, thresholds = fold9_thresholds(val, val_probs)
    old_thr = pd.read_csv(THRESHOLDS_CSV, float_precision="round_trip")
    old_pred = pd.read_csv(FOLD9_PRED_CSV, float_precision="round_trip")
    if not np.array_equal(old_thr["threshold"].to_numpy(), thr_table["threshold"].to_numpy()):
        fail("Refitted fold 9 thresholds differ from the validation-only thresholds.csv")
    if not (old_pred[cfg.ID_COLUMN].equals(val_pred[cfg.ID_COLUMN])
            and np.array_equal(old_pred[PROB_COLUMNS].to_numpy(), val_pred[PROB_COLUMNS].to_numpy())):
        fail("Refitted fold 9 probabilities differ from the validation-only fold9_predictions.csv")

    # Stop before fold 10 if any final model's best iteration is near the ceiling (stop rule).
    near = [c for c in cfg.OUTCOMES if fits[c]["best_iteration"] >= CEILING_LIMIT]
    if near:
        fail(f"Final models near the ceiling (best_iteration >= {CEILING_LIMIT}): "
             + ", ".join(f"{c} {fits[c]['best_iteration']}" for c in near) + f". Stopped before fold {cfg.TEST_FOLD}.")

    # Fold 10, once. Predictions are written first, so a later failure still counts as the evaluation.
    assert_not_test(train, "fitting", allowed=set(cfg.TRAIN_FOLDS))
    assert_not_test(val, "early stopping and thresholds", allowed={cfg.VALIDATION_FOLD})
    test_probs = predict(test, fits)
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
        f"Best combinations read from best_params.csv; refit on folds {cfg.TRAIN_FOLDS} (early stopping on fold "
        f"{cfg.XGB_EARLY_STOPPING_FOLD}); best_iteration, fold 9 probabilities and thresholds checked identical to "
        f"the validation-only files.",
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


def run_mode(mode, started):
    # Step 1: load, check duplicates and patient separation, split.
    drop_test = mode != "full"
    df = load_cohort(drop_test)
    n_dup_rows = check_duplicates(df)
    folds_seen = [int(f) for f in check_patient_separation(df)]  # plain ints for printing
    train, val, test = split(df, drop_test)
    print(f"Rows: train {len(train)}, validation {len(val)}, test {len(test) if test is not None else 'not loaded'}; "
          f"no patient_id in two folds (folds {folds_seen}); {len(cfg.DUPLICATES)} DUPLICATES pairs exactly equal "
          f"on {n_dup_rows} rows", flush=True)

    if mode == "time":
        time_only(train, val)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if mode == "validation":
        try:
            run_validation(started, df, train, val, folds_seen, n_dup_rows)
        except XgbError as e:
            write_stop_report(e)
            raise
    else:
        run_full(started, train, val, test)
    print(f"\nOutputs in {OUT}")


def main(mode):
    global started_perf
    started_perf = time.perf_counter()
    started = datetime.datetime.now()
    print(f"Run 2, Model 2 XGBoost: {mode}", flush=True)

    # Step 0: fold 10 is evaluated once; if it has been, stop before doing anything.
    if FOLD10_PRED_CSV.exists():
        fail(f"{FOLD10_PRED_CSV} already exists: fold {cfg.TEST_FOLD} has been evaluated. Not re-running.")
    check_settings()

    if mode == "time":
        run_mode(mode, started)
    else:
        # Long runs: block Windows sleep for the run plus the grace period.
        with KeepAwake():
            run_mode(mode, started)


started_perf = None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--time-only", action="store_true",
                       help="time one CV fit and estimate the run time; writes nothing")
    group.add_argument("--validation-only", action="store_true",
                       help="tune on folds 1 to 8, refit, write fold 9 outputs; fold 10 is not loaded or scored")
    args = parser.parse_args()
    try:
        main("time" if args.time_only else "validation" if args.validation_only else "full")
    except XgbError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
