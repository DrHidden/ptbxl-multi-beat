#!/usr/bin/env python3
"""Run 2, Model 0: printout baseline (plain logistic regression on four 12SL measures).

Purpose : fits one unpenalised logistic regression per diagnostic superclass (binary relevance)
          on the four printout measures in config.BASELINE_FEATURES, standardised on the
          training folds. Fold 9 gives probabilities, AUROC, AUPRC and a Youden threshold per
          superclass. Fold 10 is evaluated once, at the fold 9 thresholds.
Inputs  : config.RUN2_COHORT_CSV (data/cleaned/run2.csv). Every setting comes from
          scripts/config.py (sections 2, 4, 5, 7 and 10); this script defines none of its own.
Outputs : in config.BASELINE_OUTPUT_DIR (results/run2_baseline/), each CSV with a .txt note:
            --validation-only : fold9_predictions.csv, thresholds.csv, metrics_fold9.csv,
                                coefficients.csv, baseline_results.txt (fold 9 only).
            full run          : all of the above (refitted, checked identical to the
                                validation-only files), plus fold10_predictions.csv,
                                metrics_fold10.csv, roc_<class>.png, pr_<class>.png, and
                                baseline_results.txt with fold 10 added.
Usage   : python scripts/03_run2_baseline.py --validation-only   (step 1: fold 9 only)
          python scripts/03_run2_baseline.py                     (step 2: fold 10, once)
Rules   : - Fold 10 is never used for fitting or thresholds (stop with an error otherwise).
          - Fold 10 is evaluated once: stop if fold10_predictions.csv already exists.
          - In --validation-only mode fold 10 rows are discarded right after reading the
            cohort file, before any other step; no fold 10 value is kept or scored.
          - Any model that does not converge stops the script.
          - No bootstrap here (confidence intervals are a separate step).
"""
import argparse
import datetime
import platform
import sys
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.preprocessing import StandardScaler

import config as cfg  # all settings; this script defines none of its own

OUT = cfg.BASELINE_OUTPUT_DIR
FOLD9_PRED_CSV = OUT / "fold9_predictions.csv"
FOLD10_PRED_CSV = OUT / "fold10_predictions.csv"
THRESHOLDS_CSV = OUT / "thresholds.csv"
METRICS9_CSV = OUT / "metrics_fold9.csv"
METRICS10_CSV = OUT / "metrics_fold10.csv"
COEF_CSV = OUT / "coefficients.csv"
RESULTS_TXT = OUT / "baseline_results.txt"

# Columns carried into the prediction files, as requested (identity and subgroups).
ID_COLUMNS = [cfg.ID_COLUMN, cfg.PATIENT_COLUMN, cfg.SEX_COLUMN, "age_band"]
PROB_COLUMNS = [f"prob_{c}" for c in cfg.OUTCOMES]

# Plot colours: dataviz skill reference palette (series slot 1, light surface, text inks).
PLOT_SURFACE = "#fcfcfb"
PLOT_SERIES = "#2a78d6"
PLOT_TEXT = "#0b0b0b"
PLOT_TEXT_2 = "#52514e"
PLOT_GRID = "#e4e3df"


class BaselineError(Exception):
    pass


def fail(msg):
    raise BaselineError(msg)


def num(x):
    # Exact representation of a number for the text files (shortest repr that round-trips).
    if isinstance(x, (float, np.floating)):
        return repr(float(x))
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return str(x)


# ---------------------------------------------------------------- 0. settings checks
def check_settings():
    # The script supports exactly the design in config section 10; stop on anything else.
    if cfg.BASELINE_PENALTY is not None:
        fail(f"BASELINE_PENALTY must be None (plain logistic regression, Model 0 row 1); "
             f"got {cfg.BASELINE_PENALTY!r}")
    if cfg.BASELINE_STANDARDISE is not True:
        fail("BASELINE_STANDARDISE must be True: coefficients are reported per 1 SD (Model 0 row 10)")
    if cfg.THRESHOLD_RULE != "youden":
        fail(f"THRESHOLD_RULE {cfg.THRESHOLD_RULE!r} not supported; only 'youden'")
    # The fold scheme must keep fold 10 out of training and validation.
    if cfg.TEST_FOLD in cfg.TRAIN_FOLDS or cfg.TEST_FOLD == cfg.VALIDATION_FOLD:
        fail("config folds: TEST_FOLD overlaps TRAIN_FOLDS or VALIDATION_FOLD")
    if cfg.VALIDATION_FOLD in cfg.TRAIN_FOLDS:
        fail("config folds: VALIDATION_FOLD is inside TRAIN_FOLDS")


def make_model():
    # BASELINE_PENALTY = None means an unpenalised fit. In the installed scikit-learn (1.9.1)
    # the 'penalty' argument is deprecated (since 1.8) and no penalty is requested with C = inf.
    # random_state is passed as specified; the lbfgs solver is deterministic and does not use it.
    return LogisticRegression(C=np.inf,
                              solver=cfg.BASELINE_SOLVER,
                              max_iter=cfg.BASELINE_MAX_ITER,
                              class_weight=cfg.BASELINE_CLASS_WEIGHT,
                              random_state=cfg.SEED)


# ---------------------------------------------------------------- 1. data
def load_cohort(validation_only):
    # Read only the columns the baseline needs from run2.csv.
    path = cfg.RUN2_COHORT_CSV
    if not path.exists():
        fail(f"Cohort file missing: {path}")
    needed = ID_COLUMNS + [cfg.FOLD_COLUMN] + cfg.OUTCOMES + cfg.BASELINE_FEATURES
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in needed if c not in header]
    if missing:
        fail(f"Columns missing from {path.name}: {missing}")
    df = pd.read_csv(path, usecols=needed)[needed]

    # Validation-only: drop fold 10 immediately, before any other step (rule above).
    if validation_only:
        df = df[df[cfg.FOLD_COLUMN] != cfg.TEST_FOLD].reset_index(drop=True)

    # Stop on any missing value: the baseline uses complete cases only and run2.csv has none.
    if df.isna().any().any():
        bad = df.columns[df.isna().any()].tolist()
        fail(f"Missing values in columns: {bad}")
    # Labels must be 0/1 (built in 01_prepare_data.py, Wagner et al. 2020 Fig 7).
    for c in cfg.OUTCOMES:
        if not set(df[c].unique()) <= {0, 1}:
            fail(f"Outcome {c} has values other than 0/1")
    # One row per ECG.
    if df[cfg.ID_COLUMN].duplicated().any():
        fail("Duplicate ecg_id in cohort file")
    return df


def split(df, validation_only):
    # Train = TRAIN_FOLDS (1 to 8), validation = VALIDATION_FOLD (9), test = TEST_FOLD (10).
    folds = df[cfg.FOLD_COLUMN]
    train = df[folds.isin(cfg.TRAIN_FOLDS)].reset_index(drop=True)
    val = df[folds == cfg.VALIDATION_FOLD].reset_index(drop=True)
    test = None if validation_only else df[folds == cfg.TEST_FOLD].reset_index(drop=True)

    # Every row must land in exactly one split.
    expected = set(cfg.TRAIN_FOLDS) | {cfg.VALIDATION_FOLD} | (set() if validation_only else {cfg.TEST_FOLD})
    if set(folds.unique()) - expected:
        fail(f"Unexpected fold values: {sorted(set(folds.unique()) - expected)}")
    assert_not_test(train, "fitting", allowed=set(cfg.TRAIN_FOLDS))
    assert_not_test(val, "thresholds", allowed={cfg.VALIDATION_FOLD})
    ids = [set(train[cfg.ID_COLUMN]), set(val[cfg.ID_COLUMN])]
    if test is not None:
        ids.append(set(test[cfg.ID_COLUMN]))
    if sum(len(s) for s in ids) != len(set().union(*ids)):
        fail("An ecg_id appears in more than one split")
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


# ---------------------------------------------------------------- 2. fit
def fit_models(train):
    # Scaler fitted on folds 1 to 8 only (Model 0 row 10); shared by the five models
    # because they use the same four inputs.
    assert_not_test(train, "fitting", allowed=set(cfg.TRAIN_FOLDS))
    X = train[cfg.BASELINE_FEATURES].to_numpy(dtype=float)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    # One model per superclass (binary relevance). Non-convergence stops the script:
    # the warning is raised as an error, and n_iter_ must stay below the cap.
    models = {}
    for c in cfg.OUTCOMES:
        model = make_model()
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                model.fit(Xs, train[c].to_numpy())
            except ConvergenceWarning as w:
                fail(f"Model for {c} did not converge: {w}")
        n_iter = int(np.max(model.n_iter_))
        if n_iter >= cfg.BASELINE_MAX_ITER:
            fail(f"Model for {c} reached max_iter ({n_iter}); not converged")
        models[c] = model
    return scaler, models


def predict(frame, scaler, models):
    # Predicted probability of the positive class, per record and superclass.
    Xs = scaler.transform(frame[cfg.BASELINE_FEATURES].to_numpy(dtype=float))
    return pd.DataFrame({f"prob_{c}": models[c].predict_proba(Xs)[:, 1] for c in cfg.OUTCOMES})


def predictions_table(frame, probs):
    # ecg_id, patient_id, sex, age_band, the 5 true labels, the 5 probabilities.
    return pd.concat([frame[ID_COLUMNS + cfg.OUTCOMES].reset_index(drop=True), probs], axis=1)


# ---------------------------------------------------------------- 3. thresholds and metrics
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


def coefficients_table(scaler, models):
    # Per superclass: intercept and the 4 standardised coefficients, odds ratio per 1 SD = exp(beta).
    # The training mean and SD of each feature (the scaler) are given so 1 SD can be read in
    # original units. The intercept has no odds ratio per 1 SD (left empty).
    rows = []
    for c in cfg.OUTCOMES:
        m = models[c]
        rows.append({"superclass": c, "term": "intercept", "coefficient": float(m.intercept_[0]),
                     "odds_ratio_per_1SD": np.nan, "train_mean": np.nan, "train_sd": np.nan,
                     "n_iter": int(np.max(m.n_iter_))})
        for i, f in enumerate(cfg.BASELINE_FEATURES):
            beta = float(m.coef_[0, i])
            rows.append({"superclass": c, "term": f, "coefficient": beta,
                         "odds_ratio_per_1SD": float(np.exp(beta)),
                         "train_mean": float(scaler.mean_[i]), "train_sd": float(scaler.scale_[i]),
                         "n_iter": int(np.max(m.n_iter_))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 4. notes and report
def settings_lines():
    return [
        f"Model             : logistic regression, one per superclass (binary relevance), outcomes {cfg.OUTCOMES}",
        f"Inputs            : {cfg.BASELINE_FEATURES} (config.BASELINE_FEATURES)",
        f"Penalty           : config.BASELINE_PENALTY = {cfg.BASELINE_PENALTY} -> C = inf "
        f"(scikit-learn {sklearn.__version__}: 'penalty' deprecated since 1.8)",
        f"Solver / max_iter : {cfg.BASELINE_SOLVER} / {cfg.BASELINE_MAX_ITER}",
        f"Class weight      : {cfg.BASELINE_CLASS_WEIGHT}",
        f"Standardise       : {cfg.BASELINE_STANDARDISE} (StandardScaler fitted on folds {cfg.TRAIN_FOLDS} only)",
        f"Threshold rule    : {cfg.THRESHOLD_RULE} on fold {cfg.VALIDATION_FOLD} "
        f"(max sensitivity + specificity - 1; ties -> highest threshold; positive if prob >= threshold)",
        f"Seed              : {cfg.SEED}",
        f"Folds             : train {cfg.TRAIN_FOLDS}, validation {cfg.VALIDATION_FOLD}, test {cfg.TEST_FOLD}",
        f"AUPRC             : sklearn average_precision_score; macro = unweighted mean of the 5 classes",
        f"Cohort file       : {cfg.repo_path(cfg.RUN2_COHORT_CSV)}",
    ]


def write_csv(df, path, what, extra=()):
    # CSV with full-precision floats (pandas default), and a matching .txt note.
    df.to_csv(path, index=False)
    lines = [f"{path.name}", f"Written: {datetime.datetime.now():%Y-%m-%d %H:%M:%S} by scripts/03_run2_baseline.py",
             "", "WHAT IT IS", what, "", "ROWS AND COLUMNS",
             f"Rows: {len(df)}", f"Columns: {', '.join(df.columns)}"]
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


def table_text(df):
    # Exact values in a plain-text table.
    # Empty cells (macro row) are blanked; nullable integers print <NA> otherwise.
    text = df.to_string(index=False, float_format=lambda x: repr(float(x)), na_rep="")
    return text.replace("<NA>", "    ")


def write_results(started, mode, df, train, val, test, thr_table, m9, m10, coef):
    lines = [
        "Run 2, Model 0: printout baseline",
        f"Mode: {mode}",
        f"Date run: {started:%Y-%m-%d %H:%M:%S}",
        f"Script: scripts/03_run2_baseline.py (Python {platform.python_version()}, scikit-learn {sklearn.__version__}, "
        f"pandas {pd.__version__}, numpy {np.__version__})",
        "", "SETTINGS"] + settings_lines() + [
        "", "COUNTS PER FOLD (ECGs and positives per superclass)",
        table_text(fold_counts(df)),
        "", f"Training rows (folds {cfg.TRAIN_FOLDS}): {len(train)}",
        f"Validation rows (fold {cfg.VALIDATION_FOLD}): {len(val)}",
        f"Test rows (fold {cfg.TEST_FOLD}): " + (str(len(test)) if test is not None else "not loaded (validation-only)"),
        f"Patients shared between training and validation folds: "
        f"{len(set(train[cfg.PATIENT_COLUMN]) & set(val[cfg.PATIENT_COLUMN]))}",
    ]
    if test is not None:
        lines.append(f"Patients shared between test fold and other folds: "
                     f"{len(set(test[cfg.PATIENT_COLUMN]) & (set(train[cfg.PATIENT_COLUMN]) | set(val[cfg.PATIENT_COLUMN])))}")
    lines += ["", "COEFFICIENTS (standardised; odds ratio per 1 SD)", table_text(coef),
              "", f"THRESHOLDS (Youden, fold {cfg.VALIDATION_FOLD})", table_text(thr_table),
              "", f"METRICS, FOLD {cfg.VALIDATION_FOLD} (validation)", table_text(m9)]
    if m10 is not None:
        lines += ["", f"METRICS, FOLD {cfg.TEST_FOLD} (test, evaluated once, at fold {cfg.VALIDATION_FOLD} thresholds)",
                  table_text(m10)]
    else:
        lines += ["", f"FOLD {cfg.TEST_FOLD}: not loaded, not scored (validation-only run)."]
    RESULTS_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


# ---------------------------------------------------------------- 5. curves (fold 10 only)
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


# ---------------------------------------------------------------- 6. main
def check_matches_validation_run(thr_table, val_pred):
    # Full run: the refit must reproduce the approved validation-only outputs exactly
    # (lbfgs is deterministic), so the fold 10 thresholds are the ones that were reported.
    if not THRESHOLDS_CSV.exists() or not FOLD9_PRED_CSV.exists():
        fail("Run with --validation-only first; its fold 9 outputs are missing")
    old_thr = pd.read_csv(THRESHOLDS_CSV, float_precision="round_trip")
    old_pred = pd.read_csv(FOLD9_PRED_CSV, float_precision="round_trip")
    if not np.array_equal(old_thr["threshold"].to_numpy(), thr_table["threshold"].to_numpy()):
        fail("Refitted fold 9 thresholds differ from the validation-only thresholds.csv")
    if not (old_pred[cfg.ID_COLUMN].equals(val_pred[cfg.ID_COLUMN])
            and np.array_equal(old_pred[PROB_COLUMNS].to_numpy(), val_pred[PROB_COLUMNS].to_numpy())):
        fail("Refitted fold 9 probabilities differ from the validation-only fold9_predictions.csv")


def main(validation_only):
    started = datetime.datetime.now()
    mode = "validation-only (fold 10 not loaded)" if validation_only else "full (fold 10 evaluated once)"
    print(f"Run 2, Model 0 baseline: {mode}")

    # Step 0: fold 10 is evaluated once; if it has been, stop before doing anything.
    if FOLD10_PRED_CSV.exists():
        fail(f"{FOLD10_PRED_CSV} already exists: fold {cfg.TEST_FOLD} has been evaluated. Not re-running.")
    check_settings()
    OUT.mkdir(parents=True, exist_ok=True)

    # Step 1: load the cohort and split by fold.
    df = load_cohort(validation_only)
    train, val, test = split(df, validation_only)
    print(f"Rows: train {len(train)}, validation {len(val)}, test "
          f"{len(test) if test is not None else 'not loaded'}")

    # Step 2: scaler and five models on folds 1 to 8.
    scaler, models = fit_models(train)

    # Step 3: fold 9 probabilities, Youden thresholds, metrics.
    assert_not_test(val, "thresholds", allowed={cfg.VALIDATION_FOLD})
    val_probs = predict(val, scaler, models)
    val_pred = predictions_table(val, val_probs)
    thr_rows, thresholds = [], {}
    for c in cfg.OUTCOMES:
        y = val[c].to_numpy()
        p = val_probs[f"prob_{c}"].to_numpy()
        t, j, n_tied = youden_threshold(y, p)
        op = thresholded(y, p, t)
        # Consistency check: J from the curve equals sensitivity + specificity - 1 at t.
        if not np.isclose(j, op["sensitivity"] + op["specificity"] - 1, rtol=0, atol=1e-12):
            fail(f"Youden J for {c} does not match sensitivity + specificity - 1 at the threshold")
        thresholds[c] = t
        thr_rows.append({"superclass": c, "threshold": t, "youden_J": j,
                         "sensitivity": op["sensitivity"], "specificity": op["specificity"],
                         "n_thresholds_tied": n_tied})
    thr_table = pd.DataFrame(thr_rows)
    m9 = metrics_table(val, val_probs, thresholds)
    coef = coefficients_table(scaler, models)

    if not validation_only:
        check_matches_validation_run(thr_table, val_pred)

    # Step 4: fold 9 outputs and notes.
    n_tied_note = [f"Ties: {r.superclass} {r.n_thresholds_tied} threshold(s) at the maximum J"
                   for r in thr_table.itertuples()]
    write_csv(val_pred, FOLD9_PRED_CSV,
              f"Fold {cfg.VALIDATION_FOLD} predicted probabilities, one row per ECG: ecg_id, patient_id, sex "
              f"(0 = male, 1 = female), age_band, the 5 true labels, prob_<superclass> for the 5 models.",
              [f"ECGs: {len(val_pred)}"] + [f"Positives {c}: {int(val[c].sum())}" for c in cfg.OUTCOMES])
    write_csv(thr_table, THRESHOLDS_CSV,
              f"Youden threshold per superclass, set on fold {cfg.VALIDATION_FOLD}: the predicted probability "
              f"that maximises sensitivity + specificity - 1 on the fold {cfg.VALIDATION_FOLD} ROC curve "
              f"(all distinct probabilities considered). If several tie, the highest is taken; "
              f"n_thresholds_tied gives the number tied. A record is positive if prob >= threshold. "
              f"sensitivity and specificity are on fold {cfg.VALIDATION_FOLD}.",
              n_tied_note)
    write_csv(m9, METRICS9_CSV,
              f"Fold {cfg.VALIDATION_FOLD} metrics per superclass: AUROC, AUPRC (average precision), and at the "
              f"fold {cfg.VALIDATION_FOLD} Youden threshold: sensitivity, specificity, TP, FP, TN, FN. "
              f"Macro row: unweighted mean of the 5 AUROCs and of the 5 AUPRCs; other macro cells empty.",
              [f"ECGs: {len(val)}"])
    write_csv(coef, COEF_CSV,
              "Coefficients per superclass: intercept and the 4 standardised coefficients (per 1 SD of the "
              f"feature in folds {cfg.TRAIN_FOLDS}), odds ratio per 1 SD = exp(coefficient). train_mean and "
              "train_sd are the scaler's mean and SD (population SD, ddof = 0) on the training folds. "
              "The intercept has no odds ratio per 1 SD (empty). Fitted with class_weight = "
              f"{cfg.BASELINE_CLASS_WEIGHT}, so the intercept reflects the reweighted classes. "
              "n_iter: lbfgs iterations to convergence.",
              [f"Superclasses: {len(cfg.OUTCOMES)}; rows per superclass: {1 + len(cfg.BASELINE_FEATURES)}",
               f"Training ECGs: {len(train)}"])

    # Step 5: fold 10, once. Predictions are written first, so a later failure still counts
    # as the single evaluation.
    m10 = None
    if not validation_only:
        assert_not_test(train, "fitting", allowed=set(cfg.TRAIN_FOLDS))
        test_probs = predict(test, scaler, models)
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
        print(f"Curves written: {len(pngs)} PNG files")

    # Step 6: report.
    lines = write_results(started, mode, df, train, val, test, thr_table, m9, m10, coef)
    print("\n".join(lines))
    print(f"\nOutputs in {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--validation-only", action="store_true",
                        help="fit on folds 1 to 8 and write fold 9 outputs; fold 10 is not loaded or scored")
    args = parser.parse_args()
    try:
        main(args.validation_only)
    except BaselineError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
