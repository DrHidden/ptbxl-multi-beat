"""XGBoost on the single LVH outcome, by the same method as 05_run2_xgboost.py.

Purpose : tunes and fits one binary XGBoost model for the cardiologist LVH label (config rule C6) on
          the LVH cohort. Mode 'validation' runs the 50-combination randomised search with 8-fold CV
          on folds 1 to 8, early stopping on fold 9, the rule G19 edge check, the final refit and the
          fold 9 Youden threshold. Mode 'full' loads that frozen model and evaluates fold 10 once.
Inputs  : results/lvh/lvh_cohort.csv (built by 15_lvh_cohort.py) and the 12SL features in
          data/cleaned/run2.csv. Mode 'full' also reads this script's own best_params.csv and model.
Outputs : results/lvh_xgboost/: search_space.csv, cv_results.csv, best_params.csv, edge_check.txt,
          fold9_predictions.csv, thresholds.csv, metrics_fold9.csv (validation), then
          fold10_predictions.csv and metrics_fold10.csv (full). A .txt note accompanies every CSV.
          Mode 'validation' writes nothing if model_lvh.json, thresholds.csv or
          fold10_predictions.csv already exists: it stops before any fitting.
Usage   : .venv\\Scripts\\python.exe scripts\\16_lvh_xgboost.py validation [--no-keep-awake]
          .venv\\Scripts\\python.exe scripts\\16_lvh_xgboost.py full       [--no-keep-awake]
Rules   : every setting comes from config.py (sections 12 and 21); this script defines none.
          Fold 10 is never read in validation mode and is evaluated exactly once: the full mode stops
          if its fold 10 outputs already exist. Age and sex are not inputs. Fold 9 sets the threshold
          and stops the boosting; it never fits model weights.
          The validation mode stops if the model has been trained (the saved model, the fold 9
          threshold or the fold 10 predictions exist), as 17_lvh_cnn.py does (l.217). Without this
          stop a rerun would refit the model and its fold 9 threshold while the fold 10 predictions
          of the old model stayed in place, and 18 would apply the new threshold to them.
"""
import argparse
import datetime
import importlib.util
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg


def _load(name, alias):
    # Scripts whose names start with a digit cannot be imported by name; loaded by path, exactly as
    # 14_layer2.py l.36-38 loads 13_bootstrap.py. Neither module writes anything when imported.
    spec = importlib.util.spec_from_file_location(alias, Path(__file__).with_name(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


boot = _load("13_bootstrap.py", "boot13")       # KeepAwake
x05 = _load("05_run2_xgboost.py", "xgb05")      # the tuning and fitting primitives, reused unchanged

SCRIPT = "scripts/16_lvh_xgboost.py"
OUT = cfg.LVH_XGB_OUTPUT_DIR
MODEL_JSON = OUT / "model_lvh.json"
LABEL = cfg.LVH_LABEL_COLUMN
INPUTS = list(cfg.LVH_XGB_INPUTS)
PARAM_NAMES = list(cfg.XGB_SEARCH_SPACE)
CEILING_LIMIT = cfg.XGB_N_ESTIMATORS - cfg.XGB_CEILING_MARGIN
ID_COLUMNS = [cfg.ID_COLUMN, cfg.PATIENT_COLUMN, cfg.SEX_COLUMN, "age_band"]
FOLD10_TARGETS = ["fold10_predictions.csv", "metrics_fold10.csv"]
# Any of these present means the model has been trained (and maybe evaluated): validation stops.
TRAINED_TARGETS = [MODEL_JSON.name, "thresholds.csv", "fold10_predictions.csv"]


class LvhXgbError(Exception):
    pass


def fail(msg):
    raise LvhXgbError(f"{SCRIPT}: {msg}")


def rel(p):
    return str(Path(p).resolve().relative_to(cfg.ROOT)).replace("\\", "/")


# ---------------------------------------------------------------- step 1: data
def load_cohort(mode):
    # The LVH cohort carries the label and the keys; the 12SL inputs come from run2.csv, joined on
    # ecg_id. Age and sex are read for the subgroup columns only and are never in INPUTS.
    if not cfg.LVH_COHORT_CSV.exists():
        fail(f"missing {rel(cfg.LVH_COHORT_CSV)}; run 15_lvh_cohort.py first")
    keep = [cfg.ID_COLUMN, cfg.PATIENT_COLUMN, cfg.FOLD_COLUMN, cfg.SEX_COLUMN, "age_band",
            LABEL, "eval_fold10"]
    coh = pd.read_csv(cfg.LVH_COHORT_CSV, usecols=keep)
    feats = pd.read_csv(cfg.RUN2_COHORT_CSV, usecols=[cfg.ID_COLUMN] + INPUTS,
                        float_precision="round_trip")
    d = coh.merge(feats, on=cfg.ID_COLUMN, how="left", validate="one_to_one")
    if d[INPUTS].isna().any().any():
        fail(f"{int(d[INPUTS].isna().any(axis=1).sum())} ECGs have a missing 12SL feature value")
    if len(INPUTS) != cfg.N_FEATURES_DISTINCT:
        fail(f"{len(INPUTS)} inputs, expected N_FEATURES_DISTINCT = {cfg.N_FEATURES_DISTINCT}")
    # Age and sex must not have leaked into the input list (rule: subgroup variables only).
    banned = {cfg.AGE_COLUMN, cfg.SEX_COLUMN, "age_recoded", "age_band"}
    if banned & set(INPUTS):
        fail(f"age or sex found in the model inputs: {sorted(banned & set(INPUTS))}")
    # Reused from 05 l.238: stops if any patient_id appears in two folds. Checked over every fold,
    # before fold 10 is dropped below. Cast to int so the log reads as plain numbers.
    folds_seen = [int(f) for f in x05.check_patient_separation(d)]
    # Validation mode must never even hold fold 10 rows.
    if mode == "validation":
        d = d[d[cfg.FOLD_COLUMN] != cfg.TEST_FOLD].reset_index(drop=True)
    return d, folds_seen


def split(d, mode):
    folds = d[cfg.FOLD_COLUMN]
    train = d[folds.isin(cfg.TRAIN_FOLDS)].reset_index(drop=True)
    val = d[folds == cfg.VALIDATION_FOLD].reset_index(drop=True)
    # Fold 10 is cut to the evaluation rows here (rule B5), before anything is predicted.
    test = (d[(folds == cfg.TEST_FOLD) & (d["eval_fold10"] == 1)].reset_index(drop=True)
            if mode == "full" else None)
    x05.assert_not_test(train, "tuning and fitting", allowed=set(cfg.TRAIN_FOLDS))
    x05.assert_not_test(val, "early stopping and the threshold", allowed={cfg.VALIDATION_FOLD})
    for name, part in [("train", train), ("fold 9", val)] + ([("fold 10", test)] if test is not None else []):
        if part[LABEL].nunique() != 2:
            fail(f"the {name} split has only one class for {LABEL}")
    return train, val, test


def arrays(train, val):
    # Inputs unscaled (trees split on order). Labels as an (n, 1) array so 05's cv_task, which indexes
    # Y[:, ci], can be reused unchanged with ci = 0.
    x05.assert_not_test(train, "tuning and fitting", allowed=set(cfg.TRAIN_FOLDS))
    x05.assert_not_test(val, "early stopping", allowed={cfg.XGB_EARLY_STOPPING_FOLD})
    return (train[INPUTS].to_numpy(float), train[[LABEL]].to_numpy(),
            train[cfg.FOLD_COLUMN].to_numpy(), val[INPUTS].to_numpy(float), val[[LABEL]].to_numpy())


# ---------------------------------------------------------------- step 2: tuning
def tune(train, val, space):
    # 50 combinations x 8 CV splits = 400 fits for the one LVH outcome. cv_task is 05's function
    # (l.316) used unchanged: it fits on the 7 other training folds, stops early on fold 9 and scores
    # AUROC on the held-out training fold.
    X, Y, folds, Xs, Ys = arrays(train, val)
    tasks = [(int(r["combination"]), x05.params_of(r), k)
             for _, r in space.iterrows() for k in cfg.XGB_CV_FOLDS]
    t0 = time.perf_counter()
    out = joblib.Parallel(n_jobs=cfg.XGB_N_JOBS, verbose=10)(
        joblib.delayed(x05.cv_task)(X, Y, folds, Xs, Ys, 0, combo, params, k)
        for combo, params, k in tasks)
    seconds = time.perf_counter() - t0
    long = pd.DataFrame(out).drop(columns="ci")
    long["near_ceiling"] = long["best_iteration"] >= CEILING_LIMIT
    return long, seconds


def cv_wide(long, space):
    # One row per combination: the 5 hyperparameters, AUROC of each of the 8 splits, mean, SD
    # (ddof = 1), each split's best_iteration, and how many of its fits ran near the tree ceiling.
    auc = long.pivot_table(index="combination", columns="held_out_fold", values="AUROC")
    auc.columns = [f"AUROC_fold{k}" for k in auc.columns]
    auc_cols = list(auc.columns)
    auc["AUROC_mean"] = auc[auc_cols].mean(axis=1)
    auc["AUROC_sd"] = auc[auc_cols].std(axis=1, ddof=1)
    it = long.pivot_table(index="combination", columns="held_out_fold", values="best_iteration")
    it.columns = [f"best_iteration_fold{k}" for k in it.columns]
    near = long.groupby("combination")["near_ceiling"].sum().rename("n_near_ceiling")
    wide = (auc.join(it.astype(int)).join(near.astype(int)).reset_index()
               .merge(space, on="combination", how="left").sort_values("combination"))
    return wide[["combination"] + PARAM_NAMES + auc_cols + ["AUROC_mean", "AUROC_sd"]
                + list(it.columns) + ["n_near_ceiling"]].reset_index(drop=True)


def ranked(wide):
    # Best first: highest mean CV AUROC, exact ties broken by the lowest combination number.
    return wide.sort_values(["AUROC_mean", "combination"], ascending=[False, True])


def choose_best(wide):
    r = ranked(wide)
    pick = r.iloc[0]
    return pd.DataFrame([{"outcome": LABEL, "combination": int(pick["combination"]),
                          **x05.params_of(pick),
                          "AUROC_mean": float(pick["AUROC_mean"]),
                          "AUROC_sd": float(pick["AUROC_sd"]),
                          "n_combinations_tied": int((r["AUROC_mean"] == pick["AUROC_mean"]).sum())}])


# ---------------------------------------------------------------- step 3: edge check (rule G19)
def at_edge(row):
    # Hyperparameters of this combination whose position on the sampling scale is 0 or 1.
    tol = cfg.LVH_XGB_EDGE_POSITION_TOLERANCE
    out = []
    for name in PARAM_NAMES:
        p = x05.position(name, row[name])
        if p <= tol or p >= 1 - tol:
            out.append(f"{name}={row[name]!r} (position {p:.3f})")
    return out


def edge_check(wide):
    # Rule G19: if the best combination has a value at a range edge, compare it with the best
    # combination that has none. A gap smaller than the best combination's CV SD is reported and the
    # run continues; a larger gap stops the run. Ranges are never widened by this script.
    r = ranked(wide)
    best = r.iloc[0]
    edges = at_edge(best)
    lines = ["Rule G19 edge check",
             "Position = (value - low) / (high - low) on the sampling scale (log scale for "
             "log-uniform); 0 = low edge, 1 = high edge.",
             f"Best combination {int(best['combination'])}: mean CV AUROC "
             f"{best['AUROC_mean']:.6f}, SD {best['AUROC_sd']:.6f}"]
    if not edges:
        lines += ["No best hyperparameter sits at a range edge. Check passed, nothing to compare."]
        return lines, pd.DataFrame([{"best_combination": int(best["combination"]),
                                     "at_edge": "", "n_at_edge": 0,
                                     "best_auroc_mean": float(best["AUROC_mean"]),
                                     "best_auroc_sd": float(best["AUROC_sd"]),
                                     "interior_combination": pd.NA, "interior_auroc_mean": pd.NA,
                                     "gap": pd.NA, "gap_below_sd": pd.NA, "passed": True}])
    interior = r[[len(at_edge(x)) == 0 for _, x in r.iterrows()]]
    if interior.empty:
        fail("rule G19: the best combination sits at a range edge and no combination is fully "
             "interior, so the comparison required by rule G19 cannot be made")
    ib = interior.iloc[0]
    gap = float(best["AUROC_mean"]) - float(ib["AUROC_mean"])
    below = gap < float(best["AUROC_sd"])
    lines += [f"At a range edge: {', '.join(edges)}",
              f"Best interior combination {int(ib['combination'])}: mean CV AUROC "
              f"{ib['AUROC_mean']:.6f}",
              f"Gap {gap:.6f} versus the best combination's CV SD {best['AUROC_sd']:.6f}: "
              f"{'smaller, so the run continues and reports it' if below else 'NOT smaller'}"]
    table = pd.DataFrame([{"best_combination": int(best["combination"]),
                           "at_edge": "; ".join(edges), "n_at_edge": len(edges),
                           "best_auroc_mean": float(best["AUROC_mean"]),
                           "best_auroc_sd": float(best["AUROC_sd"]),
                           "interior_combination": int(ib["combination"]),
                           "interior_auroc_mean": float(ib["AUROC_mean"]),
                           "gap": gap, "gap_below_sd": bool(below), "passed": bool(below)}])
    if not below:
        fail(f"rule G19: the best combination has {len(edges)} hyperparameter(s) at a range edge "
             f"({', '.join(edges)}) and its mean CV AUROC exceeds the best interior combination by "
             f"{gap:.6f}, which is not smaller than its CV SD {best['AUROC_sd']:.6f}")
    return lines, table


# ---------------------------------------------------------------- step 4: refit and predict
def refit(train, val, best):
    # Final model: folds 1 to 8 with the best combination, early stopping on fold 9 (rule B4).
    X, Y, _, Xs, Ys = arrays(train, val)
    params = {k: (int(best[k].iloc[0]) if k == "max_depth" else float(best[k].iloc[0]))
              for k in PARAM_NAMES}
    r = x05.fit_one(X, Y[:, 0], Xs, Ys[:, 0], params)
    if r["best_iteration"] >= CEILING_LIMIT:
        fail(f"rule G20: the final fit stopped at round {r['best_iteration']}, within "
             f"{cfg.XGB_CEILING_MARGIN} of the {cfg.XGB_N_ESTIMATORS}-tree ceiling")
    return r


def metrics_row(frame, prob, threshold, fold):
    y = frame[LABEL].to_numpy()
    m = x05.thresholded(y, prob, threshold)      # reused from 05 l.458: calls at prob >= threshold
    return pd.DataFrame([{"outcome": LABEL, "fold": fold, "n_ecgs": len(frame),
                          "n_patients": int(frame[cfg.PATIENT_COLUMN].nunique()),
                          "positives": int(y.sum()), "prevalence": float(y.mean()),
                          "AUROC": roc_auc_score(y, prob),
                          "AUPRC": average_precision_score(y, prob),
                          "threshold": threshold, **m}])


def predictions_table(frame, prob):
    t = frame[ID_COLUMNS + [LABEL]].copy()
    t["prob_lvh"] = prob
    return t


# ---------------------------------------------------------------- notes
def settings_lines():
    return ["Settings (config.py sections 12 and 21)",
            f"  inputs                    = LVH_XGB_INPUTS, {len(INPUTS)} 12SL columns "
            f"(N_FEATURES_DISTINCT = {cfg.N_FEATURES_DISTINCT}); age and sex are not inputs",
            f"  outcome                   = {LABEL} (scp_codes {cfg.LVH_LABEL_CODE} at likelihood "
            f">= {cfg.LVH_LABEL_MIN_LIKELIHOOD})",
            f"  XGB_N_SEARCH              = {cfg.XGB_N_SEARCH} combinations, sampled once with SEED = {cfg.SEED}",
            f"  XGB_CV_FOLDS              = {cfg.XGB_CV_FOLDS}",
            f"  XGB_SCALE_POS_WEIGHT      = {cfg.XGB_SCALE_POS_WEIGHT} on the training rows of each fit only",
            f"  XGB_N_ESTIMATORS          = {cfg.XGB_N_ESTIMATORS} (ceiling), "
            f"XGB_EARLY_STOPPING_ROUNDS = {cfg.XGB_EARLY_STOPPING_ROUNDS}",
            f"  XGB_EARLY_STOPPING_FOLD   = {cfg.XGB_EARLY_STOPPING_FOLD}, metric {cfg.XGB_EVAL_METRIC}",
            f"  THRESHOLD_RULE            = {cfg.THRESHOLD_RULE} on fold {cfg.VALIDATION_FOLD}, "
            "ties to the highest threshold",
            f"  TEST_FOLD                 = {cfg.TEST_FOLD}, evaluated once, "
            f"{cfg.LVH_AUTOGEN_COLUMN} = True rows removed",
            f"  LVH_XGB_EDGE_POSITION_TOLERANCE = {cfg.LVH_XGB_EDGE_POSITION_TOLERANCE}"]


def write_csv(df, path, what, extra=()):
    df.to_csv(path, index=False)
    lines = [path.name, "", what, "",
             f"Rows: {len(df)} (excluding the header). Columns: {len(df.columns)}.",
             "Columns: " + ", ".join(df.columns), ""] + list(extra) + [""] + settings_lines()
    path.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- modes
def check_not_trained(folder=OUT):
    # Stop before any fitting if the model, its fold 9 threshold or its fold 10 predictions exist,
    # so a rerun can never pair a new model and threshold with old fold 10 predictions.
    # Same stop and message as 17_lvh_cnn.py l.217 to 218; no override flag, as there.
    existing = [cfg.repo_path(folder / t) for t in TRAINED_TARGETS if (folder / t).exists()]
    if existing:
        fail(f"{', '.join(existing)} already exists: the model has been trained. Not retraining.")


def run_validation(started):
    check_not_trained()
    log = [SCRIPT, f"Mode: validation. Started {started:%Y-%m-%d %H:%M:%S}", ""]
    d, folds_seen = load_cohort("validation")
    train, val, _ = split(d, "validation")
    log += [f"Step 1: LVH cohort without fold {cfg.TEST_FOLD}: {len(d)} ECGs; folds seen {folds_seen}; "
            f"no patient_id in two folds (OK)",
            f"  train folds {cfg.TRAIN_FOLDS}: {len(train)} ECGs, {int(train[LABEL].sum())} positive",
            f"  fold {cfg.VALIDATION_FOLD}: {len(val)} ECGs, {int(val[LABEL].sum())} positive"]

    space = x05.sample_search_space()             # reused from 05 l.131: same 50 combinations, same seed
    write_csv(space, OUT / "search_space.csv",
              "The 50 hyperparameter combinations of the randomised search, sampled once with "
              f"numpy default_rng(SEED = {cfg.SEED}) in XGB_SEARCH_SPACE order. Aggregate settings only.")

    long, tune_seconds = tune(train, val, space)
    wide = cv_wide(long, space)
    best = choose_best(wide)
    edge_lines, edge_table = edge_check(wide)
    log += [f"Step 2: tuning: {len(long)} CV fits in {tune_seconds:.1f} s "
            f"({tune_seconds / 3600:.2f} h); fits near the tree ceiling: "
            f"{int(wide['n_near_ceiling'].sum())}",
            f"Step 3: best combination {int(best['combination'].iloc[0])}, mean CV AUROC "
            f"{best['AUROC_mean'].iloc[0]:.6f} (SD {best['AUROC_sd'].iloc[0]:.6f}), "
            f"{int(best['n_combinations_tied'].iloc[0])} tied"] + ["  " + l for l in edge_lines]
    if int(wide["n_near_ceiling"].sum()):
        fail(f"rule G20: {int(wide['n_near_ceiling'].sum())} CV fits ran within "
             f"{cfg.XGB_CEILING_MARGIN} rounds of the {cfg.XGB_N_ESTIMATORS}-tree ceiling")

    write_csv(wide, OUT / "cv_results.csv",
              "Cross-validation result of every hyperparameter combination for the LVH outcome: the 5 "
              "tuned values, AUROC on each held-out training fold, their mean and SD (ddof = 1), each "
              "fit's best_iteration and the number of fits near the tree ceiling. Aggregate only.")
    write_csv(best, OUT / "best_params.csv",
              "The chosen hyperparameter combination for the LVH outcome: highest mean CV AUROC, exact "
              "ties broken by the lowest combination number. Aggregate only.")
    write_csv(edge_table, OUT / "edge_check.csv",
              "Rule G19 edge check: whether the best combination has a hyperparameter at a range edge "
              "and, if so, how its mean CV AUROC compares with the best fully interior combination. "
              "Aggregate only.", edge_lines)

    t0 = time.perf_counter()
    fit = refit(train, val, best)
    refit_seconds = time.perf_counter() - t0
    fit["model"].save_model(MODEL_JSON)
    MODEL_JSON.with_suffix(".txt").write_text("\n".join(
        [MODEL_JSON.name, "",
         f"The frozen XGBoost model for the single outcome {LABEL}, saved in XGBoost's native JSON "
         f"format after refitting on folds {cfg.TRAIN_FOLDS} with the chosen combination and early "
         f"stopping on fold {cfg.VALIDATION_FOLD}. The full mode loads only this file, checks that it "
         f"still reproduces the stored fold {cfg.VALIDATION_FOLD} predictions exactly, and then "
         f"evaluates fold {cfg.TEST_FOLD} once. MODEL WEIGHTS: never committed.", "",
         f"best_iteration: {fit['best_iteration']} (ceiling {cfg.XGB_N_ESTIMATORS})",
         f"scale_pos_weight: {fit['scale_pos_weight']!r} (negatives / positives on folds "
         f"{cfg.TRAIN_FOLDS} only)",
         f"combination: {int(best['combination'].iloc[0])}", ""] + settings_lines()) + "\n",
        encoding="utf-8")
    val_prob = x05.predict_model(fit["model"], fit["best_iteration"], val[INPUTS].to_numpy(float))
    # Youden threshold on fold 9 only (rule B4); 05 l.438 already takes the highest of any tied thresholds.
    thr, j, n_tied = x05.youden_threshold(val[LABEL].to_numpy(), val_prob)
    log += [f"Step 4: refit in {refit_seconds:.1f} s, best_iteration {fit['best_iteration']}, "
            f"scale_pos_weight {fit['scale_pos_weight']:.4f}; saved {rel(MODEL_JSON)}",
            f"Step 5: fold {cfg.VALIDATION_FOLD} Youden threshold {thr:.6f} (J = {j:.6f}, "
            f"{n_tied} thresholds tied, highest taken)"]

    write_csv(predictions_table(val, val_prob), OUT / "fold9_predictions.csv",
              f"Fold {cfg.VALIDATION_FOLD} predicted probabilities of the LVH outcome from the frozen "
              "model. PER-ECG DATA: never committed.")
    write_csv(pd.DataFrame([{"outcome": LABEL, "threshold": thr, "youden_j": j,
                             "n_thresholds_tied": n_tied, "fold": cfg.VALIDATION_FOLD,
                             "rule": cfg.THRESHOLD_RULE}]), OUT / "thresholds.csv",
              f"The decision threshold for the LVH outcome, set on fold {cfg.VALIDATION_FOLD} by "
              "Youden's J, ties resolved to the highest threshold. Aggregate only.")
    m9 = metrics_row(val, val_prob, thr, cfg.VALIDATION_FOLD)
    write_csv(m9, OUT / "metrics_fold9.csv",
              f"Fold {cfg.VALIDATION_FOLD} performance of the LVH model. Aggregate only.")
    log += [f"  fold {cfg.VALIDATION_FOLD} AUROC {m9['AUROC'].iloc[0]:.6f}, "
            f"AUPRC {m9['AUPRC'].iloc[0]:.6f}",
            "", f"Timing: tuning {tune_seconds:.1f} s, refit {refit_seconds:.1f} s",
            f"Finished {datetime.datetime.now():%Y-%m-%d %H:%M:%S}"]
    return log


def run_full(started):
    log = [SCRIPT, f"Mode: full. Started {started:%Y-%m-%d %H:%M:%S}", ""]
    # Fold 10 is evaluated exactly once: stop rather than overwrite an existing evaluation.
    existing = [t for t in FOLD10_TARGETS if (OUT / t).exists()]
    if existing:
        fail(f"fold {cfg.TEST_FOLD} outputs already exist ({', '.join(existing)}); "
             f"fold {cfg.TEST_FOLD} is evaluated once and these are not overwritten")
    if not MODEL_JSON.exists():
        fail(f"missing {rel(MODEL_JSON)}; run the validation mode first")
    thr_csv = OUT / "thresholds.csv"
    if not thr_csv.exists():
        fail(f"missing {rel(thr_csv)}; run the validation mode first")

    d, folds_seen = load_cohort("full")
    train, val, test = split(d, "full")
    import xgboost as xgb
    model = xgb.XGBClassifier()
    model.load_model(MODEL_JSON)
    best_it = int(model.best_iteration)

    # Fold 9 identity check (rule G18): the frozen model must reproduce the stored fold 9 predictions
    # exactly, otherwise the model or the cohort has changed since the threshold was set.
    # round_trip precision, as everywhere else in this repository: pandas' default float reader loses
    # the last bit, which would make this exact-equality check fail on representation alone.
    stored = pd.read_csv(OUT / "fold9_predictions.csv", float_precision="round_trip")
    recomputed = x05.predict_model(model, best_it, val[INPUTS].to_numpy(float))
    merged = val[[cfg.ID_COLUMN]].assign(now=recomputed).merge(
        stored[[cfg.ID_COLUMN, "prob_lvh"]], on=cfg.ID_COLUMN, how="inner")
    if len(merged) != len(stored) or len(merged) != len(val):
        fail(f"fold {cfg.VALIDATION_FOLD} identity check: {len(val)} fold 9 rows, "
             f"{len(stored)} stored, {len(merged)} matched")
    max_diff = float((merged["now"] - merged["prob_lvh"]).abs().max())
    if max_diff != 0.0:
        fail(f"fold {cfg.VALIDATION_FOLD} identity check failed: the frozen model no longer "
             f"reproduces the stored fold 9 predictions (max difference {max_diff:.3e})")
    thr = float(pd.read_csv(thr_csv, float_precision="round_trip")["threshold"].iloc[0])
    log += [f"Step 1: folds seen {folds_seen}; fold {cfg.TEST_FOLD} evaluation rows: {len(test)} ECGs, "
            f"{int(test[cfg.PATIENT_COLUMN].nunique())} patients, {int(test[LABEL].sum())} positive",
            f"Step 2: loaded {rel(MODEL_JSON)} (best_iteration {best_it}); fold "
            f"{cfg.VALIDATION_FOLD} identity check PASSED (max difference {max_diff:.3e})",
            f"Step 3: threshold {thr:.6f} read from {rel(thr_csv)} (set on fold {cfg.VALIDATION_FOLD})"]

    prob = x05.predict_model(model, best_it, test[INPUTS].to_numpy(float))
    write_csv(predictions_table(test, prob), OUT / "fold10_predictions.csv",
              f"Fold {cfg.TEST_FOLD} predicted probabilities of the LVH outcome, on the evaluation rows "
              f"only ({cfg.LVH_AUTOGEN_COLUMN} = True removed). Written once. PER-ECG DATA: never committed.")
    m10 = metrics_row(test, prob, thr, cfg.TEST_FOLD)
    write_csv(m10, OUT / "metrics_fold10.csv",
              f"Fold {cfg.TEST_FOLD} performance of the LVH model, at the fold {cfg.VALIDATION_FOLD} "
              "threshold. Written once. Aggregate only.")
    log += [f"Step 4: fold {cfg.TEST_FOLD} AUROC {m10['AUROC'].iloc[0]:.6f}, "
            f"AUPRC {m10['AUPRC'].iloc[0]:.6f}, sensitivity {m10['sensitivity'].iloc[0]:.6f}, "
            f"specificity {m10['specificity'].iloc[0]:.6f}",
            f"Finished {datetime.datetime.now():%Y-%m-%d %H:%M:%S}"]
    return log


def main(mode):
    started = datetime.datetime.now()
    OUT.mkdir(parents=True, exist_ok=True)
    log = run_validation(started) if mode == "validation" else run_full(started)
    (OUT / f"lvh_xgboost_{mode}.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validation", "full"])
    ap.add_argument("--no-keep-awake", action="store_true")
    a = ap.parse_args()
    if a.no_keep_awake:
        main(a.mode)
    else:
        with boot.KeepAwake():
            main(a.mode)
