"""fcn_wang CNN on the single LVH outcome, by the same method as 08_run2_cnn.py.

Purpose : trains one fcn_wang from scratch on the raw 12-lead waveform for the cardiologist LVH label
          (config rule C6), on the LVH cohort. Mode 'validation' trains the full EPOCHS schedule on
          folds 1 to 8 with balanced class weights, logs fold 9 each epoch, saves the epoch-EPOCHS
          model and sets the fold 9 Youden threshold. Mode 'full' loads that frozen model, checks its
          provenance and its fold 9 predictions, and evaluates fold 10 once.
Inputs  : results/lvh/lvh_cohort.csv (built by 15_lvh_cohort.py) and the raw PTB-XL 100 Hz records.
Outputs : results/lvh_cnn/: training_log.csv, model_final.pt, fold9_predictions.csv, thresholds.csv,
          metrics_fold9.csv (validation), then fold10_predictions.csv and metrics_fold10.csv (full).
          A .txt note accompanies every CSV and the model file.
Usage   : .venv\\Scripts\\python.exe scripts\\17_lvh_cnn.py validation [--no-keep-awake]
          .venv\\Scripts\\python.exe scripts\\17_lvh_cnn.py full       [--no-keep-awake]
Rules   : every setting comes from config.py (sections 9, 15 and 21); this script defines none.
          Architecture and hyperparameters are Run 2's (section 9 and 15), unchanged, with one output
          unit instead of five. The normalisation scaler and the class weights are fitted on folds 1
          to 8 only. Fold 9 is logged and sets the threshold; it never fits weights. Fold 10 is
          evaluated exactly once and the full mode stops if its outputs already exist. Age and sex are
          never inputs.
"""
import argparse
import datetime
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg


def _load(name, alias):
    # Scripts whose names start with a digit are loaded by path, as 08_run2_cnn.py l.63-65 does.
    # None of them writes anything when imported (their work is behind __name__ == "__main__").
    spec = importlib.util.spec_from_file_location(alias, Path(__file__).with_name(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


boot = _load("13_bootstrap.py", "boot13")     # KeepAwake
run1 = _load("02_run1_cnn.py", "run1_cnn")    # signals, scaler, model, window layout
c08 = _load("08_run2_cnn.py", "cnn08")        # optimiser, weighted epoch, Youden threshold
x05 = _load("05_run2_xgboost.py", "xgb05")    # thresholded (one shared scoring rule for every model)

SCRIPT_NAME = "17_lvh_cnn.py"
SCRIPT = f"scripts/{SCRIPT_NAME}"
OUT = cfg.LVH_CNN_OUTPUT_DIR
MODEL_PT = cfg.LVH_CNN_MODEL_PT
LABEL = cfg.LVH_LABEL_COLUMN
ID_COLUMNS = [cfg.ID_COLUMN, cfg.PATIENT_COLUMN, cfg.SEX_COLUMN, "age_band"]
N_OUTPUTS = 1                                  # one binary outcome, against five in Run 2
FOLD10_TARGETS = ["fold10_predictions.csv", "metrics_fold10.csv"]


class LvhCnnError(Exception):
    pass


def fail(msg):
    raise LvhCnnError(f"{SCRIPT}: {msg}")


def rel(p):
    return str(Path(p).resolve().relative_to(cfg.ROOT)).replace("\\", "/")


# ---------------------------------------------------------------- step 1: data
def load_cohort(mode):
    if not cfg.LVH_COHORT_CSV.exists():
        fail(f"missing {rel(cfg.LVH_COHORT_CSV)}; run 15_lvh_cohort.py first")
    needed = ID_COLUMNS + [cfg.FOLD_COLUMN, cfg.FILENAME_COLUMN, LABEL, "eval_fold10"]
    header = pd.read_csv(cfg.LVH_COHORT_CSV, nrows=0).columns
    missing = [c for c in needed if c not in header]
    if missing:
        fail(f"columns missing from {rel(cfg.LVH_COHORT_CSV)}: {missing}")
    df = pd.read_csv(cfg.LVH_COHORT_CSV, usecols=needed,
                     dtype={cfg.FILENAME_COLUMN: str})[needed]
    if df.isna().any().any():
        fail(f"missing values in columns: {df.columns[df.isna().any()].tolist()}")
    if df[cfg.ID_COLUMN].duplicated().any():
        fail(f"duplicate {cfg.ID_COLUMN} in the cohort file")
    if not set(df[LABEL].unique()) <= {0, 1}:
        fail(f"{LABEL} has values other than 0/1")
    per_patient = df.groupby(cfg.PATIENT_COLUMN)[cfg.FOLD_COLUMN].nunique()
    shared = per_patient[per_patient > 1]
    if len(shared):
        fail(f"{len(shared)} patient_id values appear in more than one fold")
    folds_seen = sorted(int(f) for f in df[cfg.FOLD_COLUMN].unique())
    if mode == "validation":   # fold 10 discarded right after reading, before any signal is loaded
        df = df[df[cfg.FOLD_COLUMN] != cfg.TEST_FOLD].reset_index(drop=True)
    return df, folds_seen


def load_train_val(df):
    # Mirrors 08_run2_cnn.py l.503 load_train_val: training folds and fold 9 only, scaler fitted on
    # the training folds and applied to both.
    train = c08.fold_frame(df, cfg.TRAIN_FOLDS)
    val = c08.fold_frame(df, [cfg.VALIDATION_FOLD])
    c08.assert_not_test(train, "training and normalisation", allowed=set(cfg.TRAIN_FOLDS))
    c08.assert_not_test(val, "logging and the threshold", allowed={cfg.VALIDATION_FOLD})
    t0 = time.perf_counter()
    X_train = c08.read_signals(train, "train")
    X_val = c08.read_signals(val, "fold 9")
    load_s = time.perf_counter() - t0
    mean, sd = run1.fit_scaler(X_train)        # training folds only, never fold 9 or fold 10
    run1.apply_scaler(X_train, mean, sd)
    run1.apply_scaler(X_val, mean, sd)
    return train, val, X_train, X_val, mean, sd, load_s


# ---------------------------------------------------------------- step 2: weights and evaluation
def class_weights(train):
    # Balanced weights for the one outcome, from the folds 1 to 8 labels only: positive weight
    # n / (2 * pos), negative weight n / (2 * neg), so the mean weight is 1. Same rule as
    # 08_run2_cnn.py l.202, written for a single class here.
    if cfg.CNN2_CLASS_WEIGHT != "balanced":
        fail(f"CNN2_CLASS_WEIGHT {cfg.CNN2_CLASS_WEIGHT!r} not supported; only 'balanced'")
    c08.assert_not_test(train, "class weights", allowed=set(cfg.TRAIN_FOLDS))
    if set(train[cfg.FOLD_COLUMN].unique()) != set(cfg.TRAIN_FOLDS):
        fail(f"class weights must use exactly folds {cfg.TRAIN_FOLDS}")
    y = train[LABEL].to_numpy(np.int64)
    n, pos = len(y), int(y.sum())
    neg = n - pos
    if pos == 0 or neg == 0:
        fail(f"{LABEL} has no positives or no negatives in folds {cfg.TRAIN_FOLDS}")
    w_pos, w_neg = n / (2.0 * pos), n / (2.0 * neg)
    if not math.isclose((pos * w_pos + neg * w_neg) / n, 1.0, abs_tol=1e-12):
        fail("mean class weight is not 1")
    return [float(w_pos)], [float(w_neg)]


def evaluate_one(model, X, Y, length):
    # Same computation as 02_run1_cnn.py l.187 evaluate, with the class count taken from this script's
    # N_OUTPUTS instead of len(cfg.OUTCOMES): loss over every window, then the per-record probability
    # as the element-wise maximum of the sigmoid outputs across that record's windows
    # (cfg.TEST_AGGREGATION), and AUROC on those per-record probabilities.
    model.eval()
    starts = run1.window_starts(length)
    S, n = len(starts), X.shape[0]
    loss_sum, elems = 0.0, 0
    scores = np.empty((n, N_OUTPUTS), dtype=np.float64)
    with torch.no_grad():
        for b in range(0, n, run1.EVAL_RECORDS):
            xb = X[b:b + run1.EVAL_RECORDS]
            B = xb.shape[0]
            w = np.stack([xb[:, :, s:s + cfg.WINDOW_SAMPLES] for s in starts], axis=1)
            w = torch.from_numpy(w.reshape(B * S, cfg.CNN_LEADS, cfg.WINDOW_SAMPLES))
            logits = model(w).reshape(B, S, N_OUTPUTS)
            yb = torch.from_numpy(Y[b:b + B].astype(np.float32)).unsqueeze(1).expand(B, S, N_OUTPUTS)
            loss_sum += torch.nn.functional.binary_cross_entropy_with_logits(
                logits, yb, reduction="sum").item()
            elems += logits.numel()
            scores[b:b + B] = torch.sigmoid(logits).max(dim=1).values.numpy()
    return loss_sum / elems, roc_auc_score(Y[:, 0], scores[:, 0]), scores


def predictions_table(frame, scores):
    t = frame[ID_COLUMNS + [LABEL]].copy()
    t["prob_lvh"] = scores[:, 0].astype(np.float64)
    return t


def metrics_row(frame, prob, threshold, fold):
    y = frame[LABEL].to_numpy()
    m = x05.thresholded(y, prob, threshold)     # 05 l.458: a record is positive at prob >= threshold
    return pd.DataFrame([{"outcome": LABEL, "fold": fold, "n_ecgs": len(frame),
                          "n_patients": int(frame[cfg.PATIENT_COLUMN].nunique()),
                          "positives": int(y.sum()), "prevalence": float(y.mean()),
                          "AUROC": roc_auc_score(y, prob),
                          "AUPRC": average_precision_score(y, prob),
                          "threshold": threshold, **m}])


# ---------------------------------------------------------------- notes
def settings_lines():
    return ["Settings (config.py sections 9, 15 and 21)",
            f"  architecture              = fcn_wang, {cfg.CONV_FILTERS} filters, {cfg.CONV_KERNELS} "
            f"kernels, head {cfg.HEAD_POOLING} pooling + {cfg.HEAD_HIDDEN} units, "
            f"{N_OUTPUTS} output unit (Run 2 used {len(cfg.OUTCOMES)})",
            f"  signal                    = {cfg.CNN_LEADS} leads at {cfg.CNN_SAMPLING_RATE_HZ} Hz, "
            f"{cfg.WINDOW_SAMPLES}-sample windows, stride {cfg.WINDOW_STRIDE} for evaluation",
            f"  outcome                   = {LABEL} (scp_codes {cfg.LVH_LABEL_CODE} at likelihood "
            f">= {cfg.LVH_LABEL_MIN_LIKELIHOOD}); age and sex are not inputs",
            f"  EPOCHS                    = {cfg.EPOCHS} (no early stopping, no checkpoint selection)",
            f"  BATCH_SIZE                = {cfg.BATCH_SIZE}, OPTIMIZER {cfg.OPTIMIZER}, "
            f"MAX_LR {cfg.MAX_LR}, WEIGHT_DECAY {cfg.WEIGHT_DECAY}",
            f"  CNN2_CLASS_WEIGHT         = {cfg.CNN2_CLASS_WEIGHT}, from folds {cfg.TRAIN_FOLDS} only",
            f"  SCALER_FIT_FOLDS          = {cfg.SCALER_FIT_FOLDS} (one mean and one SD, flattened)",
            f"  TEST_AGGREGATION          = {cfg.TEST_AGGREGATION} over a record's windows",
            f"  THRESHOLD_RULE            = {cfg.THRESHOLD_RULE} on fold {cfg.VALIDATION_FOLD}, "
            "ties to the highest threshold",
            f"  TEST_FOLD                 = {cfg.TEST_FOLD}, evaluated once, "
            f"{cfg.LVH_AUTOGEN_COLUMN} = True rows removed",
            f"  SEED                      = {cfg.SEED}, CNN2_TORCH_THREADS = {cfg.CNN2_TORCH_THREADS}"]


def write_csv(df, path, what, extra=()):
    df.to_csv(path, index=False)
    write_note(path, what, [f"Rows: {len(df)} (excluding the header). Columns: {len(df.columns)}.",
                            "Columns: " + ", ".join(df.columns)] + list(extra))


def write_note(path, what, extra=()):
    lines = [path.name, "", what, ""] + list(extra) + [""] + settings_lines()
    path.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- modes
def run_validation(started):
    if MODEL_PT.exists():
        fail(f"{rel(MODEL_PT)} already exists: the model has been trained. Not retraining.")
    log = [SCRIPT, f"Mode: validation. Started {started:%Y-%m-%d %H:%M:%S}", ""]
    df, folds_seen = load_cohort("validation")
    train, val, X_train, X_val, mean, sd, load_s = load_train_val(df)
    rng = c08.set_seeds()
    model = run1.FcnWang(cfg.CNN_LEADS, N_OUTPUTS)
    opt, sched, spe = c08.build_optimiser(model, len(X_train))
    Y_train = train[[LABEL]].to_numpy(np.float32)
    Y_val = val[[LABEL]].to_numpy(np.int64)
    w_pos, w_neg = class_weights(train)
    weight_line = (f"Class weights ({cfg.CNN2_CLASS_WEIGHT}, from folds {cfg.TRAIN_FOLDS}, "
                   f"n {len(train)}): pos {w_pos[0]:.6f}, neg {w_neg[0]:.6f}")
    length = X_train.shape[2]
    log += [f"Step 1: patient separation checked over folds {folds_seen}: no patient_id in two folds",
            f"  train folds {cfg.TRAIN_FOLDS}: {len(train)} ECGs, {int(train[LABEL].sum())} positive; "
            f"fold {cfg.VALIDATION_FOLD}: {len(val)} ECGs, {int(val[LABEL].sum())} positive",
            f"  signals loaded in {load_s:.1f} s; scaler (folds {cfg.TRAIN_FOLDS}) mean {mean!r}, SD {sd!r}",
            f"  {weight_line}",
            f"  model parameters {sum(p.numel() for p in model.parameters())}, batches per epoch {spe}"]
    print("\n".join(log), flush=True)

    cols = ["epoch", "learning_rate", "train_loss", "fold9_loss", "fold9_auroc",
            "train_seconds", "eval_seconds"]
    rows = []
    OUT.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, cfg.EPOCHS + 1):
        t0 = time.perf_counter()
        tl = c08.train_one_epoch_weighted(model, opt, sched, X_train, Y_train, rng, length,
                                          w_pos, w_neg)
        t_train = time.perf_counter() - t0
        lr_now = opt.param_groups[0]["lr"]
        t0 = time.perf_counter()
        vl, va, _ = evaluate_one(model, X_val, Y_val, length)
        t_eval = time.perf_counter() - t0
        rows.append([epoch, lr_now, tl, vl, va, t_train, t_eval])
        pd.DataFrame(rows, columns=cols).to_csv(OUT / "training_log.csv", index=False)
        print(f"epoch {epoch:2d} | lr {lr_now:.4e} | train loss {tl:.6f} | fold 9 loss {vl:.6f} | "
              f"fold 9 AUROC {va:.6f} | {t_train:.1f} s + {t_eval:.1f} s", flush=True)
        # Rule G20: a non-finite loss stops the run rather than producing a silent result.
        if not (math.isfinite(tl) and math.isfinite(vl)):
            fail(f"non-finite loss at epoch {epoch}: train {tl!r}, fold 9 {vl!r}")
    tlog = pd.DataFrame(rows, columns=cols)
    if len(tlog) != cfg.EPOCHS or int(tlog["epoch"].iloc[-1]) != cfg.EPOCHS:
        fail(f"training stopped after {len(tlog)} epochs, expected {cfg.EPOCHS}")

    train_ids = sorted(int(i) for i in train[cfg.ID_COLUMN])
    torch.save({"state_dict": model.state_dict(), "train_ecg_ids": train_ids,
                "n_train": len(train_ids), "cohort_file": str(cfg.LVH_COHORT_CSV),
                "scaler_mean": mean, "scaler_sd": sd, "script": SCRIPT_NAME, "epochs": cfg.EPOCHS,
                "torch_threads": torch.get_num_threads(), "outcome": LABEL,
                "n_outputs": N_OUTPUTS, "class_weight": cfg.CNN2_CLASS_WEIGHT,
                "pos_weight": w_pos, "neg_weight": w_neg}, MODEL_PT)
    write_note(MODEL_PT,
               f"fcn_wang weights after epoch {cfg.EPOCHS} (no checkpoint selection), trained from "
               f"scratch on folds {cfg.TRAIN_FOLDS} of the LVH cohort for the single outcome {LABEL} "
               f"with class-weighted BCE ({cfg.CNN2_CLASS_WEIGHT}). torch.save dict: state_dict, "
               "train_ecg_ids, n_train, cohort_file, scaler_mean, scaler_sd, script, epochs, "
               "torch_threads, outcome, n_outputs, class_weight, pos_weight, neg_weight. Load with "
               "torch.load(weights_only=True). MODEL WEIGHTS: never committed.",
               [f"n_train: {len(train_ids)}", f"scaler_mean: {mean!r}", f"scaler_sd: {sd!r}",
                weight_line])
    write_csv(tlog, OUT / "training_log.csv",
              f"One row per epoch: learning rate after the epoch, mean class-weighted training BCE "
              f"loss, fold {cfg.VALIDATION_FOLD} BCE loss (unweighted) over all windows, fold "
              f"{cfg.VALIDATION_FOLD} AUROC on the per-record probabilities, and the seconds spent "
              f"training and evaluating. Fold {cfg.VALIDATION_FOLD} is logged only: there is no early "
              f"stopping and the epoch-{cfg.EPOCHS} model is kept. Aggregate only.")

    _, _, scores = evaluate_one(model, X_val, Y_val, length)
    prob = scores[:, 0]
    thr, j, n_tied = c08.youden_threshold(val[LABEL].to_numpy(), prob)
    write_csv(predictions_table(val, scores), OUT / "fold9_predictions.csv",
              f"Fold {cfg.VALIDATION_FOLD} predicted probability of the LVH outcome from the "
              f"epoch-{cfg.EPOCHS} model (element-wise max of the sigmoid outputs over stride-"
              f"{cfg.WINDOW_STRIDE} windows). PER-ECG DATA: never committed.")
    write_csv(pd.DataFrame([{"outcome": LABEL, "threshold": thr, "youden_j": j,
                             "n_thresholds_tied": n_tied, "fold": cfg.VALIDATION_FOLD,
                             "rule": cfg.THRESHOLD_RULE}]), OUT / "thresholds.csv",
              f"The decision threshold for the LVH outcome, set on fold {cfg.VALIDATION_FOLD} by "
              "Youden's J, ties resolved to the highest threshold. Aggregate only.")
    m9 = metrics_row(val, prob, thr, cfg.VALIDATION_FOLD)
    write_csv(m9, OUT / "metrics_fold9.csv",
              f"Fold {cfg.VALIDATION_FOLD} performance of the LVH CNN. Aggregate only.")
    log += ["", f"Step 2: trained {cfg.EPOCHS} epochs; training {tlog['train_seconds'].sum():.1f} s, "
            f"fold {cfg.VALIDATION_FOLD} evaluation {tlog['eval_seconds'].sum():.1f} s",
            f"Step 3: saved {rel(MODEL_PT)}",
            f"Step 4: fold {cfg.VALIDATION_FOLD} Youden threshold {thr:.6f} (J = {j:.6f}, "
            f"{n_tied} tied, highest taken); AUROC {m9['AUROC'].iloc[0]:.6f}, "
            f"AUPRC {m9['AUPRC'].iloc[0]:.6f}",
            f"Finished {datetime.datetime.now():%Y-%m-%d %H:%M:%S}"]
    return log


def run_full(started):
    log = [SCRIPT, f"Mode: full. Started {started:%Y-%m-%d %H:%M:%S}", ""]
    existing = [t for t in FOLD10_TARGETS if (OUT / t).exists()]
    if existing:
        fail(f"fold {cfg.TEST_FOLD} outputs already exist ({', '.join(existing)}); "
             f"fold {cfg.TEST_FOLD} is evaluated once and these are not overwritten")
    for p in [MODEL_PT, OUT / "fold9_predictions.csv", OUT / "thresholds.csv",
              OUT / "metrics_fold9.csv", OUT / "training_log.csv"]:
        if not p.exists():
            fail(f"run the validation mode first; missing {rel(p)}")

    df, folds_seen = load_cohort("full")
    saved = torch.load(MODEL_PT, weights_only=True)
    # Provenance guard: only this script's own model file is accepted, and its stored training ECGs,
    # outcome and class weights must match what folds 1 to 8 of the current cohort give.
    train = c08.fold_frame(df, cfg.TRAIN_FOLDS)
    w_pos, w_neg = class_weights(train)
    train_ids = sorted(int(i) for i in train[cfg.ID_COLUMN])
    if saved.get("script") != SCRIPT_NAME or saved.get("outcome") != LABEL:
        fail(f"{rel(MODEL_PT)} was written by {saved.get('script')!r} for outcome "
             f"{saved.get('outcome')!r}; only {SCRIPT_NAME} / {LABEL} is accepted")
    if saved.get("train_ecg_ids") != train_ids:
        fail(f"{rel(MODEL_PT)}: the stored training ecg_ids differ from folds {cfg.TRAIN_FOLDS} "
             f"of {rel(cfg.LVH_COHORT_CSV)} ({saved.get('n_train')} stored, {len(train_ids)} now)")
    if (saved.get("class_weight") != cfg.CNN2_CLASS_WEIGHT or saved.get("pos_weight") != w_pos
            or saved.get("neg_weight") != w_neg):
        fail(f"{rel(MODEL_PT)}: the stored class weights differ from those recomputed from "
             f"folds {cfg.TRAIN_FOLDS}")
    mean, sd = saved["scaler_mean"], saved["scaler_sd"]

    model = run1.FcnWang(cfg.CNN_LEADS, N_OUTPUTS)
    model.load_state_dict(saved["state_dict"])
    c08.set_seeds()

    # Fold 9 identity check (rule G18) before fold 10 is touched: the frozen model must reproduce the
    # stored fold 9 predictions exactly, otherwise the model or the cohort changed after the threshold.
    val = c08.fold_frame(df, [cfg.VALIDATION_FOLD])
    c08.assert_not_test(val, "the fold 9 identity check", allowed={cfg.VALIDATION_FOLD})
    X_val = c08.read_signals(val, "fold 9")
    run1.apply_scaler(X_val, mean, sd)
    _, _, s_val = evaluate_one(model, X_val, val[[LABEL]].to_numpy(np.int64), X_val.shape[2])
    # round_trip precision, as everywhere else in this repository: pandas' default float reader loses
    # the last bit, which would make this exact-equality check fail on representation alone.
    stored = pd.read_csv(OUT / "fold9_predictions.csv", float_precision="round_trip")
    merged = val[[cfg.ID_COLUMN]].assign(now=s_val[:, 0]).merge(
        stored[[cfg.ID_COLUMN, "prob_lvh"]], on=cfg.ID_COLUMN, how="inner")
    if len(merged) != len(stored) or len(merged) != len(val):
        fail(f"fold {cfg.VALIDATION_FOLD} identity check: {len(val)} rows, {len(stored)} stored, "
             f"{len(merged)} matched")
    max_diff = float((merged["now"] - merged["prob_lvh"]).abs().max())
    if max_diff != 0.0:
        fail(f"fold {cfg.VALIDATION_FOLD} identity check failed: the frozen model no longer "
             f"reproduces the stored fold 9 predictions (max difference {max_diff:.3e})")

    thr = float(pd.read_csv(OUT / "thresholds.csv",
                            float_precision="round_trip")["threshold"].iloc[0])
    test = df[(df[cfg.FOLD_COLUMN] == cfg.TEST_FOLD) & (df["eval_fold10"] == 1)].reset_index(drop=True)
    X_test = c08.read_signals(test, f"fold {cfg.TEST_FOLD}")
    run1.apply_scaler(X_test, mean, sd)
    _, _, s_test = evaluate_one(model, X_test, test[[LABEL]].to_numpy(np.int64), X_test.shape[2])
    prob = s_test[:, 0]
    log += [f"Step 1: folds seen {folds_seen}; provenance guard passed "
            f"({saved['n_train']} training ECGs, outcome {saved['outcome']}, class weights match)",
            f"Step 2: fold {cfg.VALIDATION_FOLD} identity check PASSED "
            f"(max difference {max_diff:.3e})",
            f"Step 3: threshold {thr:.6f} from fold {cfg.VALIDATION_FOLD}; fold {cfg.TEST_FOLD} "
            f"evaluation rows {len(test)} ECGs, {int(test[cfg.PATIENT_COLUMN].nunique())} patients, "
            f"{int(test[LABEL].sum())} positive"]

    write_csv(predictions_table(test, s_test), OUT / "fold10_predictions.csv",
              f"Fold {cfg.TEST_FOLD} predicted probability of the LVH outcome, on the evaluation rows "
              f"only ({cfg.LVH_AUTOGEN_COLUMN} = True removed). Written once. "
              "PER-ECG DATA: never committed.")
    m10 = metrics_row(test, prob, thr, cfg.TEST_FOLD)
    write_csv(m10, OUT / "metrics_fold10.csv",
              f"Fold {cfg.TEST_FOLD} performance of the LVH CNN, at the fold {cfg.VALIDATION_FOLD} "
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
    (OUT / f"lvh_cnn_{mode}.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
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
