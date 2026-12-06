#!/usr/bin/env python3
"""Run 2, Model 3: cascading weight-randomisation check for SIGNED integrated gradients (read-only).

Purpose : repeats the cascading randomisation of 09_run2_cnn_attribution.py for integrated gradients
          without taking absolute values: per class and step, mean Pearson between the signed trained-
          model map and the signed randomised-model map (12 x 250 flattened), and mean Spearman between
          the signed lead-share vectors (as in 10: |signed total per lead| / sum over leads). Step 0 =
          trained model recomputed vs the stored trained map (check). Same 53 ECGs per class as 09
          (examples.csv), same windows, IG implementation, cascade order and seeding (09 imported, not
          edited). Nothing in results/run2_cnn/ or results/run2_cnn_attribution/ is changed.
Inputs  : config.CNN2_MODEL_PT, results/run2_cnn/fold10_predictions.csv, results/run2_cnn_attribution/
          examples.csv, attr_integrated_gradients_<class>.npz, randomisation_check.csv; config.RUN2_COHORT_CSV;
          100 Hz WFDB records. Settings from scripts/config.py (sections 15, 16 and 17).
Outputs : config.ATTR_CHECK_OUTPUT_DIR: signed_ig_randomisation.csv (+ .txt note),
          signed_ig_randomisation_results.txt.
Usage   : .venv\\Scripts\\python.exe scripts/11_signed_ig_randomisation.py
Rules   : - 09's source guard and identity check; stop if either fails.
          - Stop unless examples.csv window_start equals the recomputed argmax window and the npz, and each
            ECG is a true positive in the npz.
          - Step 0: stop unless mean Pearson is within 1e-6 of 1 and mean Spearman >= 0.999.
          - Steps 1-10: stop unless the |IG| mean Pearson and n_undefined recomputed here equal 09's
            randomisation_check.csv exactly (proves the same cascade and seeding).
          - Stops if signed_ig_randomisation_results.txt already exists.
"""
import copy
import datetime
import importlib.util
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import torch

import config as cfg  # all settings; this script defines none of its own


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# 09 (attribution) and 10 (signed shares) imported without running their main code; neither is edited.
a09 = _load("run2_cnn_attribution", "09_run2_cnn_attribution.py")
a10 = _load("attribution_amplitude_check", "10_attribution_amplitude_check.py")
cnn, run1 = a09.cnn, a09.run1

SCRIPT = "scripts/11_signed_ig_randomisation.py"
OUT = cfg.ATTR_CHECK_OUTPUT_DIR
ATTR = cfg.ATTR_OUTPUT_DIR
RESULTS_TXT = OUT / "signed_ig_randomisation_results.txt"
CSV = OUT / "signed_ig_randomisation.csv"
W = cfg.WINDOW_SAMPLES
K = len(cfg.OUTCOMES)
STEP0_PEARSON_TOL = 1e-6   # approved 2026-11-10
STEP0_SPEARMAN_MIN = 0.999  # approved 2026-11-10


class SignedError(Exception):
    pass


def fail(msg):
    raise SignedError(msg)


def ig_batched(expl, Xw, k):
    # Same batching as 09 run_methods (ATTR_BATCH_WINDOWS windows per call), IG only.
    out = []
    for b in range(0, len(Xw), cfg.ATTR_BATCH_WINDOWS):
        xb = torch.from_numpy(Xw[b:b + cfg.ATTR_BATCH_WINDOWS])
        cb = torch.full((xb.shape[0],), k, dtype=torch.int64)
        out.append(expl.integrated_gradients(xb, cb)[0].numpy())
    return np.concatenate(out)


def compare(new, ref):
    pr = np.array([a09.pearson(a, b) for a, b in zip(new, ref)])
    sn, sr = a10.shares_signed(new), a10.shares_signed(ref)
    sp = np.array([a09.spearman(a, b) for a, b in zip(sn, sr)])
    pr_abs = np.array([a09.pearson(a, b) for a, b in zip(np.abs(new), np.abs(ref))])
    return pr, sp, pr_abs


def nanmean(v):
    return float(np.nanmean(v)) if (~np.isnan(v)).any() else np.nan


def settings_lines():
    return [
        f"Model             : {cfg.repo_path(cfg.CNN2_MODEL_PT)} (frozen; 09 source guard)",
        f"ECGs              : per class the {cfg.ATTR_N_EXAMPLES} examples + {cfg.ATTR_N_RANDOMISATION} randomisation true positives "
        f"of 09 ({cfg.repo_path(ATTR / 'examples.csv')}), on 09's explained window (argmax per-window sigmoid)",
        f"IG                : 09 Explainer.integrated_gradients, baseline zeros, {cfg.IG_STEPS} intervals, trapezoid rule, "
        f"chunks of {cfg.IG_CHUNK_POINTS} points, batches of {cfg.ATTR_BATCH_WINDOWS} windows; target = class logit",
        f"Reference map     : signed trained-model IG from {cfg.repo_path(ATTR)}/attr_integrated_gradients_<class>.npz (the maps 09 used)",
        f"Cascade           : {cfg.ATTR_RANDOMISATION_LAYERS}; each step torch.manual_seed({cfg.SEED}) then reset_parameters() "
        "on a deep copy of the model, cumulative (as 09)",
        "Pearson           : per ECG, signed reference map vs signed map (12 x 250 flattened); NaN if a map is constant; mean over ECGs",
        "Spearman          : per ECG, signed lead shares (|sum over time of IG per lead| / sum over leads, as 10) of reference vs "
        "new; NaN if a vector is constant or has NaN; mean over ECGs",
        f"Step 0            : trained model recomputed vs reference; required mean Pearson within {STEP0_PEARSON_TOL} of 1 and "
        f"mean Spearman >= {STEP0_SPEARMAN_MIN}",
        f"Torch threads     : {cfg.CNN2_TORCH_THREADS}",
    ]


def table_text(df):
    return df.to_string(index=False, float_format=lambda x: repr(float(x)), na_rep="")


def main():
    started = datetime.datetime.now()
    t_start = time.perf_counter()
    print(f"Signed IG randomisation: started {started:%Y-%m-%d %H:%M:%S}", flush=True)
    if RESULTS_TXT.exists() or CSV.exists():
        fail(f"{RESULTS_TXT.name} or {CSV.name} already exists in {OUT}. Not re-running.")
    rand_csv, ex_csv = ATTR / "randomisation_check.csv", ATTR / "examples.csv"
    for p in [cfg.CNN2_MODEL_PT, a09.FOLD10_PRED_CSV, rand_csv, ex_csv] + \
             [ATTR / f"attr_integrated_gradients_{c}.npz" for c in cfg.OUTCOMES]:
        if not p.exists():
            fail(f"Missing input: {p}")
    torch.set_num_threads(cfg.CNN2_TORCH_THREADS)
    checks = []

    # Model with 09's source guard.
    df = cnn.load_cohort(drop_test=False)
    train_ids = sorted(int(i) for i in df[df[cfg.FOLD_COLUMN].isin(cfg.TRAIN_FOLDS)][cfg.ID_COLUMN])
    saved = torch.load(cfg.CNN2_MODEL_PT, map_location="cpu", weights_only=True)
    if saved.get("script") != "08_run2_cnn.py":
        fail(f"model_final.pt stored script {saved.get('script')!r}, expected 08_run2_cnn.py")
    if list(saved.get("train_ecg_ids", [])) != train_ids or saved.get("n_train") != len(train_ids):
        fail("Stored training ecg_ids differ from folds 1 to 8 of run2.csv")
    mean, sd = saved["scaler_mean"], saved["scaler_sd"]
    checks.append(f"Model source: {cfg.repo_path(cfg.CNN2_MODEL_PT)}; stored script 08_run2_cnn.py; stored training ecg_ids equal "
                  f"folds {cfg.TRAIN_FOLDS} of run2.csv (n_train {saved['n_train']}); stored mean {mean!r}, SD {sd!r} used")
    checks.append(cnn.source_guard(cfg.CNN2_MODEL_PT, saved, cnn.fold_frame(df, cfg.TRAIN_FOLDS)))
    model = run1.FcnWang(cfg.CNN_LEADS, K)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Identity check (as 09).
    test = cnn.fold_frame(df, [cfg.ATTR_FOLD])
    X = cnn.read_signals(test, "test")
    cnn.apply_scaler(X, mean, sd)
    Y = test[cfg.OUTCOMES].to_numpy(dtype=np.int64)
    _, _, _, scores = run1.evaluate(model, X, Y, X.shape[2])
    old = pd.read_csv(a09.FOLD10_PRED_CSV, float_precision="round_trip")
    if not old[cfg.ID_COLUMN].equals(test[cfg.ID_COLUMN].reset_index(drop=True)):
        fail("fold 10 ecg_id order differs from fold10_predictions.csv")
    probs = scores.astype(np.float64)
    if not np.array_equal(probs, old[[f"prob_{c}" for c in cfg.OUTCOMES]].to_numpy()):
        fail("Identity check failed: reproduced fold 10 probabilities differ from fold10_predictions.csv")
    checks.append(f"Identity check: fold {cfg.ATTR_FOLD} probabilities ({len(test)} ECGs x {K} classes) reproduced with "
                  f"08's evaluation path equal fold10_predictions.csv exactly")
    print(checks[-1], flush=True)

    # Window choice (as 09).
    starts = run1.window_starts(X.shape[2])
    S = len(starts)
    win_p = np.empty((len(X), S, K), dtype=np.float32)
    with torch.no_grad():
        for b in range(0, len(X), run1.EVAL_RECORDS):
            xb = X[b:b + run1.EVAL_RECORDS]
            B = xb.shape[0]
            w = np.stack([xb[:, :, s:s + W] for s in starts], axis=1).reshape(B * S, cfg.CNN_LEADS, W)
            win_p[b:b + B] = torch.sigmoid(model(torch.from_numpy(w))).reshape(B, S, K).numpy()
    best_w = win_p.argmax(axis=1)

    # The 53 ECGs per class from examples.csv (09's order: examples, then randomisation draws).
    ex = pd.read_csv(ex_csv, float_precision="round_trip")
    pos = {int(e): i for i, e in enumerate(test[cfg.ID_COLUMN])}
    sets = {}
    for k, c in enumerate(cfg.OUTCOMES):
        e = pd.concat([ex[(ex["class"] == c) & (ex["role"] == "example")],
                       ex[(ex["class"] == c) & (ex["role"] == "randomisation")]])
        if len(e) != cfg.ATTR_N_EXAMPLES + cfg.ATTR_N_RANDOMISATION:
            fail(f"{c}: {len(e)} ECGs in examples.csv")
        z = np.load(ATTR / f"attr_integrated_gradients_{c}.npz")
        zpos = {int(i): j for j, i in enumerate(z["ecg_id"])}
        rows, st, ref = [], [], []
        for _, r in e.iterrows():
            eid, s = int(r["ecg_id"]), int(r["window_start"])
            if eid not in pos or eid not in zpos:
                fail(f"{c}: ecg_id {eid} not in fold 10 or npz")
            i, j = pos[eid], zpos[eid]
            if starts[best_w[i, k]] != s or int(z["window_start"][j]) != s:
                fail(f"{c}: ecg_id {eid} window_start differs (examples.csv {s}, recomputed {starts[best_w[i, k]]}, "
                     f"npz {int(z['window_start'][j])})")
            if int(z["tp"][j]) != 1 or Y[i, k] != 1:
                fail(f"{c}: ecg_id {eid} is not a true positive")
            rows.append(i)
            st.append(s)
            ref.append(z["maps"][j])
        Xw = np.stack([X[i, :, s:s + W] for i, s in zip(rows, st)]).astype(np.float32)
        sets[c] = dict(Xw=Xw, ref=np.stack(ref))
    checks.append(f"ECG set: per class {cfg.ATTR_N_EXAMPLES + cfg.ATTR_N_RANDOMISATION} ECGs from examples.csv; window_start "
                  f"equals the recomputed argmax window and the npz for all; all are true positives")
    print(checks[-1], flush=True)

    out_rows = []
    rc = pd.read_csv(rand_csv, float_precision="round_trip")
    rc = rc[rc["method"] == "integrated_gradients"].set_index(["class", "step"])

    # Step 0: trained model recomputed.
    t0 = time.perf_counter()
    trained = a09.Explainer(model)
    s0 = []
    for k, c in enumerate(cfg.OUTCOMES):
        new = ig_batched(trained, sets[c]["Xw"], k)
        ref = sets[c]["ref"]
        pr, sp, _ = compare(new, ref)
        mp, ms = nanmean(pr), nanmean(sp)
        n_sp_lt1 = int((sp < 1).sum())
        maxdiff = float(np.max(np.abs(new.astype(np.float64) - ref.astype(np.float64))))
        s0.append(f"Step 0 {c}: mean Pearson {mp!r} (|1 - mean| = {abs(1 - mp)!r}), mean Spearman {ms!r}, ECGs with "
                  f"Spearman < 1: {n_sp_lt1}, undefined Pearson {int(np.isnan(pr).sum())}, undefined Spearman "
                  f"{int(np.isnan(sp).sum())}, largest absolute map difference {maxdiff!r}")
        print(s0[-1], flush=True)
        out_rows.append({"class": c, "step": 0, "layer_randomised": "none", "n": len(pr),
                         "mean_pearson_signed_map": mp, "n_undefined_pearson": int(np.isnan(pr).sum()),
                         "mean_spearman_signed_shares": ms, "n_undefined_spearman": int(np.isnan(sp).sum())})
        if not (abs(1 - mp) <= STEP0_PEARSON_TOL) or not (ms >= STEP0_SPEARMAN_MIN):
            checks += s0
            fail(f"Step 0 check failed for {c}: mean Pearson {mp!r}, mean Spearman {ms!r}")
    checks += s0
    checks.append(f"Step 0 check passed: mean Pearson within {STEP0_PEARSON_TOL} of 1 and mean Spearman >= "
                  f"{STEP0_SPEARMAN_MIN} for every class ({time.perf_counter() - t0:.1f} s)")
    print(checks[-1], flush=True)

    # Steps 1-10: 09's cascade.
    rmodel = copy.deepcopy(model)
    rep = []
    for step, layer in enumerate(cfg.ATTR_RANDOMISATION_LAYERS, start=1):
        torch.manual_seed(cfg.SEED)
        a09.get_module(rmodel, layer).reset_parameters()
        for p in rmodel.parameters():
            p.requires_grad_(False)
        ex_r = a09.Explainer(rmodel)
        for k, c in enumerate(cfg.OUTCOMES):
            new = ig_batched(ex_r, sets[c]["Xw"], k)
            pr, sp, pr_abs = compare(new, sets[c]["ref"])
            mine, nund = nanmean(pr_abs), int(np.isnan(pr_abs).sum())
            theirs = rc.loc[(c, step)]
            if not (mine == float(theirs["mean_pearson"]) and nund == int(theirs["n_undefined"])
                    and theirs["layer_randomised"] == layer):
                fail(f"Replication failed at step {step} ({layer}), {c}: |IG| mean Pearson {mine!r} (n_undefined {nund}) vs "
                     f"randomisation_check.csv {float(theirs['mean_pearson'])!r} ({int(theirs['n_undefined'])})")
            out_rows.append({"class": c, "step": step, "layer_randomised": layer, "n": len(pr),
                             "mean_pearson_signed_map": nanmean(pr), "n_undefined_pearson": int(np.isnan(pr).sum()),
                             "mean_spearman_signed_shares": nanmean(sp), "n_undefined_spearman": int(np.isnan(sp).sum())})
        rep.append(step)
        print(f"Step {step} ({layer}) done, replication equal for all classes, {time.perf_counter() - t0:.1f} s", flush=True)
    checks.append(f"Replication: at every step 1-{len(rep)} and class, the |IG| mean Pearson and n_undefined recomputed here "
                  f"equal randomisation_check.csv (integrated_gradients) exactly")

    res = pd.DataFrame(out_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(CSV, index=False)
    note = [CSV.name, f"Written: {datetime.datetime.now():%Y-%m-%d %H:%M:%S} by {SCRIPT}", "", "WHAT IT IS",
            "Cascading weight randomisation for SIGNED integrated gradients: per class and step (0 = trained model "
            "recomputed, check; 1-10 = one more layer re-initialised, output back to first conv, as 09), mean over the 53 "
            "ECGs of the Pearson correlation between the signed trained-model map and the signed map (12 x 250 flattened), "
            "and of the Spearman correlation between their signed lead-share vectors. n_undefined = ECGs excluded from the "
            "mean (constant map or constant/undefined share vector). Report only; no stop rule beyond the checks.",
            "", "ROWS AND COLUMNS", f"Rows: {len(res)}", f"Columns: {', '.join(res.columns)}",
            "", "CHECKS"] + checks + ["", "SETTINGS"] + settings_lines()
    CSV.with_suffix(".txt").write_text("\n".join(note) + "\n", encoding="utf-8")

    total = time.perf_counter() - t_start
    lines = ["Run 2, Model 3: signed integrated gradients, cascading weight randomisation",
             f"Date run: {started:%Y-%m-%d %H:%M:%S}",
             f"Script: {SCRIPT} (Python {platform.python_version()}, torch {torch.__version__}, threads "
             f"{torch.get_num_threads()}, numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__})",
             "", "SETTINGS"] + settings_lines() + ["", "CHECKS"] + checks + \
            ["", "SIGNED IG RANDOMISATION", table_text(res), "", f"Run time: {total:.1f} s ({total / 60:.1f} min)"]
    RESULTS_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[5:]), flush=True)


if __name__ == "__main__":
    try:
        with cnn.KeepAwake():
            main()
    except (SignedError, cnn.Cnn2Error, run1.CnnError, a09.AttrError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
