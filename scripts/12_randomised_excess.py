#!/usr/bin/env python3
"""Run 2, Model 3: amplitude excess of signed IG under the fully randomised model (read-only).

Purpose : computes signed integrated gradients for every fold 10 true positive per class with the
          fully randomised CNN (step 10 of the cascade in 09/11: all 10 layers re-initialised), and per
          class and lead reports (a) randomised excess = mean randomised signed-IG share - mean amplitude
          share, and (b) the per-ECG difference trained excess - randomised excess, averaged, with a 95%
          patient-level bootstrap interval. Trained signed-IG and amplitude shares are those of 10.
          09, 10 and 11 are imported, not edited. Nothing in results/run2_cnn/ or
          results/run2_cnn_attribution/ is changed.
Inputs  : config.CNN2_MODEL_PT, results/run2_cnn/fold10_predictions.csv, results/run2_cnn_attribution/
          examples.csv and attr_integrated_gradients_<class>.npz; results/run2_cnn_attribution_checks/
          signed_ig_randomisation.csv and per_ecg_amplitude_and_signed_ig_shares.csv; config.RUN2_COHORT_CSV;
          100 Hz WFDB records. Settings from scripts/config.py (sections 15, 16 and 17).
Outputs : config.ATTR_CHECK_OUTPUT_DIR, each CSV with a .txt note: randomised_excess.csv,
          randomised_excess_difference.csv, per_ecg_randomised_signed_ig_shares.csv;
          randomised_excess_results.txt.
Usage   : .venv\\Scripts\\python.exe scripts/12_randomised_excess.py
Rules   : - 09's source guard and identity check (as 11); stop if either fails.
          - Randomised model built as 11's step 10; stop unless the signed-map mean Pearson and
            n_undefined_pearson for the 53 ECGs per class equal step 10 of signed_ig_randomisation.csv exactly.
          - Stop unless every true positive's window equals the recomputed argmax window, and 10's per-ECG
            file has the same ecg_id/window_start order with trained signed-IG and amplitude shares equal to
            those recomputed here exactly.
          - Stops if any output file already exists.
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


# 09, 10 and 11 imported without running their main code; none is edited.
a09 = _load("run2_cnn_attribution", "09_run2_cnn_attribution.py")
a10 = _load("attribution_amplitude_check", "10_attribution_amplitude_check.py")
a11 = _load("signed_ig_randomisation", "11_signed_ig_randomisation.py")
cnn, run1 = a09.cnn, a09.run1

SCRIPT = "scripts/12_randomised_excess.py"
OUT = cfg.ATTR_CHECK_OUTPUT_DIR
ATTR = cfg.ATTR_OUTPUT_DIR
N_BOOT = cfg.ATTR_CHECK_N_BOOT
W = cfg.WINDOW_SAMPLES
K = len(cfg.OUTCOMES)
LEADS, SHARE_COLS = a10.LEADS, a10.SHARE_COLS
SIGNED_CSV = OUT / "signed_ig_randomisation.csv"
PER_ECG_10 = OUT / "per_ecg_amplitude_and_signed_ig_shares.csv"
RESULTS_TXT = OUT / "randomised_excess_results.txt"
EXCESS_CSV = OUT / "randomised_excess.csv"
DIFF_CSV = OUT / "randomised_excess_difference.csv"
PER_ECG_CSV = OUT / "per_ecg_randomised_signed_ig_shares.csv"
OUTPUTS = [RESULTS_TXT, EXCESS_CSV, DIFF_CSV, PER_ECG_CSV] + [p.with_suffix(".txt") for p in (EXCESS_CSV, DIFF_CSV, PER_ECG_CSV)]

if OUT in (cfg.ATTR_OUTPUT_DIR, cfg.CNN2_OUTPUT_DIR):
    raise SystemExit("Output folder must differ from the attribution and CNN folders")


class ExcessError(Exception):
    pass


def fail(msg):
    raise ExcessError(msg)


def settings_lines():
    return [
        f"Model             : {cfg.repo_path(cfg.CNN2_MODEL_PT)} (frozen; 09 source guard)",
        f"Randomised model  : deep copy of the trained model; for each layer of {cfg.ATTR_RANDOMISATION_LAYERS} in order, "
        f"torch.manual_seed({cfg.SEED}) then reset_parameters() (= step 10 of the cascade in 09 and 11)",
        f"ECGs              : every fold {cfg.ATTR_FOLD} true positive per class (tp = 1 in attr_integrated_gradients_<class>.npz), "
        "on 09's explained window (argmax per-window sigmoid)",
        f"IG                : 09 Explainer.integrated_gradients, baseline zeros, {cfg.IG_STEPS} intervals, trapezoid rule, chunks "
        f"of {cfg.IG_CHUNK_POINTS} points, batches of {cfg.ATTR_BATCH_WINDOWS} windows; target = class logit",
        "Signed shares     : |sum over time of signed IG| per lead / sum over leads (10 shares_signed); zero total -> NaN",
        f"Trained / amp     : trained signed-IG shares and amplitude shares from {PER_ECG_10.name} (10), checked against "
        "values recomputed here",
        "Randomised excess : mean randomised share - mean amplitude share over the ECGs with defined randomised shares",
        "Difference        : per ECG (trained share - amp share) - (randomised share - amp share), averaged over ECGs with "
        "both share vectors defined; mean_trained_excess and mean_randomised_excess are over the same ECGs",
        f"Bootstrap         : {N_BOOT} patient-level resamples per class (10 patient_boot: true-positive patients, unique "
        f"{cfg.PATIENT_COLUMN} ascending, drawn with replacement, as many draws as patients, all of each drawn patient's "
        f"true positives included); one numpy default_rng({cfg.SEED}), classes in order {cfg.OUTCOMES}; 95% interval = "
        "2.5th and 97.5th percentiles; within a resample, ECGs with an undefined share vector are dropped",
        f"Torch threads     : {cfg.CNN2_TORCH_THREADS}",
    ]


def write_csv(df, path, what, checks):
    df.to_csv(path, index=False)
    lines = [path.name, f"Written: {datetime.datetime.now():%Y-%m-%d %H:%M:%S} by {SCRIPT}", "", "WHAT IT IS", what,
             "", "ROWS AND COLUMNS", f"Rows: {len(df)}", f"Columns: {', '.join(df.columns)}",
             "", "CHECKS"] + checks + ["", "SETTINGS"] + settings_lines()
    path.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_text(df):
    return df.to_string(index=False, float_format=lambda x: repr(float(x)), na_rep="")


def main():
    started = datetime.datetime.now()
    t_start = time.perf_counter()
    print(f"Randomised excess: started {started:%Y-%m-%d %H:%M:%S}", flush=True)
    existing = [p.name for p in OUTPUTS if p.exists()]
    if existing:
        fail(f"Output files already exist in {OUT}: {existing}. Not re-running.")
    ex_csv = ATTR / "examples.csv"
    for p in [cfg.CNN2_MODEL_PT, a09.FOLD10_PRED_CSV, ex_csv, SIGNED_CSV, PER_ECG_10] + \
             [ATTR / f"attr_integrated_gradients_{c}.npz" for c in cfg.OUTCOMES]:
        if not p.exists():
            fail(f"Missing input: {p}")
    torch.set_num_threads(cfg.CNN2_TORCH_THREADS)
    checks = []

    # 1. Model with 09's source guard (as 11).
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

    # Identity check (as 09 and 11).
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
    pos = {int(e): i for i, e in enumerate(test[cfg.ID_COLUMN])}

    # 2. Fully randomised model (11's cascade, all steps) and check against 11's step 10.
    rmodel = copy.deepcopy(model)
    for layer in cfg.ATTR_RANDOMISATION_LAYERS:
        torch.manual_seed(cfg.SEED)
        a09.get_module(rmodel, layer).reset_parameters()
    for p in rmodel.parameters():
        p.requires_grad_(False)
    ex_r = a09.Explainer(rmodel)

    t0 = time.perf_counter()
    ex = pd.read_csv(ex_csv, float_precision="round_trip")
    sg = pd.read_csv(SIGNED_CSV, float_precision="round_trip")
    last = len(cfg.ATTR_RANDOMISATION_LAYERS)
    sg = sg[sg["step"] == last].set_index("class")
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
                fail(f"{c}: ecg_id {eid} window_start differs")
            if int(z["tp"][j]) != 1 or Y[i, k] != 1:
                fail(f"{c}: ecg_id {eid} is not a true positive")
            rows.append(i)
            st.append(s)
            ref.append(z["maps"][j])
        Xw = np.stack([X[i, :, s:s + W] for i, s in zip(rows, st)]).astype(np.float32)
        new = a11.ig_batched(ex_r, Xw, k)
        pr = np.array([a09.pearson(a, b) for a, b in zip(new, np.stack(ref))])
        mine, nund = a11.nanmean(pr), int(np.isnan(pr).sum())
        theirs = sg.loc[c]
        line = (f"Step-2 check {c}: signed-map mean Pearson {mine!r} (n_undefined {nund}) vs signed_ig_randomisation.csv "
                f"step {last} ({theirs['layer_randomised']}) {float(theirs['mean_pearson_signed_map'])!r} "
                f"(n_undefined {int(theirs['n_undefined_pearson'])})")
        checks.append(line)
        print(line, flush=True)
        if not (mine == float(theirs["mean_pearson_signed_map"]) and nund == int(theirs["n_undefined_pearson"])
                and int(theirs["n"]) == len(pr)):
            fail(f"Step-2 check failed for {c}: {line}")
    checks.append(f"Step-2 check passed: for every class the signed-map mean Pearson and n_undefined_pearson over the "
                  f"{cfg.ATTR_N_EXAMPLES + cfg.ATTR_N_RANDOMISATION} ECGs equal step {last} of signed_ig_randomisation.csv "
                  f"exactly ({time.perf_counter() - t0:.1f} s)")
    print(checks[-1], flush=True)

    # 3-4. Every true positive: randomised signed IG, shares, excess, difference, bootstrap.
    pe = pd.read_csv(PER_ECG_10, float_precision="round_trip")
    rng = np.random.default_rng(cfg.SEED)
    exc_rows, diff_rows, per_rows = [], [], []
    for k, c in enumerate(cfg.OUTCOMES):
        t1 = time.perf_counter()
        z = np.load(ATTR / f"attr_integrated_gradients_{c}.npz")
        keep = z["tp"] == 1
        ids, st, tmaps = z["ecg_id"][keep], z["window_start"][keep], z["maps"][keep]
        if not all(int(e) in pos for e in ids):
            fail(f"{c}: npz ecg_id not in fold {cfg.ATTR_FOLD}")
        rows = np.array([pos[int(e)] for e in ids])
        if not all(starts[best_w[r, k]] == s for r, s in zip(rows, st)) or not (Y[rows, k] == 1).all():
            fail(f"{c}: a true-positive window differs from the recomputed argmax window, or label is not 1")
        n = len(ids)
        Xw = np.stack([X[r, :, s:s + W] for r, s in zip(rows, st)]).astype(np.float32)

        p_amp = pe[(pe["class"] == c) & (pe["kind"] == "amplitude")]
        p_sig = pe[(pe["class"] == c) & (pe["kind"] == "integrated_gradients_signed")]
        for nm, p in (("amplitude", p_amp), ("integrated_gradients_signed", p_sig)):
            if (len(p) != n or not np.array_equal(p[cfg.ID_COLUMN].to_numpy(), ids)
                    or not np.array_equal(p["window_start"].to_numpy(), st)):
                fail(f"{c}: {PER_ECG_10.name} ({nm}) ecg_id/window_start differ from the npz true positives")
        amp, T = p_amp[SHARE_COLS].to_numpy(), p_sig[SHARE_COLS].to_numpy()
        if not np.array_equal(a10.shares_abs(Xw.astype(np.float64)), amp):
            fail(f"{c}: recomputed amplitude shares differ from {PER_ECG_10.name}")
        if not np.array_equal(a10.shares_signed(tmaps), T, equal_nan=True):
            fail(f"{c}: recomputed trained signed-IG shares differ from {PER_ECG_10.name}")

        rmaps = a11.ig_batched(ex_r, Xw, k)
        R = a10.shares_signed(rmaps)
        per_rows.append(pd.concat([pd.DataFrame({cfg.ID_COLUMN: ids, "class": c, "window_start": st}),
                                   pd.DataFrame(R, columns=SHARE_COLS)], axis=1))

        ok_r = ~np.isnan(R).any(axis=1)
        ok_t = ~np.isnan(T).any(axis=1)
        mr, ma = R[ok_r].mean(axis=0), amp[ok_r].mean(axis=0)
        for j, l in enumerate(LEADS):
            exc_rows.append({"class": c, "lead": l, "n": int(ok_r.sum()), "n_undefined": int((~ok_r).sum()),
                             "mean_randomised_share": mr[j], "mean_amp_share": ma[j], "randomised_excess": mr[j] - ma[j]})

        te, re_ = T - amp, R - amp
        d = te - re_  # NaN rows where either share vector is undefined
        ok = ok_t & ok_r
        md, mte, mre = d[ok].mean(axis=0), te[ok].mean(axis=0), re_[ok].mean(axis=0)
        pids = test[cfg.PATIENT_COLUMN].to_numpy()[rows]
        boot = a10.patient_boot(rng, pids, N_BOOT)
        bd = np.empty((N_BOOT, 12))
        for b in range(N_BOOT):
            x = d[boot[b]]
            bd[b] = x[~np.isnan(x).any(axis=1)].mean(axis=0)
        lo, hi = np.percentile(bd, [2.5, 97.5], axis=0)
        n_pat = len(np.unique(pids))
        for j, l in enumerate(LEADS):
            diff_rows.append({"class": c, "lead": l, "n": int(ok.sum()), "n_patients": n_pat,
                              "mean_trained_excess": mte[j], "mean_randomised_excess": mre[j], "difference": md[j],
                              "ci_low": lo[j], "ci_high": hi[j], "n_boot": N_BOOT})
        checks.append(f"{c}: {n} true positives ({n_pat} patients); windows equal the recomputed argmax; {PER_ECG_10.name} "
                      f"ecg_id/window_start order, amplitude shares and trained signed-IG shares equal values recomputed here; "
                      f"undefined shares: randomised {int((~ok_r).sum())}, trained {int((~ok_t).sum())}")
        print(f"{checks[-1]} ({time.perf_counter() - t1:.1f} s)", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    exc_df, diff_df = pd.DataFrame(exc_rows), pd.DataFrame(diff_rows)
    per_df = pd.concat(per_rows, ignore_index=True)
    write_csv(exc_df, EXCESS_CSV,
              f"Per class and lead, fold {cfg.ATTR_FOLD} true positives: randomised_excess = mean signed-IG share under the fully "
              "randomised model - mean amplitude share, over ECGs with defined randomised shares (n; n_undefined dropped).",
              checks)
    write_csv(diff_df, DIFF_CSV,
              "Per class and lead: difference = mean over ECGs of (trained excess - randomised excess), trained excess = "
              "trained signed-IG share - amplitude share (10), randomised excess = randomised signed-IG share - amplitude "
              "share; ECGs with both share vectors defined (n, from n_patients patients). mean_trained_excess and "
              f"mean_randomised_excess over the same ECGs. 95% percentile interval from {N_BOOT} patient-level bootstrap "
              "resamples.", checks)
    write_csv(per_df, PER_ECG_CSV,
              f"Per fold {cfg.ATTR_FOLD} true positive and class: signed-IG lead shares under the fully randomised model, "
              "with ecg_id and window_start. Kept local.", checks)

    total = time.perf_counter() - t_start
    lines = ["Run 2, Model 3: signed-IG amplitude excess under the fully randomised model",
             f"Date run: {started:%Y-%m-%d %H:%M:%S}",
             f"Script: {SCRIPT} (Python {platform.python_version()}, torch {torch.__version__}, threads "
             f"{torch.get_num_threads()}, numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__})",
             "", "SETTINGS"] + settings_lines() + ["", "CHECKS"] + checks + \
            ["", "RANDOMISED EXCESS", table_text(exc_df), "", "DIFFERENCE (trained excess - randomised excess)",
             table_text(diff_df), "", f"Run time: {total:.1f} s ({total / 60:.1f} min)"]
    RESULTS_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[5:]), flush=True)


if __name__ == "__main__":
    try:
        with cnn.KeepAwake():
            main()
    except (ExcessError, cnn.Cnn2Error, run1.CnnError, a09.AttrError, a11.SignedError, a10.CheckError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
