#!/usr/bin/env python3
"""Run 2, Model 3: check of the CNN attribution lead shares against signal amplitude (read-only).

Purpose : compares the per-lead attribution shares from 09_run2_cnn_attribution.py with per-lead
          amplitude shares of the same explained windows (|x - baseline|, baseline zeros as in IG), for
          fold 10 true positives. Also repeats the comparison with signed IG (|sum over time of IG| per
          lead). No model is run; nothing in results/run2_cnn_attribution/ is changed.
Inputs  : results/run2_cnn_attribution/attr_<method>_<class>.npz and per_ecg_lead_shares.csv;
          config.CNN2_MODEL_PT (source guard and stored mean/SD only); config.RUN2_COHORT_CSV; 100 Hz
          WFDB records. Settings from scripts/config.py (sections 16 and 17).
Outputs : results/run2_cnn_attribution_checks/, each CSV with a .txt note: amplitude_shares.csv,
          correlations.csv, excess.csv, per_ecg_amplitude_and_signed_ig_shares.csv,
          amplitude_check_results.txt.
Usage   : .venv\\Scripts\\python.exe scripts/10_attribution_amplitude_check.py [--out DIR]
Rules   : - Same source guard as 09 (stored script 08_run2_cnn.py, stored training ecg_ids = folds 1-8).
          - Stop unless every npz ecg_id is in fold 10, window_start and tp equal per_ecg_lead_shares.csv,
            and attribution shares recomputed from the npz equal per_ecg_lead_shares.csv exactly.
          - Stops if amplitude_check_results.txt already exists.
"""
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
from scipy.stats import spearmanr

import config as cfg  # all settings (sections 16 and 17)

N_BOOT = cfg.ATTR_CHECK_N_BOOT
# Optional --out DIR: write the outputs to DIR instead of config.ATTR_CHECK_OUTPUT_DIR.
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else cfg.ATTR_CHECK_OUTPUT_DIR

# Data functions imported from 08_run2_cnn.py without running its main code.
_spec = importlib.util.spec_from_file_location("run2_cnn", Path(__file__).with_name("08_run2_cnn.py"))
cnn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cnn)

SCRIPT = "scripts/10_attribution_amplitude_check.py"
ATTR = cfg.ATTR_OUTPUT_DIR
RESULTS_TXT = OUT / "amplitude_check_results.txt"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]  # PTB-XL lead order
SHARE_COLS = [f"share_{l}" for l in LEADS]
W = cfg.WINDOW_SAMPLES
METHODS = list(cfg.ATTR_METHODS) + ["integrated_gradients_signed"]

if OUT in (cfg.ATTR_OUTPUT_DIR, cfg.CNN2_OUTPUT_DIR):
    raise SystemExit("Output folder must be new")


class CheckError(Exception):
    pass


def fail(msg):
    raise CheckError(msg)


def shares_abs(maps):
    # Same as 09 lead_shares: sum over time of |map| per lead / 12-lead total; all-zero -> NaN.
    s = np.abs(maps.astype(np.float64)).sum(axis=2)
    tot = s.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, s / tot, np.nan)


def shares_signed(maps):
    # |sum over time of signed IG| per lead / sum over leads of that; zero total -> NaN.
    s = np.abs(maps.astype(np.float64).sum(axis=2))
    tot = s.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, s / tot, np.nan)


def patient_groups(pids):
    # Row indices of each patient's ECGs; patients in ascending patient_id order.
    u, inv = np.unique(pids, return_inverse=True)
    return [np.flatnonzero(inv == g) for g in range(len(u))]


def patient_boot(rng, pids, n_boot):
    # Patient-level resamples: draw patients with replacement (as many as there are patients), and
    # include all of each drawn patient's rows. Returns a list of n_boot row-index arrays.
    groups = patient_groups(pids)
    draws = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    return [np.concatenate([groups[g] for g in d]) for d in draws]


def spearman(a, b):
    # Same rule as 09: NaN if either vector has NaN or is constant.
    if np.isnan(a).any() or np.isnan(b).any() or np.all(a == a[0]) or np.all(b == b[0]):
        return np.nan
    return float(spearmanr(a, b).statistic)


def settings_lines():
    return [
        f"Explanations      : {cfg.repo_path(ATTR)} (attr_<method>_<class>.npz, per_ecg_lead_shares.csv); true positives (tp = 1) only",
        f"Signals           : fold {cfg.ATTR_FOLD}, normalised with the mean and SD stored in {cfg.repo_path(cfg.CNN2_MODEL_PT)} (as in 09); "
        f"explained window x[:, start:start+{W}]",
        "Amplitude share   : per ECG, sum over time of |x - 0| per lead / 12-lead total (baseline zeros, as in IG)",
        "Methods           : guided_gradcam_abs and integrated_gradients (|IG|) shares as in 09; integrated_gradients_signed = "
        "|sum over time of signed IG| per lead / sum over leads",
        "Correlations      : Spearman between the 12 class-mean attribution shares and the 12 class-mean amplitude shares; "
        "per ECG Spearman between its 12 attribution and 12 amplitude shares (median, q1, q3); NaN if a vector is constant or has NaN",
        "Excess            : mean attribution share - mean amplitude share over the same ECGs (ECGs with undefined attribution "
        "shares dropped for that method)",
        f"Bootstrap         : {N_BOOT} patient-level resamples per class: the class's true-positive patients (unique "
        f"{cfg.PATIENT_COLUMN}, ascending) drawn with replacement, as many draws as patients, each drawn patient contributing "
        f"all of their true-positive ECGs; one numpy default_rng({cfg.SEED}) for the script, classes in order {cfg.OUTCOMES}; "
        "the same resamples are used for all methods of a class; 95% interval = 2.5th and 97.5th percentiles",
    ]


def write_note(path, what, extra=(), df=None):
    lines = [path.name, f"Written: {datetime.datetime.now():%Y-%m-%d %H:%M:%S} by {SCRIPT}", "", "WHAT IT IS", what]
    if df is not None:
        lines += ["", "ROWS AND COLUMNS", f"Rows: {len(df)}", f"Columns: {', '.join(df.columns)}"]
    lines += list(extra) + ["", "SETTINGS"] + settings_lines()
    path.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(df, path, what, extra=()):
    df.to_csv(path, index=False)
    write_note(path, what, extra, df)


def table_text(df):
    return df.to_string(index=False, float_format=lambda x: repr(float(x)), na_rep="")


def main():
    started = datetime.datetime.now()
    t0 = time.perf_counter()
    print(f"Attribution amplitude check: started {started:%Y-%m-%d %H:%M:%S}", flush=True)
    if RESULTS_TXT.exists():
        fail(f"{RESULTS_TXT} already exists: check has been run. Not re-running.")
    if OUT.exists() and any(OUT.iterdir()):
        fail(f"{OUT} is not empty")
    shares_csv = ATTR / "per_ecg_lead_shares.csv"
    for p in [cfg.CNN2_MODEL_PT, shares_csv] + [ATTR / f"attr_{m}_{c}.npz" for m in cfg.ATTR_METHODS for c in cfg.OUTCOMES]:
        if not p.exists():
            fail(f"Missing input: {p}")
    checks = []

    # Source guard (as 09) and stored normalisation.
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

    test = cnn.fold_frame(df, [cfg.ATTR_FOLD]).reset_index(drop=True)
    X = cnn.read_signals(test, "test")
    cnn.apply_scaler(X, mean, sd)
    pos = {int(e): i for i, e in enumerate(test[cfg.ID_COLUMN])}
    old = pd.read_csv(shares_csv, float_precision="round_trip")

    rng = np.random.default_rng(cfg.SEED)
    per_ecg, amp_rows, corr_rows, exc_rows = [], [], [], []
    for c in cfg.OUTCOMES:
        att, ref = {}, None
        for m in cfg.ATTR_METHODS:
            z = np.load(ATTR / f"attr_{m}_{c}.npz")
            ids, st, tp, maps = z["ecg_id"], z["window_start"], z["tp"], z["maps"]
            if not all(int(e) in pos for e in ids):
                fail(f"{c} {m}: npz ecg_id not in fold {cfg.ATTR_FOLD}")
            o = old[(old["class"] == c) & (old["method"] == m)]
            if (len(o) != len(ids) or not np.array_equal(o[cfg.ID_COLUMN].to_numpy(), ids)
                    or not np.array_equal(o["window_start"].to_numpy(), st) or not np.array_equal(o["tp"].to_numpy(), tp)):
                fail(f"{c} {m}: ecg_id, window_start or tp differ from per_ecg_lead_shares.csv")
            sh = shares_abs(maps)
            if not np.array_equal(sh, o[SHARE_COLS].to_numpy(), equal_nan=True):
                fail(f"{c} {m}: recomputed shares differ from per_ecg_lead_shares.csv "
                     f"(max abs diff {np.nanmax(np.abs(sh - o[SHARE_COLS].to_numpy()))!r})")
            if ref is None:
                ref = (ids, st, tp)
            elif not (np.array_equal(ref[0], ids) and np.array_equal(ref[1], st) and np.array_equal(ref[2], tp)):
                fail(f"{c}: ecg_id, window_start or tp differ between methods")
            keep = tp == 1
            att[m] = sh[keep]
            if m == "integrated_gradients":
                att["integrated_gradients_signed"] = shares_signed(maps[keep])
        ids, st, _ = ref
        keep = ref[2] == 1
        ids, st = ids[keep], st[keep]
        n = len(ids)
        checks.append(f"{c}: npz ecg_ids in fold {cfg.ATTR_FOLD}; ecg_id, window_start, tp and recomputed shares equal "
                      f"per_ecg_lead_shares.csv for both methods; {n} true positives")

        rows = np.array([pos[int(e)] for e in ids])
        win = np.stack([X[r, :, s:s + W] for r, s in zip(rows, st)]).astype(np.float64)
        amp = shares_abs(win)
        if np.isnan(amp).any():
            fail(f"{c}: an explained window is all zero")

        meta = test.iloc[rows][[cfg.ID_COLUMN, cfg.SEX_COLUMN, "age_band"]].reset_index(drop=True)
        for kind, arr in (("amplitude", amp), ("integrated_gradients_signed", att["integrated_gradients_signed"])):
            per_ecg.append(pd.concat([meta, pd.DataFrame({"class": c, "kind": kind, "window_start": st}),
                                      pd.DataFrame(arr, columns=SHARE_COLS)], axis=1))
        for j, l in enumerate(LEADS):
            amp_rows.append({"class": c, "lead": l, "mean_share": amp[:, j].mean(), "sd_share": amp[:, j].std(ddof=1), "n": n})

        boot = patient_boot(rng, test[cfg.PATIENT_COLUMN].to_numpy()[rows], N_BOOT)
        for m in METHODS:
            a = att[m]
            ok = ~np.isnan(a).any(axis=1)
            ma, mp = a[ok].mean(axis=0), amp[ok].mean(axis=0)
            per = np.array([spearman(a[i], amp[i]) for i in range(n)])
            corr_rows.append({"class": c, "method": m, "n": int(ok.sum()), "spearman_mean_shares": spearman(ma, mp),
                              "per_ecg_spearman_median": np.nanmedian(per), "per_ecg_spearman_q1": np.nanpercentile(per, 25),
                              "per_ecg_spearman_q3": np.nanpercentile(per, 75), "per_ecg_n_undefined": int(np.isnan(per).sum())})
            diff = a - amp  # NaN rows where attribution undefined
            bex = np.empty((N_BOOT, 12))
            for b in range(N_BOOT):
                d = diff[boot[b]]
                bex[b] = d[~np.isnan(d).any(axis=1)].mean(axis=0)
            lo, hi = np.percentile(bex, [2.5, 97.5], axis=0)
            for j, l in enumerate(LEADS):
                exc_rows.append({"class": c, "method": m, "lead": l, "n": int(ok.sum()), "mean_attr_share": ma[j],
                                 "mean_amp_share": mp[j], "excess": ma[j] - mp[j], "ci_low": lo[j], "ci_high": hi[j],
                                 "n_boot": N_BOOT})
        print(f"{c}: done ({n} true positives)", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    amp_df, corr_df, exc_df = pd.DataFrame(amp_rows), pd.DataFrame(corr_rows), pd.DataFrame(exc_rows)
    per_df = pd.concat(per_ecg, ignore_index=True)
    write_csv(amp_df, OUT / "amplitude_shares.csv",
              f"Per class and lead: mean and SD over fold {cfg.ATTR_FOLD} true positives of the amplitude share (sum over time "
              "of |x - 0| per lead / 12-lead total, on that class's explained window, normalised signal).", ["", "CHECKS"] + checks)
    write_csv(corr_df, OUT / "correlations.csv",
              "Per class and method: Spearman between the 12 mean attribution shares and the 12 mean amplitude shares "
              "(spearman_mean_shares), and per ECG Spearman between its attribution and amplitude shares (median, q1, q3, "
              "number undefined). n = true positives with defined attribution shares.", ["", "CHECKS"] + checks)
    write_csv(exc_df, OUT / "excess.csv",
              f"Per class, method and lead: excess = mean attribution share - mean amplitude share over the same true positives, "
              f"with 95% percentile interval from {N_BOOT} patient-level bootstrap resamples (patients drawn with "
              f"replacement, all of each drawn patient's true positives included).", ["", "CHECKS"] + checks)
    write_csv(per_df, OUT / "per_ecg_amplitude_and_signed_ig_shares.csv",
              "Per fold 10 true positive and class: amplitude shares and signed-IG shares (kind), with ecg_id, sex (0 = male, "
              "1 = female), age_band and window_start. Kept local.", ["", "CHECKS"] + checks)

    secs = time.perf_counter() - t0
    lines = ["Run 2, Model 3: attribution vs amplitude check", f"Date run: {started:%Y-%m-%d %H:%M:%S}",
             f"Script: {SCRIPT} (Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
             f"scipy {scipy.__version__}, torch {torch.__version__})", "", "SETTINGS"] + settings_lines() + \
            ["", "CHECKS"] + checks + ["", "AMPLITUDE SHARES (true positives)", table_text(amp_df),
             "", "CORRELATIONS", table_text(corr_df), "", "EXCESS", table_text(exc_df), "",
             f"Run time: {secs:.1f} s ({secs / 60:.1f} min)"]
    RESULTS_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[5:]), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (CheckError, cnn.Cnn2Error, cnn.run1.CnnError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
