"""GEE discordance models and the three sensitivity analyses for the LVH agreement study.

Purpose : fits the two GEE discordance models of rule E13 (one among the cardiologist-positive ECGs,
          outcome 'the source missed it', one among the cardiologist-negative ECGs, outcome 'the
          source called it falsely'), each with source, sex, source x sex and age band, binomial with
          a logit link and an exchangeable working correlation clustered by patient. Then it repeats
          the agreement measures under the three sensitivity analyses of rule F: a stricter
          cardiologist label, one ECG per patient, and 12SL with its two 'may be normal variant'
          statements counted as LVH. Nothing is refitted and no threshold is changed.
Inputs  : results/lvh/lvh_cohort.csv, results/lvh/resamples_lvh_fold10.npz, and each model's
          fold10_predictions.csv and thresholds.csv.
Outputs : results/lvh/: lvh_gee_missed.csv, lvh_gee_false_call.csv, lvh_sensitivity.csv,
          lvh_label_counts.csv, lvh_one_per_patient.csv (per-ECG) and a .txt note for each.
          Stops if any of these already exists.
Usage   : .venv\\Scripts\\python.exe scripts\\19_lvh_gee_sensitivity.py [--no-keep-awake]
Rules   : every setting comes from config.py section 21. The sensitivity analyses reuse the saved
          resamples, the same frozen models and the same fold 9 thresholds; no model is refitted.
          Each GEE row is one ECG under one source, so a patient contributes several correlated rows;
          that is what the exchangeable working correlation clustered by patient_id accounts for.
          Fold 10 tables are written once: the run stops before reading anything if any output
          above exists (as 13, 14, 22, 24 and 25 do).
"""
import argparse
import datetime
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.generalized_estimating_equations import GEE

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg


def _load(name, alias):
    spec = importlib.util.spec_from_file_location(alias, Path(__file__).with_name(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


boot = _load("13_bootstrap.py", "boot13")            # KeepAwake, patient_layout, resample_rows, interval
agree = _load("18_lvh_agreement.py", "agree18")      # the call, indicator and measure machinery

SCRIPT = "scripts/19_lvh_gee_sensitivity.py"
OUT = cfg.LVH_OUTPUT_DIR
LABEL = cfg.LVH_LABEL_COLUMN
SOURCES = list(cfg.LVH_SOURCES)
WOMEN, MEN = cfg.LVH_SEX_GAP
BANDS = list(cfg.LVH_AGE_BANDS)
# Every fold 10 output of this script. If any exists the run stops before reading anything, as in
# 13, 14, 22, 24 and 25: the fold 10 tables are written once and never silently replaced.
TARGETS = (["lvh_label_counts.csv"] + [f"lvh_gee_{which}.csv" for which, _ in cfg.LVH_GEE_MODELS]
           + ["lvh_sensitivity.csv", "lvh_one_per_patient.csv"])


class LvhGeeError(Exception):
    pass


def fail(msg):
    raise LvhGeeError(f"{SCRIPT}: {msg}")


def rel(p):
    return str(Path(p).resolve().relative_to(cfg.ROOT)).replace("\\", "/")


# ---------------------------------------------------------------- step 1: inputs
def load_inputs():
    # 18's loader is reused unchanged, so the calls, thresholds and evaluation rows are identical.
    d, probs, lines = agree.load_inputs()
    if not cfg.LVH_RESAMPLES.exists():
        fail(f"missing {rel(cfg.LVH_RESAMPLES)}; run 18_lvh_agreement.py first")
    with np.load(cfg.LVH_RESAMPLES) as z:
        draws, pid, psex = z["draws"], z["patient_id"], z["sex"]
        seed, fold = int(z["seed"]), int(z["fold"])
    layout = boot.patient_layout(d)
    if seed != cfg.LVH_BOOT_SEED or fold != cfg.TEST_FOLD or draws.shape != (cfg.LVH_BOOT_N, len(pid)):
        fail(f"{rel(cfg.LVH_RESAMPLES)}: seed {seed}, fold {fold}, shape {draws.shape}; "
             f"expected {cfg.LVH_BOOT_SEED}, {cfg.TEST_FOLD}, ({cfg.LVH_BOOT_N}, {len(layout[0])})")
    if not (np.array_equal(pid, layout[0]) and np.array_equal(psex, layout[1])):
        fail(f"{rel(cfg.LVH_RESAMPLES)}: the stored patient list differs from the evaluation set")
    lines.append(f"  resamples {rel(cfg.LVH_RESAMPLES)}: seed {seed}, fold {fold}, "
                 f"{draws.shape[0]} x {draws.shape[1]}; patient list matches (OK)")
    return d, probs, draws, layout, lines


# ---------------------------------------------------------------- step 2: GEE (rule E13)
def long_frame(d):
    # One row per ECG per source: the discordance models compare sources within the same ECGs, so the
    # source is a within-ECG factor and every row of a patient is correlated.
    parts = []
    for s in SOURCES:
        parts.append(pd.DataFrame({
            cfg.PATIENT_COLUMN: d[cfg.PATIENT_COLUMN].to_numpy(),
            cfg.SEX_COLUMN: d[cfg.SEX_COLUMN].to_numpy(),
            "age_band": d["age_band"].to_numpy(),
            "source": s,
            "card": d[LABEL].to_numpy(),
            "call": d[f"call_{s}"].to_numpy()}))
    long = pd.concat(parts, ignore_index=True)
    long["age_band"] = pd.Categorical(long["age_band"], BANDS, ordered=True)
    return long


def fit_gee(long, which, log):
    # 'missed': among cardiologist-positive ECGs, 1 when the source called it negative.
    # 'false_call': among cardiologist-negative ECGs, 1 when the source called it positive.
    sub = long[long["card"] == (1 if which == "missed" else 0)].copy()
    sub["outcome"] = (1 - sub["call"]) if which == "missed" else sub["call"]
    sub = sub.sort_values(cfg.PATIENT_COLUMN).reset_index(drop=True)
    formula = cfg.LVH_GEE_FORMULA.format(source_ref=cfg.LVH_GEE_SOURCE_REFERENCE,
                                         sex_ref=cfg.LVH_GEE_SEX_REFERENCE,
                                         band_ref=cfg.LVH_GEE_BAND_REFERENCE)
    # An age band with no variation in the outcome would make its coefficient unidentified; report the
    # band counts so the table can be read, and drop empty bands from the factor levels.
    present = [b for b in BANDS if (sub["age_band"] == b).any()]
    sub["age_band"] = pd.Categorical(sub["age_band"].astype(str), present, ordered=True)
    t0 = time.perf_counter()
    model = GEE.from_formula(formula, groups=cfg.PATIENT_COLUMN, data=sub,
                             family=Binomial(), cov_struct=Exchangeable())
    res = model.fit()
    secs = time.perf_counter() - t0
    ci = res.conf_int()
    out = pd.DataFrame({
        "term": res.params.index, "coefficient_log_odds": res.params.to_numpy(),
        "std_error": res.bse.to_numpy(), "z": res.tvalues.to_numpy(),
        "p_value": res.pvalues.to_numpy(),
        "ci_low_log_odds": ci[0].to_numpy(), "ci_high_log_odds": ci[1].to_numpy(),
        "odds_ratio": np.exp(res.params.to_numpy()),
        "or_ci_low": np.exp(ci[0].to_numpy()), "or_ci_high": np.exp(ci[1].to_numpy())})
    alpha = getattr(res.cov_struct, "dep_params", np.nan)
    log.append(f"  {which}: {len(sub)} rows ({sub[cfg.PATIENT_COLUMN].nunique()} patients, "
               f"{len(SOURCES)} sources x {len(sub) // len(SOURCES)} ECGs), outcome rate "
               f"{sub['outcome'].mean():.4f}, exchangeable alpha "
               f"{float(alpha) if np.ndim(alpha) == 0 else alpha!r}, "
               f"converged {res.converged if hasattr(res, 'converged') else 'n/a'}, {secs:.1f} s")
    extra = [f"Rows: one per ECG per source, restricted to the "
             f"{'cardiologist-positive' if which == 'missed' else 'cardiologist-negative'} ECGs.",
             f"ECGs: {len(sub) // len(SOURCES)}; patients (clusters): "
             f"{sub[cfg.PATIENT_COLUMN].nunique()}; rows: {len(sub)}.",
             f"Outcome rate: {sub['outcome'].mean():.6f}.",
             f"Formula: {formula}",
             f"Exchangeable working correlation alpha: "
             f"{float(alpha) if np.ndim(alpha) == 0 else alpha!r}.",
             f"Age bands present: {present}."]
    return out, extra


# ---------------------------------------------------------------- step 3: sensitivity (rule F)
def measure_rows(d, rows_mask, calls, label, draws, layout, scenario, note, n_src_names):
    # The rule E10 measures for one scenario, overall and within each sex, with intervals from the
    # saved resamples. rows_mask selects the ECGs of the scenario; calls and label may be relabelled.
    pid, psex, sexes, blocks, order, starts, counts = layout
    sub = d[rows_mask].reset_index(drop=True)
    # Layout over the same patient ordering, so the saved patient draws apply unchanged. Every
    # scenario keeps all of the patients, so the stored draw indices still point at the same patients.
    pid_s = boot.patient_layout(sub)[0]
    if not np.array_equal(pid_s, pid):
        fail(f"scenario {scenario!r} changes the patient list "
             f"({len(pid_s)} patients against {len(pid)}), so the saved resamples do not apply")
    _, _, _, _, order_s, starts_s, counts_s = boot.patient_layout(sub)
    y = label[rows_mask]
    C = np.column_stack([calls[s][rows_mask] for s in n_src_names])
    yy = y[:, None]
    cells = {"TP": C * yy, "FP": C * (1 - yy), "TN": (1 - C) * (1 - yy), "FN": (1 - C) * yy}
    ind = np.concatenate([cells[k] for k in agree.COUNTS], axis=1).astype(float)
    cols = [np.ones(len(sub))] + [(sub[cfg.SEX_COLUMN].to_numpy() == s).astype(float)
                                  for s in (WOMEN, MEN)]
    M = np.column_stack(cols)
    names = [("overall", "all")] + [("sex", cfg.SEX_CODING[s]) for s in (WOMEN, MEN)]
    full = agree.measures_from_counts(agree.counts_of(M, ind, len(n_src_names)))
    store = {m: np.empty((cfg.LVH_BOOT_N, M.shape[1], len(n_src_names)))
             for m in cfg.LVH_MEASURES}
    for b in range(cfg.LVH_BOOT_N):
        r = boot.resample_rows(draws[b], order_s, starts_s, counts_s)
        mm = agree.measures_from_counts(agree.counts_of(M, ind, len(n_src_names), r))
        for m in cfg.LVH_MEASURES:
            store[m][b] = mm[m]
    rows = []
    for j, (kind, stratum) in enumerate(names):
        sel = (sub.index if kind == "overall"
               else sub.index[sub[cfg.SEX_COLUMN] == agree.SEX_CODE[stratum]])
        for i, source in enumerate(n_src_names):
            for m in cfg.LVH_MEASURES:
                lo, hi, n_skip, flag = boot.interval(store[m][:, j, i])
                rows.append({"scenario": scenario, "scenario_note": note,
                             "stratum_kind": kind, "stratum": stratum, "source": source,
                             "n_ecgs": len(sel),
                             "n_patients": int(sub.loc[sel, cfg.PATIENT_COLUMN].nunique()),
                             "cardiologist_positives": int(y[sub.index.isin(sel)].sum()),
                             "measure": m, "estimate": float(full[m][j, i]),
                             "ci_low": lo, "ci_high": hi, "n_skipped": n_skip,
                             "flag_unreliable": flag})
    # The sex gap in the two discordance proportions, for comparison with the primary table.
    jw, jm = 1, 2
    for i, source in enumerate(n_src_names):
        for m in cfg.LVH_DISCORDANCE_MEASURES:
            lo, hi, n_skip, flag = boot.interval(store[m][:, jw, i] - store[m][:, jm, i])
            rows.append({"scenario": scenario, "scenario_note": note, "stratum_kind": "sex gap",
                         "stratum": f"{cfg.SEX_CODING[WOMEN]} minus {cfg.SEX_CODING[MEN]}",
                         "source": source, "n_ecgs": len(sub),
                         "n_patients": int(sub[cfg.PATIENT_COLUMN].nunique()),
                         "cardiologist_positives": int(y.sum()), "measure": m,
                         "estimate": float(full[m][jw, i] - full[m][jm, i]),
                         "ci_low": lo, "ci_high": hi, "n_skipped": n_skip,
                         "flag_unreliable": flag})
    return rows


def sensitivity(d, draws, layout, log):
    all_rows = np.ones(len(d), bool)
    calls = {s: d[f"call_{s}"].to_numpy() for s in SOURCES}
    out = []

    # Primary scenario, repeated here so every sensitivity row has its own comparison in one table.
    out += measure_rows(d, all_rows, calls, d[LABEL].to_numpy(), draws, layout,
                        "primary",
                        f"cardiologist LVH at likelihood >= {cfg.LVH_LABEL_MIN_LIKELIHOOD}; "
                        f"12SL positive = {'|'.join(cfg.LVH_12SL_POSITIVE)}; all evaluation ECGs",
                        SOURCES)
    log.append("  primary scenario recomputed for comparison")

    # Rule F14: a stricter cardiologist label, same models and thresholds.
    for cut in cfg.LVH_LABEL_SENSITIVITY_CUTS:
        col = f"{LABEL}_{cut}"
        if col not in d.columns:
            fail(f"missing column {col} in {rel(cfg.LVH_COHORT_CSV)}")
        out += measure_rows(d, all_rows, calls, d[col].to_numpy(), draws, layout,
                            f"cardiologist label >= {cut}",
                            f"cardiologist LVH at likelihood >= {cut} "
                            f"({int(d[col].sum())} positive of {len(d)}); "
                            "models and thresholds unchanged", SOURCES)
        log.append(f"  label >= {cut}: {int(d[col].sum())} positive of {len(d)}")

    # Rule F15: one ECG per patient, drawn with a single default_rng(LVH_ONE_PER_PATIENT_SEED);
    # patients are taken in ascending patient_id and one of each patient's ECGs is drawn uniformly.
    rng = np.random.default_rng(cfg.LVH_ONE_PER_PATIENT_SEED)
    chosen = []
    for p in sorted(d[cfg.PATIENT_COLUMN].unique()):
        idx = d.index[d[cfg.PATIENT_COLUMN] == p].to_numpy()
        chosen.append(int(idx[rng.integers(0, len(idx))]))
    mask = np.zeros(len(d), bool)
    mask[np.array(sorted(chosen))] = True
    out += measure_rows(d, mask, calls, d[LABEL].to_numpy(), draws, layout,
                        "one ECG per patient",
                        f"one ECG per patient, drawn with numpy default_rng("
                        f"{cfg.LVH_ONE_PER_PATIENT_SEED}); patients in ascending "
                        f"{cfg.PATIENT_COLUMN}, one of each patient's ECGs drawn uniformly "
                        f"({int(mask.sum())} ECGs of {len(d)})", SOURCES)
    log.append(f"  one ECG per patient: {int(mask.sum())} ECGs kept of {len(d)} "
               f"({d[cfg.PATIENT_COLUMN].nunique()} patients)")
    one_per = d.loc[mask, [cfg.ID_COLUMN, cfg.PATIENT_COLUMN]].copy()

    # Rule F16: 12SL with QRSV and LVH3 counted as LVH. Only the 12SL column changes.
    wide = dict(calls)
    wide[cfg.LVH_12SL_SOURCE] = d[f"call_{cfg.LVH_12SL_SOURCE}_wide"].to_numpy()
    out += measure_rows(d, all_rows, wide, d[LABEL].to_numpy(), draws, layout,
                        "12SL wide rule",
                        f"12SL positive = {'|'.join(cfg.LVH_12SL_SENSITIVITY_POSITIVE)}, so "
                        f"{' and '.join(cfg.LVH_12SL_NOT_LVH)} count as LVH "
                        f"({int(wide[cfg.LVH_12SL_SOURCE].sum())} positive of {len(d)}); "
                        "the other sources are unchanged", SOURCES)
    log.append(f"  12SL wide rule: {int(wide[cfg.LVH_12SL_SOURCE].sum())} positive of {len(d)}")
    return pd.DataFrame(out), one_per


# ---------------------------------------------------------------- step 4: label counts
def label_counts(d):
    # Rule H21 and Pauleen's request of 2026-11-24: the cardiologist LVH positives in the fold 10
    # evaluation set, by sex and by age band, at each likelihood cut.
    rows = []
    cuts = [cfg.LVH_LABEL_MIN_LIKELIHOOD] + list(cfg.LVH_LABEL_SENSITIVITY_CUTS)
    groups = [("overall", "all", np.ones(len(d), bool))]
    groups += [("sex", cfg.SEX_CODING[s], (d[cfg.SEX_COLUMN].to_numpy() == s)) for s in (WOMEN, MEN)]
    groups += [("age_band", b, (d["age_band"].to_numpy() == b)) for b in BANDS]
    for kind, stratum, mask in groups:
        row = {"stratum_kind": kind, "stratum": stratum, "n_ecgs": int(mask.sum()),
               "n_patients": int(d.loc[mask, cfg.PATIENT_COLUMN].nunique())}
        for cut in cuts:
            col = LABEL if cut == cfg.LVH_LABEL_MIN_LIKELIHOOD else f"{LABEL}_{cut}"
            row[f"lvh_positive_ge_{cut}"] = int(d.loc[mask, col].sum())
            row[f"prevalence_ge_{cut}"] = (float(d.loc[mask, col].mean())
                                           if mask.any() else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- notes
def settings_lines():
    return ["Settings (config.py section 21)",
            f"  sources                = {SOURCES}",
            f"  GEE family / link      = {cfg.LVH_GEE_FAMILY} / {cfg.LVH_GEE_LINK}",
            f"  GEE correlation        = {cfg.LVH_GEE_CORRELATION}, clustered by {cfg.LVH_GEE_CLUSTER}",
            f"  GEE references         = source {cfg.LVH_GEE_SOURCE_REFERENCE!r}, "
            f"sex {cfg.LVH_GEE_SEX_REFERENCE} ({cfg.SEX_CODING[cfg.LVH_GEE_SEX_REFERENCE]}), "
            f"age band {cfg.LVH_GEE_BAND_REFERENCE!r}",
            f"  label cuts             = {cfg.LVH_LABEL_MIN_LIKELIHOOD} (primary), "
            f"{cfg.LVH_LABEL_SENSITIVITY_CUTS} (sensitivity)",
            f"  12SL wide rule         = {cfg.LVH_12SL_SENSITIVITY_POSITIVE}",
            f"  one ECG per patient    = numpy default_rng({cfg.LVH_ONE_PER_PATIENT_SEED}), "
            f"patients in ascending {cfg.PATIENT_COLUMN}, one ECG drawn uniformly per patient",
            f"  LVH_BOOT_N             = {cfg.LVH_BOOT_N}, seed {cfg.LVH_BOOT_SEED}, "
            f"CI {cfg.LVH_BOOT_CI}, skip flag {cfg.LVH_BOOT_SKIP_FLAG}",
            "  No model is refitted and no threshold is changed in this script.",
            f"  statsmodels {sm.__version__} (pinned in requirements.txt)"]


def write_csv(df, path, what, extra=()):
    df.to_csv(path, index=False)
    lines = [path.name, "", what, "",
             f"Rows: {len(df)} (excluding the header). Columns: {len(df.columns)}.",
             "Columns: " + ", ".join(df.columns), ""] + list(extra) + [""] + settings_lines()
    path.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def check_targets(folder=OUT):
    # Step 0: stop if any fold 10 output already exists (same check and message as 13, 14, 24, 25).
    for t in TARGETS:
        if (folder / t).exists():
            fail(f"{cfg.repo_path(folder / t)} already exists; not overwritten")


def main():
    started = datetime.datetime.now()
    check_targets()
    OUT.mkdir(parents=True, exist_ok=True)
    log = [SCRIPT, f"Started {started:%Y-%m-%d %H:%M:%S}", ""]
    d, probs, draws, layout, l1 = load_inputs()
    log += l1

    counts = label_counts(d)
    write_csv(counts, OUT / "lvh_label_counts.csv",
              f"Cardiologist LVH positives in the fold {cfg.TEST_FOLD} evaluation set, overall and by "
              "sex and age band, at each likelihood cut. Aggregate counts only.")
    log += ["", "Step 2: cardiologist LVH positives by sex and age band written to "
            "lvh_label_counts.csv"]

    log += ["", "Step 3: GEE discordance models (rule E13)"]
    for which, description in cfg.LVH_GEE_MODELS:
        table, extra = fit_gee(long_frame(d), which, log)
        write_csv(table, OUT / f"lvh_gee_{which}.csv",
                  f"GEE discordance model, {description}. Binomial family with a logit link and an "
                  f"exchangeable working correlation clustered by {cfg.LVH_GEE_CLUSTER}. One row per "
                  "model term: the coefficient on the log-odds scale with its robust standard error, "
                  "z, p value and 95 percent interval, and the same interval as an odds ratio. "
                  "Aggregate only.", extra)

    log += ["", "Step 4: sensitivity analyses (rule F), evaluation only"]
    sens, one_per = sensitivity(d, draws, layout, log)
    write_csv(sens, OUT / "lvh_sensitivity.csv",
              "Every sensitivity analysis of rule F beside the primary scenario, on the same frozen "
              "models and the same fold 9 thresholds: the rule E10 measures per source, overall and "
              "within each sex, plus the sex gap in the two discordance proportions. Intervals come "
              "from the same saved patient resamples as the primary tables. Aggregate only.")
    write_csv(one_per, OUT / "lvh_one_per_patient.csv",
              "The one ECG kept per patient in the rule F15 sensitivity analysis. "
              "PER-ECG DATA: never committed.")

    flagged = int(sens["flag_unreliable"].fillna(False).astype(bool).sum())
    log += ["", f"Step 5: wrote 5 tables with notes; {flagged} sensitivity interval(s) flagged above "
            f"LVH_BOOT_SKIP_FLAG = {cfg.LVH_BOOT_SKIP_FLAG}",
            f"Finished {datetime.datetime.now():%Y-%m-%d %H:%M:%S} "
            f"({(datetime.datetime.now() - started).total_seconds():.1f} s)"]
    (OUT / "lvh_gee_sensitivity_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-keep-awake", action="store_true")
    a = ap.parse_args()
    if a.no_keep_awake:
        main()
    else:
        with boot.KeepAwake():
            main()
