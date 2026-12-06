"""Agreement of every source with the cardiologists' LVH call on the fold 10 evaluation set.

Purpose : builds the primary LVH tables (rules E10 to E12). For each of the seven sources (four
          guideline criteria, 12SL as exported, and the two learned models) it computes the 2x2 table
          against the cardiologist label, observed agreement, Cohen's kappa, Gwet's AC1 and the false-
          negative and false-positive proportions, overall and within each sex and age band, each with
          a 95 percent patient-level bootstrap interval. It then reports the sex gaps and age-band
          differences in the two discordance proportions, the difference between every pair of
          sources' sex gaps, and the 12SL fired-criterion rates.
Inputs  : results/lvh/lvh_cohort.csv, and each model's fold10_predictions.csv and thresholds.csv.
Outputs : results/lvh/: resamples_lvh_fold10.npz (per-patient draws, never committed),
          lvh_agreement.csv, lvh_agreement_sex.csv, lvh_agreement_age.csv, lvh_gaps.csv,
          lvh_gap_differences.csv, lvh_12sl_components.csv, lvh_12sl_age35.csv, and a .txt note each.
          Stops if any of these already exists.
Usage   : .venv\\Scripts\\python.exe scripts\\18_lvh_agreement.py [--no-keep-awake]
Rules   : every setting comes from config.py section 21. The resamples are drawn once for this
          evaluation set with LVH_BOOT_SEED and saved, by the same patient-level, sex-stratified
          method as 13_bootstrap.py. Every table is built in one pass over those resamples. A measure
          whose denominator is zero in a resample is undefined there: it is skipped, counted, and the
          interval is flagged above LVH_BOOT_SKIP_FLAG. Nothing is refitted; no threshold is set here.
          Fold 10 tables are written once: the run stops before reading anything if any output
          above exists (as 13, 14, 22, 24 and 25 do). Each model's folder is found by its name in
          LVH_MODEL_OUTPUT_DIRS, never by its position in LVH_MODEL_SOURCES.
"""
import argparse
import datetime
import importlib.util
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg


def _load(name, alias):
    spec = importlib.util.spec_from_file_location(alias, Path(__file__).with_name(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# 13_bootstrap.py is loaded by path, as 14_layer2.py l.36-38 does. patient_layout, draw_resamples,
# resample_rows and interval are reused unchanged, so the draws and the percentile intervals follow
# exactly the same method as Layer 1 and Layer 2 (the LVH_BOOT_* values equal the BOOT_* values).
boot = _load("13_bootstrap.py", "boot13")

SCRIPT = "scripts/18_lvh_agreement.py"
OUT = cfg.LVH_OUTPUT_DIR
LABEL = cfg.LVH_LABEL_COLUMN
SOURCES = list(cfg.LVH_SOURCES)
WOMEN, MEN = cfg.LVH_SEX_GAP
BANDS = list(cfg.LVH_AGE_BANDS)
BAND_REF = cfg.LVH_GEE_BAND_REFERENCE
SEX_CODE = {label: code for code, label in cfg.SEX_CODING.items()}
COUNTS = ["TP", "FP", "TN", "FN"]          # fixed order; every measure is derived from these four
AGE35 = f"age >= {cfg.LVH_12SL_AGE_RULE_MIN}"
# Every fold 10 output of this script. If any exists the run stops before reading anything, as in
# 13, 14, 22, 24 and 25: the fold 10 tables are written once and never silently replaced.
TARGETS = [cfg.LVH_RESAMPLES.name, "lvh_agreement.csv", "lvh_agreement_sex.csv",
           "lvh_agreement_age.csv", "lvh_gaps.csv", "lvh_gap_differences.csv",
           "lvh_12sl_components.csv", "lvh_12sl_age35.csv"]


class LvhAgreeError(Exception):
    pass


def fail(msg):
    raise LvhAgreeError(f"{SCRIPT}: {msg}")


def rel(p):
    return str(Path(p).resolve().relative_to(cfg.ROOT)).replace("\\", "/")


# ---------------------------------------------------------------- step 1: inputs
def model_calls(d):
    # Each model's fold 10 probability, turned into a call at its own fold 9 Youden threshold. The
    # threshold is read from the model's own thresholds.csv; no threshold is set in this script.
    lines, probs = [], {}
    for name in cfg.LVH_MODEL_SOURCES:
        # Each model's folder is looked up by its name (config.LVH_MODEL_OUTPUT_DIRS), never by its
        # position in LVH_MODEL_SOURCES, so reordering that list cannot swap two models' results.
        folder = cfg.LVH_MODEL_OUTPUT_DIRS.get(name)
        if folder is None:
            fail(f"model {name!r} in LVH_MODEL_SOURCES has no folder in LVH_MODEL_OUTPUT_DIRS "
                 f"(folders are named for {sorted(cfg.LVH_MODEL_OUTPUT_DIRS)})")
        pred_p, thr_p = folder / "fold10_predictions.csv", folder / "thresholds.csv"
        for p in (pred_p, thr_p):
            if not p.exists():
                fail(f"missing {rel(p)}; run the {name} model to the end first")
        pred = pd.read_csv(pred_p, float_precision="round_trip")
        thr = pd.read_csv(thr_p, float_precision="round_trip")
        if int(thr["fold"].iloc[0]) != cfg.VALIDATION_FOLD:
            fail(f"{rel(thr_p)}: threshold fold is {int(thr['fold'].iloc[0])}, "
                 f"expected {cfg.VALIDATION_FOLD}")
        t = float(thr["threshold"].iloc[0])
        m = d[[cfg.ID_COLUMN]].merge(pred[[cfg.ID_COLUMN, "prob_lvh", LABEL]], on=cfg.ID_COLUMN,
                                     how="left", validate="one_to_one")
        if m["prob_lvh"].isna().any():
            fail(f"{rel(pred_p)} does not cover every fold {cfg.TEST_FOLD} evaluation ECG "
                 f"({int(m['prob_lvh'].isna().sum())} missing)")
        # The label stored beside the predictions must equal the cohort label, or the predictions and
        # the cohort were built from different data and every count below would be wrong.
        if not np.array_equal(m[LABEL].to_numpy(), d[LABEL].to_numpy()):
            fail(f"{rel(pred_p)}: the stored {LABEL} differs from {rel(cfg.LVH_COHORT_CSV)}")
        d[f"call_{name}"] = (m["prob_lvh"].to_numpy() >= t).astype(int)   # 05 l.458 convention
        probs[name] = m["prob_lvh"].to_numpy()
        lines.append(f"  {name}: threshold {t:.6f} from fold {cfg.VALIDATION_FOLD}, "
                     f"{int(d[f'call_{name}'].sum())} of {len(d)} called positive")
    return d, probs, lines


def load_inputs():
    if not cfg.LVH_COHORT_CSV.exists():
        fail(f"missing {rel(cfg.LVH_COHORT_CSV)}; run 15_lvh_cohort.py first")
    d = pd.read_csv(cfg.LVH_COHORT_CSV, float_precision="round_trip")
    d = d[d["eval_fold10"] == 1].reset_index(drop=True)
    if d.empty:
        fail(f"no fold {cfg.TEST_FOLD} evaluation rows in {rel(cfg.LVH_COHORT_CSV)}")
    d, probs, mlines = model_calls(d)
    missing = [s for s in SOURCES if f"call_{s}" not in d.columns]
    if missing:
        fail(f"no call column for sources: {missing}")
    lines = [f"Step 1: fold {cfg.TEST_FOLD} evaluation set: {len(d)} ECGs, "
             f"{d[cfg.PATIENT_COLUMN].nunique()} patients, {int(d[LABEL].sum())} "
             f"cardiologist-positive (prevalence {d[LABEL].mean():.4f})"] + mlines
    return d, probs, lines


# ---------------------------------------------------------------- step 2: resamples
def resamples(d):
    # New draws for this evaluation set: its patients differ from the Layer 2 fold 10 set, so the
    # saved Layer 2 resamples cannot be reused. Same construction as 13_bootstrap.py.
    pid, psex, sexes, blocks, order, starts, counts = boot.patient_layout(d)
    rng = np.random.default_rng(cfg.LVH_BOOT_SEED)
    draws = boot.draw_resamples(rng, blocks, len(pid))
    np.savez_compressed(cfg.LVH_RESAMPLES, draws=draws, patient_id=pid, sex=psex,
                        seed=cfg.LVH_BOOT_SEED, fold=cfg.TEST_FOLD)
    per_sex = ", ".join(f"{cfg.SEX_CODING[s]} {int((psex == s).sum())}" for s in sexes)
    cfg.LVH_RESAMPLES.with_suffix(".txt").write_text("\n".join([
        cfg.LVH_RESAMPLES.name, "",
        f"Patient-level bootstrap draws for the fold {cfg.TEST_FOLD} LVH evaluation set, drawn once "
        f"with numpy default_rng(LVH_BOOT_SEED = {cfg.LVH_BOOT_SEED}) and reused by every table in "
        "18_lvh_agreement.py and 19_lvh_gee_sensitivity.py. Patients are resampled with replacement "
        "within each sex, each sex keeping its own patient count, so sex comparisons follow the "
        "two-sample bootstrap. All ECGs of a drawn patient enter together. "
        "PER-PATIENT DATA: never committed.", "",
        f"Arrays: draws ({draws.shape[0]} x {draws.shape[1]}, int32), patient_id ({len(pid)}), "
        "sex, seed, fold.",
        f"Patients per sex: {per_sex}", "",
        f"LVH_BOOT_N = {cfg.LVH_BOOT_N}, LVH_BOOT_UNIT = {cfg.LVH_BOOT_UNIT}, "
        f"LVH_BOOT_STRATA = {cfg.LVH_BOOT_STRATA}, LVH_BOOT_CI = {cfg.LVH_BOOT_CI}",
    ]) + "\n", encoding="utf-8")
    lines = [f"Step 2: drew {draws.shape[0]} x {draws.shape[1]} patient resamples "
             f"(seed {cfg.LVH_BOOT_SEED}, sex-stratified: {per_sex}); "
             f"saved {rel(cfg.LVH_RESAMPLES)}"]
    return draws, order, starts, counts, lines


# ---------------------------------------------------------------- step 3: matrices
def indicators(d, sources):
    # Per ECG and source, the four 2x2 cells as 0/1, stacked so one matrix product yields every count.
    y = d[LABEL].to_numpy()[:, None]
    c = np.column_stack([d[f"call_{s}"].to_numpy() for s in sources])
    cells = {"TP": c * y, "FP": c * (1 - y), "TN": (1 - c) * (1 - y), "FN": (1 - c) * y}
    return np.concatenate([cells[k] for k in COUNTS], axis=1).astype(np.float64)


def stratum_matrix(d):
    # The strata rule E11 reports, as 0/1 columns: overall, each sex, each age band.
    cols = [np.ones(len(d))]
    names = [("overall", "all")]
    for s in (WOMEN, MEN):
        cols.append((d[cfg.SEX_COLUMN].to_numpy() == s).astype(float))
        names.append(("sex", cfg.SEX_CODING[s]))
    for b in BANDS:
        cols.append((d["age_band"].to_numpy() == b).astype(float))
        names.append(("age_band", b))
    return np.column_stack(cols), names


def age35_matrix(d):
    # Four strata for rule E12(c): each sex, on all ages and with the youngest ECGs removed.
    # cfg.AGE_COLUMN is the age in years; "age_recoded" is only the 0/1 flag marking the ECGs
    # whose age of 300 was recoded to 90 (01_prepare_data.py l.158), not an age.
    age = d[cfg.AGE_COLUMN].to_numpy()
    sex = d[cfg.SEX_COLUMN].to_numpy()
    cols, names = [], []
    for subset, keep in [("all ages", np.ones(len(d), bool)),
                         (AGE35, age >= cfg.LVH_12SL_AGE_RULE_MIN)]:
        for s in (WOMEN, MEN):
            cols.append((keep & (sex == s)).astype(float))
            names.append((subset, cfg.SEX_CODING[s]))
    return np.column_stack(cols), names


def measures_from_counts(k):
    # k: strata x sources x 4, in COUNTS order. Every ratio is guarded: a zero denominator leaves the
    # measure undefined (NaN) there, which the bootstrap counts as skipped rather than as a value.
    tp, fp, tn, fn = (k[..., i] for i in range(4))
    n = tp + fp + tn + fn
    with np.errstate(divide="ignore", invalid="ignore"):
        p_o = np.where(n > 0, (tp + tn) / n, np.nan)
        src_pos, card_pos = (tp + fp) / n, (tp + fn) / n
        # Cohen's kappa: chance agreement from the two raters' own marginals.
        p_e = src_pos * card_pos + (1 - src_pos) * (1 - card_pos)
        kappa = np.where((n > 0) & (p_e < 1), (p_o - p_e) / (1 - p_e), np.nan)
        # Gwet's AC1 (Gwet, Br J Math Stat Psychol 2008): chance agreement from the mean of the two
        # raters' positive rates, which stays stable when prevalence is low, as it is for LVH.
        pi = (src_pos + card_pos) / 2.0
        p_e_g = 2.0 * pi * (1.0 - pi)
        ac1 = np.where((n > 0) & (p_e_g < 1), (p_o - p_e_g) / (1 - p_e_g), np.nan)
        fn_prop = np.where(tp + fn > 0, fn / (tp + fn), np.nan)
        fp_prop = np.where(fp + tn > 0, fp / (fp + tn), np.nan)
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn, "observed_agreement": p_o,
            "kappa": kappa, "ac1": ac1, "fn_proportion": fn_prop, "fp_proportion": fp_prop}


def counts_of(M, ind, n_src, rows=None):
    A, B = (M, ind) if rows is None else (M[rows], ind[rows])
    return (A.T @ B).reshape(M.shape[1], 4, n_src).transpose(0, 2, 1)


def rates_of(M, F, rows=None):
    A, B = (M, F) if rows is None else (M[rows], F[rows])
    tot = A.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tot[:, None] > 0, (A.T @ B) / tot[:, None], np.nan)


# ---------------------------------------------------------------- step 4: one bootstrap pass
def bootstrap(draws, order, starts, counts, d, probs, ind, M, M2, ind2, F, log):
    # Everything the tables need is accumulated in a single pass: the rows of the drawn patients are
    # expanded once per resample and reused for every stratum, source, measure, rate and AUROC.
    n_src, n_str, n_str2, n_crit = len(SOURCES), M.shape[1], M2.shape[1], F.shape[1]
    keys = list(cfg.LVH_MEASURES)
    store = {m: np.empty((cfg.LVH_BOOT_N, n_str, n_src)) for m in keys}
    store2 = {m: np.empty((cfg.LVH_BOOT_N, n_str2)) for m in cfg.LVH_DISCORDANCE_MEASURES}
    rates = np.empty((cfg.LVH_BOOT_N, n_str, n_crit))
    auroc = {name: np.empty((cfg.LVH_BOOT_N, n_str)) for name in cfg.LVH_MODEL_SOURCES}
    y = d[LABEL].to_numpy()
    masks = [M[:, j].astype(bool) for j in range(n_str)]
    t0 = time.perf_counter()
    for b in range(cfg.LVH_BOOT_N):
        rows = boot.resample_rows(draws[b], order, starts, counts)
        mm = measures_from_counts(counts_of(M, ind, n_src, rows))
        for m in keys:
            store[m][b] = mm[m]
        m2 = measures_from_counts(counts_of(M2, ind2, 1, rows))
        for m in cfg.LVH_DISCORDANCE_MEASURES:
            store2[m][b] = m2[m][:, 0]
        rates[b] = rates_of(M, F, rows)
        yb = y[rows]
        for name in cfg.LVH_MODEL_SOURCES:
            pb = probs[name][rows]
            for j, mask in enumerate(masks):
                sel = mask[rows]
                yy = yb[sel]
                # AUROC needs both classes present in that stratum of that resample.
                auroc[name][b, j] = (roc_auc_score(yy, pb[sel])
                                     if yy.size and yy.min() != yy.max() else np.nan)
        if (b + 1) % 2000 == 0:
            el = time.perf_counter() - t0
            print(f"  resample {b + 1}/{cfg.LVH_BOOT_N} ({el:.0f} s, {(b + 1) / el:.1f}/s)",
                  flush=True)
    log.append(f"Step 3: one bootstrap pass over {cfg.LVH_BOOT_N} resamples in "
               f"{time.perf_counter() - t0:.1f} s")
    return store, store2, rates, auroc


# ---------------------------------------------------------------- step 5: tables
def row_for(kind, stratum, source, measure, est, values, extra):
    lo, hi, n_skip, flag = boot.interval(values)
    return {"stratum_kind": kind, "stratum": stratum, "source": source, **extra,
            "measure": measure, "estimate": est, "ci_low": lo, "ci_high": hi,
            "n_skipped": n_skip, "flag_unreliable": flag}


def stratum_counts(d, names):
    out = {}
    for kind, stratum in names:
        if kind == "overall":
            sel = d.index
        elif kind == "sex":
            sel = d.index[d[cfg.SEX_COLUMN] == SEX_CODE[stratum]]
        else:
            sel = d.index[d["age_band"] == stratum]
        out[(kind, stratum)] = {
            "n_ecgs": len(sel), "n_patients": int(d.loc[sel, cfg.PATIENT_COLUMN].nunique()),
            "cardiologist_positives": int(d.loc[sel, LABEL].sum())}
    return out


def agreement_tables(d, full, store, full_auroc, auroc, names):
    counts_by = stratum_counts(d, names)
    out = {"overall": [], "sex": [], "age_band": []}
    for j, (kind, stratum) in enumerate(names):
        extra = counts_by[(kind, stratum)]
        for i, source in enumerate(SOURCES):
            for m in cfg.LVH_MEASURES:
                out[kind].append(row_for(kind, stratum, source, m, float(full[m][j, i]),
                                         store[m][:, j, i], extra))
            if source in cfg.LVH_MODEL_SOURCES:
                out[kind].append(row_for(kind, stratum, source, "AUROC",
                                         float(full_auroc[source][j]), auroc[source][:, j], extra))
    return {k: pd.DataFrame(v) for k, v in out.items()}


def gap_tables(full, store, names, log):
    # Rule E12(a): the sex gap (women minus men) and each age band minus the reference band, in the
    # two discordance proportions, for every source, the two learned models included (rule E12(d)).
    idx = {s: j for j, s in enumerate(names)}
    jw, jm = idx[("sex", cfg.SEX_CODING[WOMEN])], idx[("sex", cfg.SEX_CODING[MEN])]
    rows = []
    for i, source in enumerate(SOURCES):
        for m in cfg.LVH_DISCORDANCE_MEASURES:
            rows.append(row_for("sex gap", f"{cfg.SEX_CODING[WOMEN]} minus {cfg.SEX_CODING[MEN]}",
                                source, m, float(full[m][jw, i] - full[m][jm, i]),
                                store[m][:, jw, i] - store[m][:, jm, i], {}))
            for b in BANDS:
                if b == BAND_REF:
                    continue
                jb, jr = idx[("age_band", b)], idx[("age_band", BAND_REF)]
                rows.append(row_for("age band difference", f"{b} minus {BAND_REF}", source, m,
                                    float(full[m][jb, i] - full[m][jr, i]),
                                    store[m][:, jb, i] - store[m][:, jr, i], {}))

    # Rule E12(b): for every pair of sources, the difference between their sex gaps. This is what
    # compares the criteria with no sex threshold (Sokolow-Lyon, R in aVL) against those that have one
    # (Cornell voltage, Peguero-Lo Presti), and the learned models against both.
    def has_sex_threshold(s):
        if s not in cfg.LVH_CRITERIA:
            return pd.NA
        return bool(len(set(cfg.LVH_CRITERIA[s]["threshold"].values())) > 1)

    diffs = []
    for a, b in itertools.combinations(range(len(SOURCES)), 2):
        for m in cfg.LVH_DISCORDANCE_MEASURES:
            ga_f = float(full[m][jw, a] - full[m][jm, a])
            gb_f = float(full[m][jw, b] - full[m][jm, b])
            ga = store[m][:, jw, a] - store[m][:, jm, a]
            gb = store[m][:, jw, b] - store[m][:, jm, b]
            lo, hi, n_skip, flag = boot.interval(ga - gb)
            diffs.append({"source_a": SOURCES[a], "source_b": SOURCES[b], "measure": m,
                          "sex_gap_a": ga_f, "sex_gap_b": gb_f,
                          "difference_a_minus_b": ga_f - gb_f, "ci_low": lo, "ci_high": hi,
                          "n_skipped": n_skip, "flag_unreliable": flag,
                          "a_has_sex_threshold": has_sex_threshold(SOURCES[a]),
                          "b_has_sex_threshold": has_sex_threshold(SOURCES[b])})
    log.append(f"Step 4: {len(rows)} gap rows and {len(diffs)} source-pair rows")
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def components_table(d, full_rates, rates, names, log):
    # Rule E12(c), first part: the positive rate of each criterion 12SL reports as fired.
    counts_by = stratum_counts(d, names)
    rows = []
    for j, (kind, stratum) in enumerate(names):
        n_ecgs = counts_by[(kind, stratum)]["n_ecgs"]
        for i, c in enumerate(cfg.LVH_12SL_CRITERIA):
            lo, hi, n_skip, flag = boot.interval(rates[:, j, i])
            mask = (np.ones(len(d), bool) if kind == "overall"
                    else (d[cfg.SEX_COLUMN].to_numpy() == SEX_CODE[stratum]) if kind == "sex"
                    else (d["age_band"].to_numpy() == stratum))
            rows.append({"stratum_kind": kind, "stratum": stratum, "fired_criterion": c,
                         "n_ecgs": n_ecgs,
                         "n_positive": int(d.loc[mask, f"fired_{c}"].sum()),
                         "positive_rate": float(full_rates[j, i]), "ci_low": lo, "ci_high": hi,
                         "n_skipped": n_skip, "flag_unreliable": flag})
    log.append(f"Step 5: 12SL component rates over {len(names)} strata x "
               f"{len(cfg.LVH_12SL_CRITERIA)} fired criteria")
    return pd.DataFrame(rows)


def age35_table(d, full2, store2, names2, log):
    # Rule E12(c), second part: the 12SL sex gap in the discordance proportions, on all ages and with
    # the ECGs under LVH_12SL_AGE_RULE_MIN removed (12SL applies its own age rules below that age).
    idx = {s: j for j, s in enumerate(names2)}
    # cfg.AGE_COLUMN is the age in years; "age_recoded" is only the 0/1 flag marking the ECGs
    # whose age of 300 was recoded to 90 (01_prepare_data.py l.158), not an age.
    age = d[cfg.AGE_COLUMN].to_numpy()
    rows = []
    for subset in ["all ages", AGE35]:
        keep = (np.ones(len(d), bool) if subset == "all ages"
                else age >= cfg.LVH_12SL_AGE_RULE_MIN)
        jw, jm = idx[(subset, cfg.SEX_CODING[WOMEN])], idx[(subset, cfg.SEX_CODING[MEN])]
        for m in cfg.LVH_DISCORDANCE_MEASURES:
            est = float(full2[m][jw, 0] - full2[m][jm, 0])
            lo, hi, n_skip, flag = boot.interval(store2[m][:, jw] - store2[m][:, jm])
            rows.append({"subset": subset, "n_ecgs": int(keep.sum()),
                         "n_removed": int((~keep).sum()), "measure": m,
                         f"{cfg.SEX_CODING[WOMEN]}": float(full2[m][jw, 0]),
                         f"{cfg.SEX_CODING[MEN]}": float(full2[m][jm, 0]),
                         "sex_gap": est, "ci_low": lo, "ci_high": hi,
                         "n_skipped": n_skip, "flag_unreliable": flag})
    log.append(f"Step 6: 12SL sex gap on all ages and on {AGE35}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- notes
def settings_lines():
    return ["Settings (config.py section 21)",
            f"  sources (in order)     = {SOURCES}",
            f"  measures               = {cfg.LVH_MEASURES} (+ AUROC for {cfg.LVH_MODEL_SOURCES})",
            f"  reference label        = {LABEL}, scp_codes {cfg.LVH_LABEL_CODE} at likelihood "
            f">= {cfg.LVH_LABEL_MIN_LIKELIHOOD}",
            f"  12SL positive rule     = {cfg.LVH_12SL_POSITIVE}; {cfg.LVH_12SL_NOT_LVH} "
            "counted as no LVH",
            f"  evaluation fold        = {cfg.TEST_FOLD}, {cfg.LVH_AUTOGEN_COLUMN} = True removed",
            f"  sex gap                = {cfg.SEX_CODING[WOMEN]} minus {cfg.SEX_CODING[MEN]} "
            f"(LVH_SEX_GAP = {cfg.LVH_SEX_GAP})",
            f"  age bands              = {BANDS}, differences against {BAND_REF!r}",
            f"  LVH_BOOT_N             = {cfg.LVH_BOOT_N}, seed {cfg.LVH_BOOT_SEED}, "
            f"unit {cfg.LVH_BOOT_UNIT}, strata {cfg.LVH_BOOT_STRATA}",
            f"  LVH_BOOT_CI            = {cfg.LVH_BOOT_CI} percentile interval",
            f"  LVH_BOOT_SKIP_FLAG     = {cfg.LVH_BOOT_SKIP_FLAG} (share of resamples in which a "
            "measure may be undefined before its interval is flagged)",
            "  observed_agreement = (TP + TN) / n",
            "  kappa    = (observed - chance) / (1 - chance), chance from the two raters' marginals",
            "  ac1      = Gwet's AC1 (Gwet, Br J Math Stat Psychol 2008), chance from the mean of "
            "the two raters' positive rates",
            "  fn_proportion = FN / cardiologist-positive; fp_proportion = FP / cardiologist-negative",
            "  A measure with a zero denominator in a resample is undefined there: skipped, counted "
            "in n_skipped, and flagged in flag_unreliable above LVH_BOOT_SKIP_FLAG."]


def write_csv(df, path, what, extra=()):
    df.to_csv(path, index=False)
    lines = [path.name, "", what, "",
             f"Rows: {len(df)} (excluding the header). Columns: {len(df.columns)}.",
             "Columns: " + ", ".join(df.columns), ""] + list(extra) + [""] + settings_lines()
    path.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def check_targets(folder=OUT):
    # Step 0: stop if any fold 10 output already exists (same check and message as 13, 14, 24, 25).
    # Inside main, not at import, because 19_lvh_gee_sensitivity.py loads this file as a module.
    for t in TARGETS:
        if (folder / t).exists():
            fail(f"{cfg.repo_path(folder / t)} already exists; not overwritten")


def main():
    started = datetime.datetime.now()
    check_targets()
    OUT.mkdir(parents=True, exist_ok=True)
    log = [SCRIPT, f"Started {started:%Y-%m-%d %H:%M:%S}", ""]
    d, probs, l1 = load_inputs()
    log += l1
    draws, order, starts, counts, l2 = resamples(d)
    log += l2

    ind = indicators(d, SOURCES)
    ind2 = indicators(d, [cfg.LVH_12SL_SOURCE])
    M, names = stratum_matrix(d)
    M2, names2 = age35_matrix(d)
    F = np.column_stack([d[f"fired_{c}"].to_numpy() for c in cfg.LVH_12SL_CRITERIA]).astype(float)

    full = measures_from_counts(counts_of(M, ind, len(SOURCES)))
    full2 = measures_from_counts(counts_of(M2, ind2, 1))
    full_rates = rates_of(M, F)
    full_auroc = {}
    for name in cfg.LVH_MODEL_SOURCES:
        vals = []
        for j in range(M.shape[1]):
            mask = M[:, j].astype(bool)
            yy = d[LABEL].to_numpy()[mask]
            vals.append(roc_auc_score(yy, probs[name][mask])
                        if yy.size and yy.min() != yy.max() else np.nan)
        full_auroc[name] = np.array(vals)

    store, store2, rates, auroc = bootstrap(draws, order, starts, counts, d, probs, ind,
                                            M, M2, ind2, F, log)
    tables = agreement_tables(d, full, store, full_auroc, auroc, names)
    gaps, diffs = gap_tables(full, store, names, log)
    comps = components_table(d, full_rates, rates, names, log)
    age35 = age35_table(d, full2, store2, names2, log)

    common = (f"Fold {cfg.TEST_FOLD} evaluation set only ({len(d)} ECGs, "
              f"{d[cfg.PATIENT_COLUMN].nunique()} patients, {int(d[LABEL].sum())} "
              "cardiologist-positive). Estimates are the full-set values; intervals are 95 percent "
              "patient-level, sex-stratified bootstrap percentile intervals. Aggregate only.")
    write_csv(tables["overall"], OUT / "lvh_agreement.csv",
              "Agreement of each source with the cardiologists' LVH call over the whole evaluation "
              "set. " + common)
    write_csv(tables["sex"], OUT / "lvh_agreement_sex.csv",
              "Agreement of each source with the cardiologists' LVH call within each sex. " + common)
    write_csv(tables["age_band"], OUT / "lvh_agreement_age.csv",
              "Agreement of each source with the cardiologists' LVH call within each age band. "
              + common)
    write_csv(gaps, OUT / "lvh_gaps.csv",
              "Rule E12(a): for each source, the sex gap (women minus men) and each age band minus "
              f"the reference band {BAND_REF!r}, in the false-negative and false-positive "
              "proportions. " + common)
    write_csv(diffs, OUT / "lvh_gap_differences.csv",
              "Rule E12(b): for every pair of sources, the difference between their sex gaps in the "
              "false-negative and false-positive proportions. a_has_sex_threshold and "
              "b_has_sex_threshold mark the criteria whose threshold differs by sex, and are empty "
              "for 12SL and the two models. " + common)
    write_csv(comps, OUT / "lvh_12sl_components.csv",
              "Rule E12(c), first part: the positive rate of each criterion 12SL reports as fired, "
              "overall and within each sex and age band. " + common)
    write_csv(age35, OUT / "lvh_12sl_age35.csv",
              "Rule E12(c), second part: the 12SL sex gap in the false-negative and false-positive "
              f"proportions, on all ages and with ages under {cfg.LVH_12SL_AGE_RULE_MIN} removed. "
              + common)

    flagged = sum(int(t["flag_unreliable"].fillna(False).astype(bool).sum())
                  for t in list(tables.values()) + [gaps, diffs, comps, age35])
    log += ["", f"Step 7: wrote 7 aggregate tables with notes; {flagged} interval(s) flagged above "
            f"LVH_BOOT_SKIP_FLAG = {cfg.LVH_BOOT_SKIP_FLAG}",
            f"Finished {datetime.datetime.now():%Y-%m-%d %H:%M:%S} "
            f"({(datetime.datetime.now() - started).total_seconds():.1f} s)"]
    (OUT / "lvh_agreement_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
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
