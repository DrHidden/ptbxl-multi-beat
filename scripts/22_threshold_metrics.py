#!/usr/bin/env python3
"""Run 2, Layer 2: sensitivity and specificity at the fold 9 thresholds, overall and by subgroup.

Purpose : the pre-specified secondary, descriptive outcome (midterm Section IV-D). Per superclass,
          sensitivity and specificity at the fold 9 Youden thresholds with 95% intervals: overall
          for all four Layer 1 models, and by sex and by age band for the two Layer 2 models, with
          the sex gap (women minus men). Estimates with intervals, no significance testing.
Method  : no model is retrained and nothing is rescored. Each model's saved fold 10 probabilities
          are compared once against its saved per-class threshold, and only the counting is redone
          inside the bootstrap. The resamples are the ones 13_bootstrap.py drew and 14_layer2.py
          used (results/bootstrap/resamples_fold10.npz), reused unchanged, so these intervals rest
          on exactly the same patient draws as the AUROC results beside them.
Inputs  : fold10_predictions.csv, thresholds.csv and metrics_fold10.csv of every model in
          config.THRESH_OVERALL_MODELS; results/bootstrap/layer2_selection.csv;
          config.THRESH_RESAMPLES. Settings from scripts/config.py (sections 6, 18, 19 and 23).
Outputs : in config.THRESH_OUTPUT_DIR (results/layer2/): threshold_metrics_overall.csv,
          threshold_metrics_sex.csv, threshold_metrics_sex_gap.csv, threshold_metrics_age.csv,
          each with a .txt note, and threshold_metrics_results.txt. Stops if any target exists.
Usage   : .venv\\Scripts\\python.exe scripts/22_threshold_metrics.py
Rules   : - The threshold is read from thresholds.csv and never recomputed. Re-deriving it on fold
            10, or inside a resample, would tune the operating point on the test fold.
          - A record is called positive when its probability is at or above the threshold, the
            convention of 03_run2_baseline.py l.233 to 238, so the point estimates reproduce the
            published metrics_fold10.csv exactly. The run stops if any of them does not.
          - Sensitivity needs a positive in the cell and specificity needs a negative, so each is
            marked undefined on its own and carries its own n_skipped and flag
            (config.THRESH_SKIP_INDEPENDENT).
          - No per-ECG value is printed or written. Every output is an aggregate.
          - No existing file is changed and nothing is downloaded.
"""
import datetime
import importlib.util
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg

# Shared functions of 13 (percentile interval, macro, resample rows, keep-awake) and the input and
# resample checks of 14. Both guard their main code with __name__ == "__main__", so importing them
# runs nothing.
_s13 = importlib.util.spec_from_file_location("boot13", Path(__file__).with_name("13_bootstrap.py"))
boot = importlib.util.module_from_spec(_s13)
_s13.loader.exec_module(boot)
_s14 = importlib.util.spec_from_file_location("layer2_14", Path(__file__).with_name("14_layer2.py"))
lay2 = importlib.util.module_from_spec(_s14)
_s14.loader.exec_module(lay2)

SCRIPT = "scripts/22_threshold_metrics.py"
OUT = cfg.THRESH_OUTPUT_DIR
FOLD = cfg.THRESH_FOLD
CLASSES = list(cfg.OUTCOMES)
PROB_COLUMNS = [f"prob_{c}" for c in CLASSES]
AGE_COLUMN = "age_band"
KEY_COLUMNS = [cfg.ID_COLUMN, cfg.PATIENT_COLUMN, cfg.SEX_COLUMN, AGE_COLUMN] + CLASSES
MODELS = [name for name, _ in cfg.THRESH_OVERALL_MODELS]
SUB_MODELS = [name for name, _ in cfg.THRESH_SUBGROUP_MODELS]
MEASURES = list(cfg.THRESH_MEASURES)
COUNTS = list(cfg.THRESH_COUNTS)                       # TP, FP, TN, FN, in that order
WOMEN, MEN = cfg.THRESH_SEX_GAP
MACRO = cfg.THRESH_MACRO_LABEL
# Groups, in output order: the whole fold, then each sex, then each age band.
GROUPS = ([("overall", cfg.THRESH_OVERALL_LABEL)]
          + [("sex", s) for s in (WOMEN, MEN)]
          + [(AGE_COLUMN, b) for b in cfg.THRESH_AGE_BANDS])
N_CELL = len(MODELS) * len(CLASSES) * len(COUNTS)      # columns of the per-patient count table


class ThresholdError(Exception):
    pass


def fail(msg):
    raise ThresholdError(msg)


def rel(p):
    return p.relative_to(cfg.ROOT).as_posix()


def cell(mi, ci, ki):
    # Position of one count in the flattened model x class x count axis.
    return (mi * len(CLASSES) + ci) * len(COUNTS) + ki


# ---------------------------------------------------------------- step 0: nothing is overwritten
def check_targets():
    existing = [t for t in cfg.THRESH_TARGETS if (OUT / t).exists()]
    if existing:
        fail(f"these outputs already exist and are not overwritten: {', '.join(existing)}")
    return f"Step 0: none of the {len(cfg.THRESH_TARGETS)} target files exists yet (OK)"


# ---------------------------------------------------------------- step 1: inputs
def load_inputs():
    # Predictions, thresholds and the published metrics of every model, with the same checks
    # 14_layer2.py makes, widened from its two models to all four.
    frames, probs, thr, mets = {}, {}, {}, {}
    for name, folder in cfg.THRESH_OVERALL_MODELS:
        pp = folder / f"fold{FOLD}_predictions.csv"
        tp = folder / cfg.THRESH_THRESHOLD_FILE
        mp = folder / cfg.THRESH_METRICS_FILE
        for p in (pp, tp, mp):
            if not p.exists():
                fail(f"{name}: missing {rel(p)}")
        pred = pd.read_csv(pp, float_precision="round_trip")
        missing = [c for c in KEY_COLUMNS + PROB_COLUMNS if c not in pred.columns]
        if missing:
            fail(f"{name}: {rel(pp)} lacks {missing}")
        if pred[KEY_COLUMNS + PROB_COLUMNS].isna().any().any():
            fail(f"{name}: missing values in {rel(pp)}")
        frames[name] = pred[KEY_COLUMNS].reset_index(drop=True)
        probs[name] = pred[PROB_COLUMNS].to_numpy(dtype=float)
        t = pd.read_csv(tp, float_precision="round_trip").set_index("superclass")
        if sorted(t.index) != sorted(CLASSES):
            fail(f"{name}: {rel(tp)} does not hold exactly the five superclasses")
        thr[name] = t[cfg.THRESH_THRESHOLD_COLUMN].reindex(CLASSES).to_numpy(dtype=float)
        if not np.isfinite(thr[name]).all():
            fail(f"{name}: {rel(tp)} has a missing threshold")
        mets[name] = pd.read_csv(mp, float_precision="round_trip").set_index("superclass")

    # Every model must describe the same fold 10 rows in the same order, or a resample index would
    # mean a different ECG in different models.
    ref = frames[MODELS[0]]
    for name in MODELS[1:]:
        for col in KEY_COLUMNS:
            if not frames[name][col].equals(ref[col]):
                fail(f"column {col} (values or order) differs between {MODELS[0]} and {name}")
    bad = sorted(set(ref[AGE_COLUMN]) - set(cfg.THRESH_AGE_BANDS))
    if bad:
        fail(f"age_band values not in config.AGE_BANDS: {bad}")
    if not set(ref[cfg.SEX_COLUMN].unique()) <= {WOMEN, MEN}:
        fail(f"sex values outside {{{WOMEN}, {MEN}}}; config.SEX_CODING is {cfg.SEX_CODING}")
    if (ref.groupby(cfg.PATIENT_COLUMN)[cfg.SEX_COLUMN].nunique() != 1).any():
        fail("a patient has more than one sex value")
    P = np.stack([probs[m] for m in MODELS])                       # models x ECGs x classes
    T = np.stack([thr[m] for m in MODELS])                         # models x classes
    msg = (f"Step 1: {len(MODELS)} models, {len(ref)} fold {FOLD} ECGs, "
           f"{ref[cfg.PATIENT_COLUMN].nunique()} patients; row order identical across models, "
           f"one sex per patient, age bands within config.AGE_BANDS (OK)")
    return ref, P, T, mets, msg


# ---------------------------------------------------------------- step 2: the fixed calls
def indicators(ref, P, T):
    # The call is made once, here, from the saved threshold: positive when the probability is at
    # or above it (03_run2_baseline.py l.233 to 238). Nothing downstream re-thresholds anything,
    # so no resample can move the operating point.
    if not cfg.THRESH_CALL_IS_GREATER_EQUAL:
        fail("config.THRESH_CALL_IS_GREATER_EQUAL is False; the existing scripts call a record "
             "positive at or above the threshold and this script reproduces them")
    Y = ref[CLASSES].to_numpy(dtype=bool)                          # ECGs x classes
    call = P >= T[:, None, :]                                      # models x ECGs x classes
    # One 0/1 column per model, class and count, so a cell's four counts are four column sums.
    ind = np.zeros((len(ref), N_CELL))
    for mi in range(len(MODELS)):
        for ci in range(len(CLASSES)):
            y, c = Y[:, ci], call[mi, :, ci]
            ind[:, cell(mi, ci, COUNTS.index("TP"))] = y & c
            ind[:, cell(mi, ci, COUNTS.index("FP"))] = ~y & c
            ind[:, cell(mi, ci, COUNTS.index("TN"))] = ~y & ~c
            ind[:, cell(mi, ci, COUNTS.index("FN"))] = y & ~c
    return ind


def group_masks(ref):
    # One boolean mask per group, in GROUPS order.
    sex = ref[cfg.SEX_COLUMN].to_numpy()
    band = ref[AGE_COLUMN].to_numpy()
    out = []
    for kind, value in GROUPS:
        if kind == "overall":
            out.append(np.ones(len(ref), bool))
        elif kind == "sex":
            out.append(sex == value)
        else:
            out.append(band == value)
    return np.stack(out)                                           # groups x ECGs


# ---------------------------------------------------------------- step 3: the resampled counts
def per_patient(ind, masks, order, starts):
    # The counts each patient contributes, within each group. Rows are already grouped by patient
    # in `order` (the layout 13 and 14 build), so one reduceat per group adds them up.
    out = np.empty((len(GROUPS), len(starts), N_CELL))
    for gi in range(len(GROUPS)):
        out[gi] = np.add.reduceat((ind * masks[gi][:, None])[order], starts, axis=0)
    return out                                                     # groups x patients x cells


def resampled_counts(draws, per_pat, log):
    # A drawn patient contributes all of its ECGs once per draw, so a resample's counts are the
    # per-patient counts weighted by how many times each patient was drawn. That makes the whole
    # bootstrap one matrix product per chunk instead of 10,000 row expansions.
    n_pat = per_pat.shape[1]
    flat = per_pat.transpose(1, 0, 2).reshape(n_pat, len(GROUPS) * N_CELL)
    out = np.empty((len(draws), len(GROUPS), N_CELL))
    for start in range(0, len(draws), cfg.THRESH_CHUNK):
        block = draws[start:start + cfg.THRESH_CHUNK]
        # How many times each patient was drawn, per resample in this block.
        weights = np.zeros((len(block), n_pat))
        for i, d in enumerate(block):
            weights[i] = np.bincount(d, minlength=n_pat)
        out[start:start + len(block)] = (weights @ flat).reshape(len(block), len(GROUPS), N_CELL)
    log.append(f"Step 4: counted {len(draws)} resamples in chunks of {cfg.THRESH_CHUNK}")
    return out


def verify_shortcut(draws, counts, ind, masks, order, starts, counts_per_patient, log):
    # Check G: the matrix product above must agree exactly with expanding the rows the way
    # 13_bootstrap.resample_rows does. Proved on a sample rather than assumed.
    rng = np.random.default_rng(cfg.THRESH_SEED)
    pick = rng.choice(len(draws), size=min(cfg.THRESH_VERIFY_DRAWS, len(draws)), replace=False)
    worst = 0.0
    for i in pick:
        rows = boot.resample_rows(draws[i], order, starts, counts_per_patient)
        for gi in range(len(GROUPS)):
            direct = (ind[rows] * masks[gi][rows][:, None]).sum(axis=0)
            worst = max(worst, float(np.abs(direct - counts[i, gi]).max()))
    if worst != 0.0:
        fail(f"the resample shortcut disagrees with 13_bootstrap.resample_rows by {worst:g} on "
             f"{len(pick)} checked resamples; the counts would be wrong")
    log.append(f"Step 5: shortcut checked against 13_bootstrap.resample_rows on {len(pick)} "
               f"resamples, largest difference {worst:.0f} (OK)")


# ---------------------------------------------------------------- step 4: measures from counts
def measures(counts):
    # counts: ... x cells. Returns sensitivity and specificity, ... x models x classes x 2.
    # Sensitivity needs a positive in the cell and specificity needs a negative, so each is NaN
    # on its own (config.THRESH_SKIP_INDEPENDENT); the pooled rule would throw away a defined
    # sensitivity whenever specificity happened to be undefined in the same resample.
    shape = counts.shape[:-1]
    out = np.full(shape + (len(MODELS), len(CLASSES), len(MEASURES)), np.nan)
    for mi in range(len(MODELS)):
        for ci in range(len(CLASSES)):
            tp = counts[..., cell(mi, ci, COUNTS.index("TP"))]
            fp = counts[..., cell(mi, ci, COUNTS.index("FP"))]
            tn = counts[..., cell(mi, ci, COUNTS.index("TN"))]
            fn = counts[..., cell(mi, ci, COUNTS.index("FN"))]
            with np.errstate(divide="ignore", invalid="ignore"):
                sens = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
                spec = np.where(tn + fp > 0, tn / (tn + fp), np.nan)
            out[..., mi, ci, MEASURES.index("sensitivity")] = sens
            out[..., mi, ci, MEASURES.index("specificity")] = spec
    return out


def count_of(counts, gi, mi, ci, name):
    return counts[gi, cell(mi, ci, COUNTS.index(name))]


# ---------------------------------------------------------------- step 5: the tables
def group_rows(ref, full_counts, full_meas, boot_meas, kind, models):
    # One row per model, group and class (plus macro for the sex table), with the estimate, its
    # interval and the counts behind it.
    Y = ref[CLASSES].to_numpy()
    rows = []
    for gi, (gkind, value) in enumerate(GROUPS):
        if gkind != kind:
            continue
        mask = group_masks(ref)[gi]
        n_ecg = int(mask.sum())
        n_pat = int(ref.loc[mask, cfg.PATIENT_COLUMN].nunique())
        label = f"{value} ({cfg.SEX_CODING[value]})" if gkind == "sex" else value
        for name in models:
            mi = MODELS.index(name)
            classes = CLASSES + ([MACRO] if kind == "sex" else [])
            for cname in classes:
                row = {"model": name, "class": cname}
                row[kind if kind != "overall" else "stratum"] = label
                if cname == MACRO:
                    row.update({"n_ecgs": n_ecg, "n_patients": n_pat, "positives": pd.NA,
                                "prevalence": np.nan})
                    for k in COUNTS:
                        row[k] = pd.NA
                else:
                    ci = CLASSES.index(cname)
                    pos = int(Y[mask, ci].sum())
                    row.update({"n_ecgs": n_ecg, "n_patients": n_pat, "positives": pos,
                                "prevalence": pos / n_ecg if n_ecg else np.nan})
                    for k in COUNTS:
                        row[k] = int(count_of(full_counts, gi, mi, ci, k))
                for met in MEASURES:
                    k2 = MEASURES.index(met)
                    if cname == MACRO:
                        est = boot.macro(full_meas[gi, mi, :, k2])
                        vals = boot.macro(boot_meas[:, gi, mi, :, k2])
                    else:
                        ci = CLASSES.index(cname)
                        est = full_meas[gi, mi, ci, k2]
                        vals = boot_meas[:, gi, mi, ci, k2]
                    lo, hi, n_skip, flag = boot.interval(vals)
                    row.update({met: float(est), f"{met}_ci_low": lo, f"{met}_ci_high": hi,
                                f"{met}_n_skipped": n_skip, f"{met}_flag": flag})
                rows.append(row)
    table = pd.DataFrame(rows)
    table["positives"] = table["positives"].astype("Int64")
    for k in COUNTS:
        table[k] = table[k].astype("Int64")
    return table


def gap_rows(full_meas, boot_meas):
    # The sex gap, women minus men, formed inside each resample, as 14_layer2.py l.198 to 214 does.
    gw = GROUPS.index(("sex", WOMEN))
    gm = GROUPS.index(("sex", MEN))
    rows = []
    for name in SUB_MODELS:
        mi = MODELS.index(name)
        for cname in CLASSES + [MACRO]:
            for met in MEASURES:
                k2 = MEASURES.index(met)
                if cname == MACRO:
                    fw = boot.macro(full_meas[gw, mi, :, k2])
                    fm = boot.macro(full_meas[gm, mi, :, k2])
                    vals = (boot.macro(boot_meas[:, gw, mi, :, k2])
                            - boot.macro(boot_meas[:, gm, mi, :, k2]))
                else:
                    ci = CLASSES.index(cname)
                    fw, fm = full_meas[gw, mi, ci, k2], full_meas[gm, mi, ci, k2]
                    vals = boot_meas[:, gw, mi, ci, k2] - boot_meas[:, gm, mi, ci, k2]
                lo, hi, n_skip, flag = boot.interval(vals)
                rows.append({"model": name, "class": cname, "metric": met,
                             f"{cfg.SEX_CODING[WOMEN]}": float(fw),
                             f"{cfg.SEX_CODING[MEN]}": float(fm),
                             "gap": float(fw - fm), "ci_low": lo, "ci_high": hi,
                             "n_skipped": n_skip, "flag": flag})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- step 6: the checks
def check_against_published(overall, mets, log):
    # Check A: every point estimate and every count must equal the published metrics_fold10.csv.
    # Both come from the same integers, so they must agree exactly, not approximately.
    bad = []
    for _, r in overall.iterrows():
        published = mets[r["model"]].loc[r["class"]]
        for field in MEASURES + COUNTS:
            mine = float(r[field])
            theirs = float(published[field])
            if mine != theirs:
                bad.append(f"{r['model']} {r['class']} {field}: here {mine!r}, "
                           f"{cfg.THRESH_METRICS_FILE} {theirs!r}")
    if bad:
        fail("check A failed, the point estimates do not match the published fold "
             f"{FOLD} metrics:\n  " + "\n  ".join(bad[:20]))
    n = len(overall) * len(MEASURES + COUNTS)
    log.append(f"Check A: all {n} point estimates and counts equal {cfg.THRESH_METRICS_FILE} "
               f"for every model and class (PASS)")


def check_sex_adds_up(overall, sex, log):
    # Check B: the two sexes must account for the whole fold, cell by cell.
    bad = []
    for name in SUB_MODELS:
        for cname in CLASSES:
            o = overall[(overall["model"] == name) & (overall["class"] == cname)].iloc[0]
            parts = sex[(sex["model"] == name) & (sex["class"] == cname)]
            if len(parts) != 2:
                fail(f"check B: {name} {cname} has {len(parts)} sex rows, expected 2")
            for field in COUNTS + ["n_ecgs", "n_patients", "positives"]:
                total = int(parts[field].sum())
                if total != int(o[field]):
                    bad.append(f"{name} {cname} {field}: women plus men {total}, overall "
                               f"{int(o[field])}")
    if bad:
        fail("check B failed, women plus men do not equal the overall counts:\n  "
             + "\n  ".join(bad[:20]))
    log.append(f"Check B: women plus men equal the overall counts for every class and model, "
               f"over {len(COUNTS) + 3} fields (PASS)")


def check_confusion_adds_up(tables, log):
    # Check C: the four confusion counts of a cell must account for every ECG in that cell.
    bad = []
    for label, table in tables.items():
        rows = table[table["class"] != MACRO]
        total = rows[COUNTS].sum(axis=1).astype(int)
        wrong = rows[total != rows["n_ecgs"].astype(int)]
        for _, r in wrong.iterrows():
            bad.append(f"{label}: {r['model']} {r['class']}: counts sum to "
                       f"{int(sum(r[k] for k in COUNTS))}, n_ecgs {int(r['n_ecgs'])}")
    if bad:
        fail("check C failed, the confusion counts do not sum to the cell size:\n  "
             + "\n  ".join(bad[:20]))
    n = sum(len(t[t["class"] != MACRO]) for t in tables.values())
    log.append(f"Check C: TP + FP + TN + FN equals n_ecgs in all {n} cells (PASS)")


# ---------------------------------------------------------------- step 7: notes and the summary
def header(started):
    return [f"Date run: {started:%Y-%m-%d %H:%M:%S}",
            f"Script: {SCRIPT} (Python {platform.python_version()}, numpy {np.__version__}, "
            f"pandas {pd.__version__})"]


def settings_lines():
    return [f"Fold              : {FOLD} (config.THRESH_FOLD), evaluated from the saved predictions",
            f"Models, overall   : {', '.join(MODELS)}",
            f"Models, subgroups : {', '.join(SUB_MODELS)}",
            f"Threshold         : per class from each model's {cfg.THRESH_THRESHOLD_FILE}, set by "
            f"Youden's J on fold {cfg.THRESH_THRESHOLD_FOLD}; read as stored, never recomputed",
            "Call rule         : positive when the probability is at or above the threshold "
            "(03_run2_baseline.py l.233 to 238)",
            f"Resamples         : {rel(cfg.THRESH_RESAMPLES)} from 13 ({cfg.THRESH_N:,}, "
            f"default_rng({cfg.THRESH_SEED}), patient level, stratified by {cfg.BOOT_STRATA}); "
            "reused unchanged, no new draws, so these intervals rest on the same draws as the "
            "AUROC results in layer2_sex.csv and layer2_age.csv",
            f"Interval          : percentile {cfg.THRESH_CI} over the resamples where the value "
            "is defined",
            "Undefined value   : sensitivity is skipped in a resample with no positives in the "
            "cell, specificity in one with no negatives; the two are judged separately and each "
            "carries its own n_skipped and flag",
            f"Flag              : skipped share > {cfg.THRESH_SKIP_FLAG} (config.THRESH_SKIP_FLAG)",
            f"Macro             : unweighted mean of the {len(CLASSES)} classes, undefined if any "
            "class is undefined in that resample; its n_skipped is reported",
            f"Sex gap           : {cfg.SEX_CODING[WOMEN]} minus {cfg.SEX_CODING[MEN]}, formed "
            "inside each resample, as in layer2_sex_gap.csv",
            f"Age bands         : {', '.join(cfg.THRESH_AGE_BANDS)} (config.AGE_BANDS)",
            f"Status            : {cfg.THRESH_DESCRIPTIVE}"]


def write_table(table, name, what, columns_note, started):
    path = OUT / name
    table.to_csv(path, index=False)
    lines = [name, *header(started), "", "WHAT IT IS", what, "",
             "ROWS AND COLUMNS", f"Rows: {len(table)}",
             f"Columns: {', '.join(table.columns)}", columns_note, "",
             "SETTINGS", *settings_lines()]
    (OUT / name.replace(".csv", ".txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def text_table(frame, floats=4):
    # Fixed width text, so the summary reads the same in any editor.
    d = frame.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{floats}f}")
        else:
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else str(v))
    widths = {c: max([len(str(c))] + [len(v) for v in d[c]]) for c in d.columns}
    head = "  ".join(str(c).ljust(widths[c]) for c in d.columns)
    rule = "  ".join("-" * widths[c] for c in d.columns)
    body = ["  ".join(v.ljust(widths[c]) for c, v in zip(d.columns, r))
            for r in d.itertuples(index=False)]
    return "\n".join([head, rule] + body)


# ---------------------------------------------------------------- main
def main():
    started = datetime.datetime.now()
    t0 = time.time()
    log = [check_targets()]

    # Step 0: the selected Layer 2 model is still XGBoost, the check 14 makes.
    log.append(lay2.check_selection().replace("Step 0: ", "Step 0b: "))

    # Step 1: inputs.
    ref, P, T, mets, msg = load_inputs()
    log.append(msg)

    # Step 2: the calls, made once from the saved thresholds.
    ind = indicators(ref, P, T)
    masks = group_masks(ref)
    log.append("Step 2: calls made once from the saved thresholds "
               f"({len(MODELS)} models x {len(CLASSES)} classes); no resample re-thresholds")

    # Step 3: the saved resamples, loaded and checked by 14's own loader. Its message is numbered
    # for 14's own step order, so it is renumbered here to keep this log in reading order.
    draws, pid, order, starts, counts_per_patient, rmsg = lay2.load_resamples(ref)
    log.append(rmsg.replace("Step 1: ", "Step 3: ", 1))

    # Step 4: the counts of the whole fold and of every resample.
    full_counts = np.stack([(ind * masks[gi][:, None]).sum(axis=0) for gi in range(len(GROUPS))])
    per_pat = per_patient(ind, masks, order, starts)
    t_boot = time.time()
    boot_counts = resampled_counts(draws, per_pat, log)
    t_boot = time.time() - t_boot
    verify_shortcut(draws, boot_counts, ind, masks, order, starts, counts_per_patient, log)

    # Step 5: sensitivity and specificity from those counts.
    full_meas = measures(full_counts)
    boot_meas = measures(boot_counts)

    # Step 6: the four tables.
    overall = group_rows(ref, full_counts, full_meas, boot_meas, "overall", MODELS)
    sex = group_rows(ref, full_counts, full_meas, boot_meas, "sex", SUB_MODELS)
    age = group_rows(ref, full_counts, full_meas, boot_meas, AGE_COLUMN, SUB_MODELS)
    gaps = gap_rows(full_meas, boot_meas)

    # Step 7: the checks, before anything is written.
    check_against_published(overall, mets, log)
    check_sex_adds_up(overall, sex, log)
    check_confusion_adds_up({"overall": overall, "sex": sex, "age": age}, log)

    # Step 8: write.
    measure_cols = (", ".join(f"{m}, {m}_ci_low, {m}_ci_high, {m}_n_skipped, {m}_flag"
                              for m in MEASURES))
    common = (f"Per measure: {measure_cols}. n_skipped counts the resamples where the measure was "
              f"undefined in that cell; flag is True when that share exceeds "
              f"{cfg.THRESH_SKIP_FLAG}.")
    written = [
        write_table(overall, "threshold_metrics_overall.csv",
                    f"Sensitivity and specificity at the fold {cfg.THRESH_THRESHOLD_FOLD} Youden "
                    f"thresholds, fold {FOLD}, whole evaluation set, per superclass, for all "
                    f"{len(MODELS)} Layer 1 models, with 95% patient level bootstrap intervals and "
                    "the confusion counts behind them.", common, started),
        write_table(sex, "threshold_metrics_sex.csv",
                    f"The same measures by sex, fold {FOLD}, for {' and '.join(SUB_MODELS)}, per "
                    f"superclass and macro (unweighted mean of the {len(CLASSES)} classes).",
                    common, started),
        write_table(gaps, "threshold_metrics_sex_gap.csv",
                    f"The sex gap, {cfg.SEX_CODING[WOMEN]} minus {cfg.SEX_CODING[MEN]}, in "
                    f"sensitivity and specificity at the fold {cfg.THRESH_THRESHOLD_FOLD} "
                    f"thresholds, fold {FOLD}, formed inside each resample.",
                    "Columns: the two group estimates, the gap, its interval, n_skipped and flag.",
                    started),
        write_table(age, "threshold_metrics_age.csv",
                    f"The same measures by age band, fold {FOLD}, for "
                    f"{' and '.join(SUB_MODELS)}, per superclass, with the size of each cell. "
                    "Descriptive only: no gaps between bands are reported.", common, started),
    ]

    elapsed = time.time() - t0
    summary = [f"threshold_metrics_results.txt", *header(started), "",
               "WHAT THIS IS",
               f"Sensitivity and specificity at the fold {cfg.THRESH_THRESHOLD_FOLD} Youden "
               f"thresholds on fold {FOLD}, with 95% intervals, overall and by sex and age band. "
               f"{cfg.THRESH_DESCRIPTIVE} The numbers below are copied from the four CSVs beside "
               "this note; nothing is interpreted.", "",
               "STEPS AND CHECKS", *log, "",
               f"OVERALL, FOLD {FOLD} (threshold_metrics_overall.csv)", "",
               text_table(overall.drop(columns=[c for c in overall.columns
                                                if c.endswith("_flag")])), "",
               f"BY SEX, FOLD {FOLD} (threshold_metrics_sex.csv)", "",
               text_table(sex.drop(columns=[c for c in sex.columns if c.endswith("_flag")])), "",
               f"SEX GAP, {cfg.SEX_CODING[WOMEN].upper()} MINUS {cfg.SEX_CODING[MEN].upper()} "
               "(threshold_metrics_sex_gap.csv)", "",
               text_table(gaps), "",
               f"BY AGE BAND, FOLD {FOLD} (threshold_metrics_age.csv)", "",
               text_table(age.drop(columns=[c for c in age.columns if c.endswith("_flag")])), "",
               "RUN TIME",
               f"Total {elapsed:.1f} s; resample counting {t_boot:.1f} s", "",
               "SETTINGS", *settings_lines()]
    (OUT / "threshold_metrics_results.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")

    for line in log:
        print(line, flush=True)
    print(f"{SCRIPT}: wrote {len(cfg.THRESH_TARGETS)} files in {rel(OUT)} "
          f"({elapsed:.1f} s, resample counting {t_boot:.1f} s)", flush=True)
    for p in written:
        print(f"  {rel(p)}", flush=True)
    print(f"  {rel(OUT / 'threshold_metrics_results.txt')}", flush=True)


if __name__ == "__main__":
    try:
        # Keep the machine awake for the run, as in 13 and 14.
        with boot.KeepAwake():
            main()
    except (ThresholdError, lay2.Layer2Error, boot.BootError) as e:
        print(f"STOPPED: {e}", flush=True)
        sys.exit(1)
