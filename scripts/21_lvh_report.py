"""Assemble the final LVH report from the output files, with no number written by hand.

Purpose : reads every table the LVH steps wrote and lays them out as one report (rule H21): counts at
          each cohort step by fold and sex, the cardiologist label counts, both models' fold 9 and
          fold 10 metrics, every primary agreement table with its intervals, the gap analyses, the
          12SL component rates, the GEE results, every sensitivity analysis, every check and its
          result, the run times, what the keep-awake did, and the list of new files split into
          aggregate results and per-ECG data.
Inputs  : the CSVs under results/lvh/, results/lvh_xgboost/ and results/lvh_cnn/, plus
          results/lvh/lvh_run_log.txt.
Outputs : results/lvh/lvh_results.txt.
Usage   : .venv\\Scripts\\python.exe scripts\\21_lvh_report.py [--no-keep-awake]
Rules   : read only over the result files; it recomputes nothing and interprets nothing. Every value
          is copied from the file named beside it, so the report cannot drift from its source.
"""
import argparse
import datetime
import importlib.util
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg

_spec = importlib.util.spec_from_file_location("boot13", Path(__file__).with_name("13_bootstrap.py"))
boot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(boot)

SCRIPT = "scripts/21_lvh_report.py"
OUT = cfg.LVH_OUTPUT_DIR
REPORT = OUT / "lvh_results.txt"

# Every file the LVH steps write, split as rule H21 asks. Per-ECG and per-patient files are never
# committed; the .gitignore patterns are Pauleen's to choose, so this script only lists them.
AGGREGATE_FILES = [
    "results/lvh/lvh_counts.csv", "results/lvh/lvh_exclusions.csv",
    "results/lvh/lvh_check_ravl.csv", "results/lvh/lvh_descriptive_variants.csv",
    "results/lvh/lvh_label_counts.csv", "results/lvh/lvh_agreement.csv",
    "results/lvh/lvh_agreement_sex.csv", "results/lvh/lvh_agreement_age.csv",
    "results/lvh/lvh_gaps.csv", "results/lvh/lvh_gap_differences.csv",
    "results/lvh/lvh_12sl_components.csv", "results/lvh/lvh_12sl_age35.csv",
    "results/lvh/lvh_gee_missed.csv", "results/lvh/lvh_gee_false_call.csv",
    "results/lvh/lvh_sensitivity.csv",
    "results/lvh_xgboost/search_space.csv", "results/lvh_xgboost/cv_results.csv",
    "results/lvh_xgboost/best_params.csv", "results/lvh_xgboost/edge_check.csv",
    "results/lvh_xgboost/thresholds.csv", "results/lvh_xgboost/metrics_fold9.csv",
    "results/lvh_xgboost/metrics_fold10.csv",
    "results/lvh_cnn/training_log.csv", "results/lvh_cnn/thresholds.csv",
    "results/lvh_cnn/metrics_fold9.csv", "results/lvh_cnn/metrics_fold10.csv",
]
PER_ECG_FILES = [
    "results/lvh/lvh_cohort.csv", "results/lvh/lvh_one_per_patient.csv",
    "results/lvh/resamples_lvh_fold10.npz",
    "results/lvh_xgboost/fold9_predictions.csv", "results/lvh_xgboost/fold10_predictions.csv",
    "results/lvh_xgboost/model_lvh.json",
    "results/lvh_cnn/fold9_predictions.csv", "results/lvh_cnn/fold10_predictions.csv",
    "results/lvh_cnn/model_final.pt",
]


class ReportError(Exception):
    pass


def fail(msg):
    raise ReportError(f"{SCRIPT}: {msg}")


def read(path):
    p = cfg.ROOT / path
    if not p.exists():
        fail(f"missing {path}; the run did not reach the step that writes it")
    return pd.read_csv(p)


def table(df, cols=None, floats=6):
    # Fixed-width text, so the report reads the same in any editor.
    d = df if cols is None else df[cols]
    d = d.copy()
    for c in d.columns:
        # Every cell becomes a string. astype(str) is not enough: in an object column holding bools
        # and missing values, pandas leaves the missing ones as floats, which have no length.
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{floats}f}")
        else:
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else str(v))
    widths = {c: max(len(str(c)), *(len(v) for v in d[c])) if len(d) else len(str(c))
              for c in d.columns}
    head = "  ".join(str(c).ljust(widths[c]) for c in d.columns)
    rule = "  ".join("-" * widths[c] for c in d.columns)
    rows = ["  ".join(v.ljust(widths[c]) for c, v in zip(d.columns, r))
            for r in d.itertuples(index=False)]
    return "\n".join(["  " + head, "  " + rule] + ["  " + r for r in rows])


def ci(df, est="estimate"):
    # Collapse an estimate and its interval into one readable column.
    d = df.copy()
    d["estimate (95% CI)"] = [
        ("" if pd.isna(e) else f"{e:.4f}")
        + ("" if pd.isna(lo) or pd.isna(hi) else f" ({lo:.4f} to {hi:.4f})")
        for e, lo, hi in zip(d[est], d["ci_low"], d["ci_high"])]
    return d


def section(title):
    return ["", "=" * 100, title, "=" * 100, ""]


def main():
    started = datetime.datetime.now()
    L = [f"LVH AGREEMENT ANALYSIS: FINAL REPORT",
         f"Written by {SCRIPT} at {started:%Y-%m-%d %H:%M:%S}",
         "Every value below is copied from the file named beside it. Nothing is recomputed here and "
         "nothing is interpreted.",
         "",
         f"Reference label: cardiologists' {cfg.LVH_LABEL_CODE} statement at likelihood "
         f">= {cfg.LVH_LABEL_MIN_LIKELIHOOD} (config.LVH_LABEL_MIN_LIKELIHOOD).",
         f"Sources compared: {cfg.LVH_SOURCES}.",
         f"Evaluation fold: {cfg.TEST_FOLD}, with {cfg.LVH_AUTOGEN_COLUMN} = True rows removed.",
         f"Sex coding: {cfg.SEX_CODING}. Sex gap: "
         f"{cfg.SEX_CODING[cfg.LVH_SEX_GAP[0]]} minus {cfg.SEX_CODING[cfg.LVH_SEX_GAP[1]]}.",
         f"Intervals: {cfg.LVH_BOOT_N} patient-level, sex-stratified bootstrap resamples, "
         f"percentile {cfg.LVH_BOOT_CI}, seed {cfg.LVH_BOOT_SEED}."]

    # ---- 1. cohort counts
    L += section("1. COUNTS AT EACH STEP (results/lvh/lvh_counts.csv, lvh_exclusions.csv)")
    counts = read("results/lvh/lvh_counts.csv")
    L += ["Exclusion codes on the Run 2 cohort (lvh_exclusions.csv):", "",
          table(read("results/lvh/lvh_exclusions.csv")), "",
          "ECGs and patients by step, fold and sex (lvh_counts.csv):", "",
          table(counts), ""]
    for step in counts["step"].unique():
        s = counts[counts["step"] == step]
        by_sex = s.groupby("sex")["n_ecgs"].sum()
        L.append(f"  {step}: {int(s['n_ecgs'].sum())} ECGs ("
                 + ", ".join(f"{k} {int(v)}" for k, v in by_sex.items()) + ")")

    # ---- 2. cardiologist label counts
    L += section("2. CARDIOLOGIST LVH POSITIVES IN THE FOLD 10 EVALUATION SET "
                 "(results/lvh/lvh_label_counts.csv)")
    L += ["Requested by Pauleen on 2026-11-24: positives by sex and by age band, at each cut.", "",
          table(read("results/lvh/lvh_label_counts.csv"), floats=4)]

    # ---- 3. models
    L += section("3. MODEL RESULTS (results/lvh_xgboost/, results/lvh_cnn/)")
    for name, folder in [("XGBoost", "results/lvh_xgboost"), ("CNN", "results/lvh_cnn")]:
        L += [f"--- {name} ---",
              f"Fold {cfg.VALIDATION_FOLD} ({folder}/metrics_fold9.csv):", "",
              table(read(f"{folder}/metrics_fold9.csv")), "",
              f"Fold {cfg.TEST_FOLD} ({folder}/metrics_fold10.csv):", "",
              table(read(f"{folder}/metrics_fold10.csv")), "",
              f"Threshold ({folder}/thresholds.csv):", "",
              table(read(f"{folder}/thresholds.csv")), ""]
    L += ["Chosen hyperparameters (results/lvh_xgboost/best_params.csv):", "",
          table(read("results/lvh_xgboost/best_params.csv")), "",
          "CNN training, last 5 epochs (results/lvh_cnn/training_log.csv):", "",
          table(read("results/lvh_cnn/training_log.csv").tail(5)), ""]

    # ---- 4. primary agreement tables
    L += section("4. AGREEMENT WITH THE CARDIOLOGISTS, RULE E10 AND E11")
    for title, path in [("Overall (results/lvh/lvh_agreement.csv)", "results/lvh/lvh_agreement.csv"),
                        ("By sex (results/lvh/lvh_agreement_sex.csv)",
                         "results/lvh/lvh_agreement_sex.csv"),
                        ("By age band (results/lvh/lvh_agreement_age.csv)",
                         "results/lvh/lvh_agreement_age.csv")]:
        t = ci(read(path))
        L += [f"--- {title} ---", "",
              table(t, ["stratum", "source", "n_ecgs", "cardiologist_positives", "measure",
                        "estimate (95% CI)", "n_skipped", "flag_unreliable"]), ""]

    # ---- 5. gaps
    L += section("5. SEX GAPS AND AGE-BAND DIFFERENCES, RULE E12(a) AND E12(d) "
                 "(results/lvh/lvh_gaps.csv)")
    L += [table(ci(read("results/lvh/lvh_gaps.csv")),
                ["stratum_kind", "stratum", "source", "measure", "estimate (95% CI)",
                 "n_skipped", "flag_unreliable"]), ""]
    L += section("6. DIFFERENCE BETWEEN EVERY PAIR OF SOURCES' SEX GAPS, RULE E12(b) "
                 "(results/lvh/lvh_gap_differences.csv)")
    L += [table(ci(read("results/lvh/lvh_gap_differences.csv"), est="difference_a_minus_b"),
                ["source_a", "source_b", "measure", "sex_gap_a", "sex_gap_b",
                 "estimate (95% CI)", "a_has_sex_threshold", "b_has_sex_threshold",
                 "flag_unreliable"], floats=4), ""]

    # ---- 7. 12SL components
    L += section("7. 12SL COMPONENTS, RULE E12(c) (results/lvh/lvh_12sl_components.csv, "
                 "lvh_12sl_age35.csv)")
    L += ["Positive rate of each criterion 12SL reports as fired:", "",
          table(ci(read("results/lvh/lvh_12sl_components.csv"), est="positive_rate"),
                ["stratum_kind", "stratum", "fired_criterion", "n_ecgs", "n_positive",
                 "estimate (95% CI)", "flag_unreliable"], floats=4), "",
          f"12SL sex gap with and without the ECGs under age {cfg.LVH_12SL_AGE_RULE_MIN}:", "",
          table(ci(read("results/lvh/lvh_12sl_age35.csv"), est="sex_gap"),
                ["subset", "n_ecgs", "n_removed", "measure", "estimate (95% CI)",
                 "flag_unreliable"], floats=4), ""]

    # ---- 8. GEE
    L += section("8. GEE DISCORDANCE MODELS, RULE E13 (results/lvh/lvh_gee_missed.csv, "
                 "lvh_gee_false_call.csv)")
    for which, description in cfg.LVH_GEE_MODELS:
        note = (cfg.ROOT / f"results/lvh/lvh_gee_{which}.txt").read_text(encoding="utf-8")
        detail = [l for l in note.splitlines()
                  if l.startswith(("ECGs:", "Outcome rate:", "Formula:", "Exchangeable",
                                   "Age bands"))]
        L += [f"--- {which}: {description} ---", ""] + detail + ["",
              table(read(f"results/lvh/lvh_gee_{which}.csv"),
                    ["term", "coefficient_log_odds", "std_error", "z", "p_value",
                     "odds_ratio", "or_ci_low", "or_ci_high"], floats=4), ""]

    # ---- 9. sensitivity
    L += section("9. SENSITIVITY ANALYSES, RULE F (results/lvh/lvh_sensitivity.csv)")
    sens = read("results/lvh/lvh_sensitivity.csv")
    for sc in sens["scenario"].unique():
        s = sens[sens["scenario"] == sc]
        L += [f"--- {sc} ---", f"  {s['scenario_note'].iloc[0]}", "",
              table(ci(s[s['measure'].isin(cfg.LVH_DISCORDANCE_MEASURES
                                           + ['kappa', 'ac1', 'observed_agreement'])]),
                    ["stratum_kind", "stratum", "source", "measure", "estimate (95% CI)",
                     "flag_unreliable"]), ""]

    # ---- 10. checks
    L += section("10. CHECKS AND THEIR RESULTS, RULE G")
    ravl = read("results/lvh/lvh_check_ravl.csv")
    edge = read("results/lvh_xgboost/edge_check.csv")
    L += ["G17, computed R in aVL against 12SL's own RAVL flag "
          "(results/lvh/lvh_check_ravl.csv):", "", table(ravl), "",
          "G18, test-fold and validation-fold handling: fold 10 is dropped before anything is "
          "tuned or fitted (assert_not_test in both model scripts), patient separation is checked "
          "over all 10 folds, the fold 9 identity check is run before fold 10 is touched in each "
          "model's full mode, and each model stops rather than overwrite existing fold 10 outputs. "
          "The step logs below record each of these as PASSED.", "",
          "G19, XGBoost edge check (results/lvh_xgboost/edge_check.csv):", "", table(edge), "",
          "G20, convergence and ceiling: a non-finite loss, a CV fit or final fit within "
          f"{cfg.XGB_CEILING_MARGIN} rounds of the {cfg.XGB_N_ESTIMATORS}-tree ceiling, or fewer "
          f"than {cfg.EPOCHS} CNN epochs stops the run. No step stopped.", "",
          "Descriptive comparisons Pauleen asked for on 2026-11-24, reported and used by no rule "
          "(results/lvh/lvh_descriptive_variants.csv):", "",
          table(read("results/lvh/lvh_descriptive_variants.csv")), "",
          "  Note on Sokolow-Lyon: ESC 2024 (Figure 12, p.3949) states S V1 + R V5 > 35 mm, lead V5 "
          "only, and that is the rule used. The S V1 + max(R V5, R V6) form reported above comes "
          "from Peguero et al., JACC 2017 and from the 12SL program, not from ESC 2024."]

    # ---- 11. run log
    L += section("11. RUN TIMES AND THE KEEP-AWAKE (results/lvh/lvh_run_log.txt)")
    run_log = cfg.ROOT / "results/lvh/lvh_run_log.txt"
    L += (run_log.read_text(encoding="utf-8").splitlines() if run_log.exists()
          else ["  (lvh_run_log.txt not found)"])

    # ---- 12. files
    L += section("12. NEW FILES")
    L += [f"Aggregate results ({len(AGGREGATE_FILES)} files, each with a matching .txt note):", ""]
    L += [f"  {p}" + ("" if (cfg.ROOT / p).exists() else "   [not written]")
          for p in AGGREGATE_FILES]
    L += ["", f"Per-ECG or per-patient data ({len(PER_ECG_FILES)} files), never committed:", ""]
    L += [f"  {p}" + ("" if (cfg.ROOT / p).exists() else "   [not written]")
          for p in PER_ECG_FILES]
    L += ["", "Scripts and settings added: scripts/15_lvh_cohort.py, scripts/16_lvh_xgboost.py, "
          "scripts/17_lvh_cnn.py, scripts/18_lvh_agreement.py, "
          "scripts/19_lvh_gee_sensitivity.py, scripts/20_lvh_run_all.py, "
          "scripts/21_lvh_report.py, config.py section 21, and statsmodels pinned in "
          "requirements.txt.",
          "", "The .gitignore patterns are not changed by any LVH script; the split above is "
          "listed so Pauleen can choose them."]

    text = "\n".join(L) + "\n"
    REPORT.write_text(text, encoding="utf-8")
    print(f"{SCRIPT}: wrote {REPORT.relative_to(cfg.ROOT).as_posix()} "
          f"({text.count(chr(10))} lines) at {datetime.datetime.now():%Y-%m-%d %H:%M:%S}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-keep-awake", action="store_true")
    a = ap.parse_args()
    if a.no_keep_awake:
        main()
    else:
        with boot.KeepAwake():
            main()
