#!/usr/bin/env python3
"""Prepare the PTB-XL Run 1 and Run 2 cohorts and the 12SL feature list.

Purpose : builds the five outcome labels, applies the exclusion rules, joins the
          12SL features, and writes the cohort files, the feature list, and their notes.
Inputs  : PTB-XL 1.0.3 ptbxl_database.csv and scp_statements.csv;
          PTB-XL feature dataset 1.0.1 features/12sl_features.csv.
          Every path, list and number comes from scripts/config.py.
Outputs : run1_sanity_check.csv and .txt, run2.csv and .txt,
          features_12sl.csv and .txt. Default folder: config.OUTPUT_DIR.
          Nothing is written unless every check passes.
Usage   : python scripts/01_prepare_data.py [--out-dir FOLDER]
"""
import argparse
import ast
import datetime
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config as cfg  # all settings; this script defines none of its own


class PrepError(Exception):
    pass


def fail(msg):
    raise PrepError(msg)


# ---------------------------------------------------------------- helpers
def is_blank(series):
    # Blank = missing (NaN) or whitespace only.
    return series.isna() | (series.astype(str).str.strip() == "")


def sha256(path):
    # Hash in 1 MB chunks so the 93 MB file is not loaded whole.
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_hash(sums_file, rel):
    # Find this file's line in the dataset's SHA256SUMS.txt (for the checksum check).
    if not sums_file.exists():
        return None
    for line in sums_file.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[1].lstrip("*./").replace("\\", "/") == rel:
            return parts[0].lower()
    return None


def describe_input(path, sums_file, rel):
    # Record size, hash and checksum status for the notes.
    if not path.exists():
        fail(f"Input missing: {path}")
    digest = sha256(path)
    exp = expected_hash(sums_file, rel)
    if exp is None:
        status = "no entry found in SHA256SUMS.txt"
    else:
        status = "matches SHA256SUMS.txt" if exp == digest else f"MISMATCH with SHA256SUMS.txt ({exp})"
    return {"path": str(path), "bytes": os.path.getsize(path), "sha256": digest, "checksum": status}


def pct(n, d):
    return f"{100.0 * n / d:.2f}" if d else "NA"


def table(rows, headers):
    # Plain-text table with aligned columns.
    cols = list(zip(headers, *rows)) if rows else [[h] for h in headers]
    widths = [max(len(str(x)) for x in col) for col in cols]
    lines = ["  ".join(str(h).ljust(w) for h, w in zip(headers, widths))]
    lines.append("  ".join("-" * w for w in widths))
    for r in rows:
        lines.append("  ".join(str(x).ljust(w) for x, w in zip(r, widths)))
    return "\n".join(lines)


def counts(df):
    # (ECG count, patient count) for a cohort.
    return len(df), df[cfg.PATIENT_COLUMN].nunique()


steps = []


def record(name, before, after, detail=""):
    # Log one rule with its counts before and after.
    steps.append({"name": name,
                  "ecg_before": before[0], "pat_before": before[1],
                  "ecg_after": after[0], "pat_after": after[1],
                  "detail": detail})


def steps_text():
    out = []
    for i, s in enumerate(steps):
        removed_e = s["ecg_before"] - s["ecg_after"]
        removed_p = s["pat_before"] - s["pat_after"]
        out.append(
            f"{i}. {s['name']}\n"
            f"   ECGs:     {s['ecg_before']} -> {s['ecg_after']} (removed {removed_e})\n"
            f"   Patients: {s['pat_before']} -> {s['pat_after']} (removed {removed_p})"
            + (f"\n   Detail: {s['detail']}" if s["detail"] else "")
        )
    return "\n".join(out)


# ---------------------------------------------------------------- labels
def build_label_map(scp):
    # Map each diagnostic statement code to its outcome superclass.
    scp_all = set(scp.index)
    diag = scp[scp["diagnostic"] == cfg.DIAGNOSTIC_FLAG]
    code_map = {}
    for code, row in diag.iterrows():
        cls = row["diagnostic_class"]
        if pd.isna(cls) or cls not in cfg.OUTCOMES:
            fail(f"Diagnostic statement {code} has unexpected diagnostic_class {cls!r}")
        code_map[code] = cls
    return scp_all, code_map


def superclasses_for(codes_str, scp_all, code_map, unknown):
    # Superclasses for one ECG. Likelihood is ignored (Wagner et al. 2020 Fig 7).
    found = set()
    for code in ast.literal_eval(codes_str).keys():
        if code not in scp_all:
            unknown.add(code)
            continue
        if code in code_map:
            found.add(code_map[code])
    return found


# ---------------------------------------------------------------- notes text
SEX_TEXT = f"0 = {cfg.SEX_CODING[0]}, 1 = {cfg.SEX_CODING[1]}"
BAND_LABELS = [label for label, _ in cfg.AGE_BANDS]
BAND_EDGES = [-np.inf] + [upper for _, upper in cfg.AGE_BANDS if upper is not None] + [np.inf]

# Wording kept exactly as in the earlier notes (checked by the before/after comparison).
COLUMN_DESC = {
    "ecg_id": "ECG record identifier (PTB-XL).",
    "patient_id": "Patient identifier (PTB-XL).",
    "strat_fold": "Stratified cross-validation fold, 1 to 10 (PTB-XL).",
    "sex": "Sex: 0 = male, 1 = female (Wagner et al. 2020, Table 2, General Metadata, p. 6).",
    "age": "Age in years as in ptbxl_database.csv (Run 1: raw; Run 2: after recode).",
    "age_recoded": "Run 2 only: 1 if the original age was 300 and was recoded to 90, else 0.",
    "age_band": "Run 2 only: 18 to 39, 40 to 60 (60 included), 61 to 75, over 75.",
    "noise_flag": "Run 2 only: 1 if any of static_noise, burst_noise, baseline_drift, "
                  "electrodes_problems is non-empty, else 0.",
    "filename_lr": "Path stem of the 100 Hz record (PTB-XL).",
    "NORM": "1 if any diagnostic statement maps to superclass NORM (Wagner et al. 2020 Fig 7), else 0.",
    "MI": "1 if any diagnostic statement maps to superclass MI, else 0.",
    "STTC": "1 if any diagnostic statement maps to superclass STTC, else 0.",
    "CD": "1 if any diagnostic statement maps to superclass CD, else 0.",
    "HYP": "1 if any diagnostic statement maps to superclass HYP, else 0.",
}


def columns_text(cols, feature_cols):
    lines = []
    for c in cols:
        if c in COLUMN_DESC:
            lines.append(f"{c}: {COLUMN_DESC[c]}")
    if feature_cols:
        lines.append(f"{feature_cols[0]} ... {feature_cols[-1]} ({len(feature_cols)} columns): "
                     "12SL features from features/12sl_features.csv (feature dataset 1.0.1), "
                     f"excluding ecg_id and the {cfg.N_DROPPED} dropped columns. "
                     "Used as-is; not scaled or imputed.")
    return "\n".join(lines)


def header_block(title, output_name, inputs, started):
    # Title, output, run date, inputs with hashes, and the sex coding.
    lines = [
        f"{title}",
        f"Output file: {OUTPUT_LABEL}/{output_name}",
        f"Date run: {started.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Script: scripts/01_prepare_data.py (pandas {pd.__version__}, numpy {np.__version__})",
        "",
        "INPUT FILES AND VERSIONS",
    ]
    for label, info in inputs:
        lines += [
            f"- {label}",
            f"    path: {info['path']}",
            f"    size: {info['bytes']} bytes",
            f"    sha256: {info['sha256']}",
            f"    checksum: {info['checksum']}",
        ]
    lines += [
        "    PTB-XL database version: 1.0.3 (folder name; ptbxl_database.csv, scp_statements.csv)",
        "    Feature dataset version: 1.0.1 (folder name; 12sl_features.csv)",
        "",
        f"SEX CODING: {SEX_TEXT} (Wagner et al. 2020, Table 2, General Metadata, p. 6).",
        "",
    ]
    return lines


def build_notes_run1(started, inputs, final, fold_rows, prev_rows, cols):
    lines = header_block("Run 1 sanity check (replicates Strodthoff et al. 2021, plain 1D CNN)",
                         "run1_sanity_check.csv", inputs, started)
    lines += ["RULES APPLIED (in order)", steps_text(), ""]
    lines += ["COLUMNS", columns_text(cols, []), ""]
    lines += ["FINAL COUNTS", f"ECGs: {final[0]}", f"Patients: {final[1]}", ""]
    lines += ["ECGs PER FOLD", table(fold_rows, ["strat_fold", "ECGs"]), ""]
    lines += ["SUPERCLASS PREVALENCE (of final ECGs)", table(prev_rows, ["superclass", "ECGs", "percent"]), ""]
    return "\n".join(lines) + "\n"


def build_notes_run2(started, inputs, final, fold_rows, prev_rows, cols, feature_cols,
                     sex_rows, band_rows, noise_overall, noise_by_sex, noise_by_band,
                     field_rows, extra_lines):
    lines = header_block("Run 2 (main analysis, all four models)", "run2.csv", inputs, started)
    lines += ["RULES APPLIED (in order)", steps_text(), ""]
    lines += extra_lines + [""]
    lines += ["COLUMNS", columns_text(cols, feature_cols), ""]
    lines += ["FINAL COUNTS", f"ECGs: {final[0]}", f"Patients: {final[1]}", ""]
    lines += ["ECGs PER FOLD", table(fold_rows, ["strat_fold", "ECGs"]), ""]
    lines += ["SUPERCLASS PREVALENCE (of final ECGs)", table(prev_rows, ["superclass", "ECGs", "percent"]), ""]
    lines += [f"ECG COUNTS BY SEX ({SEX_TEXT})", table(sex_rows, ["sex", "ECGs", "percent"]), ""]
    lines += ["ECG COUNTS BY AGE BAND", table(band_rows, ["age_band", "ECGs", "percent"]), ""]
    lines += ["NOISE_FLAG RATE (descriptive only; no ECG excluded for noise)",
              f"Overall noise_flag = 1: {noise_overall[0]} of {noise_overall[1]} ({noise_overall[2]}%)", ""]
    lines += ["noise_flag BY SEX", table(noise_by_sex, ["sex", "flagged", "ECGs", "percent"]), ""]
    lines += ["noise_flag BY AGE BAND", table(noise_by_band, ["age_band", "flagged", "ECGs", "percent"]), ""]
    lines += ["EACH NOISE FIELD: non-empty count and rate (overall, by sex, by age band)"]
    for field, overall, by_sex, by_band in field_rows:
        lines += [f"\n{field}: overall {overall[0]} of {overall[1]} ({overall[2]}%)",
                  "  by sex:", table(by_sex, ["sex", "non-empty", "ECGs", "percent"]),
                  "  by age band:", table(by_band, ["age_band", "non-empty", "ECGs", "percent"])]
    lines.append("")
    return "\n".join(lines) + "\n"


def build_notes_features(started, inputs, counts_dict):
    # Notes for features_12sl.csv: what it is, its source, how it was built, and the counts.
    src = inputs[2][1]
    lines = [
        "12SL feature list used by the models",
        "Output files: features_12sl.csv, features_12sl.txt",
        f"Output file: {OUTPUT_LABEL}/features_12sl.csv",
        f"Date run: {started.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "WHAT THE FILE IS",
        "features_12sl.csv has one row per 12SL feature column in the source file, excluding ecg_id.",
        "Columns: feature_name; used_in_models (yes/no); in_baseline (yes for the baseline features);",
        "reason_if_not_used (filled only for dropped columns).",
        "",
        "SOURCE",
        "File: features/12sl_features.csv, PTB-XL comprehensive 12SL feature dataset, version 1.0.1",
        f"Path: {src['path']}",
        f"Size: {src['bytes']} bytes",
        f"sha256: {src['sha256']}",
        f"Checksum: {src['checksum']}",
        "",
        "HOW THE LIST WAS BUILT (scripts/config.py)",
        "Used features = 12SL columns minus ecg_id and DROPPED.",
        f"Dropped: {', '.join(cfg.DROPPED)}.",
        f"Reason: {cfg.DROP_REASON}.",
        f"Baseline features: {', '.join(cfg.BASELINE_FEATURES)}.",
        "",
        "COUNTS",
        f"12SL columns, excluding ecg_id: {counts_dict['total']}",
        f"Used in models (used_in_models = yes): {counts_dict['used']}",
        f"Dropped (used_in_models = no): {counts_dict['dropped']}",
        f"Baseline (in_baseline = yes): {counts_dict['baseline']}",
        "",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main
OUTPUT_LABEL = ""  # set in main() from config.OUTPUT_DIR, so notes always name the project folder


def main(out_dir):
    global OUTPUT_LABEL
    # Notes name the project output folder from config, even when writing elsewhere.
    OUTPUT_LABEL = cfg.OUTPUT_DIR.relative_to(cfg.ROOT).as_posix()
    started = datetime.datetime.now()

    # 1. Inputs: sizes, hashes and checksum status.
    inputs = [
        ("ptbxl_database.csv", describe_input(cfg.DATABASE_CSV, cfg.PTBXL_SHA256SUMS, "ptbxl_database.csv")),
        ("scp_statements.csv", describe_input(cfg.SCP_STATEMENTS_CSV, cfg.PTBXL_SHA256SUMS, "scp_statements.csv")),
        ("12sl_features.csv", describe_input(cfg.FEATURES_12SL_CSV, cfg.FEATURES_SHA256SUMS,
                                             "features/12sl_features.csv")),
    ]

    # 2. Load the database and the diagnostic statement table.
    db = pd.read_csv(cfg.DATABASE_CSV, dtype={cfg.ID_COLUMN: "int64", cfg.PATIENT_COLUMN: "int64",
                                              cfg.PACEMAKER_COLUMN: str, cfg.FILENAME_COLUMN: str,
                                              "scp_codes": str})
    scp = pd.read_csv(cfg.SCP_STATEMENTS_CSV, index_col=0)
    scp_all, code_map = build_label_map(scp)

    # 3. Outcome labels: one 0/1 column per superclass.
    unknown = set()
    sup_sets = db["scp_codes"].map(lambda s: superclasses_for(s, scp_all, code_map, unknown))
    if unknown:
        fail(f"scp_codes contain codes not in scp_statements.csv: {sorted(unknown)}")
    for c in cfg.OUTCOMES:
        db[c] = sup_sets.map(lambda s, c=c: int(c in s))
    db["n_super"] = db[cfg.OUTCOMES].sum(axis=1)

    base = counts(db)

    # 4. Run 1: keep records with at least one superclass.
    run1 = db[db["n_super"] > 0].copy()
    record("Start: all records in ptbxl_database.csv", base, base)
    record("Run 1: exclude records with no diagnostic superclass (ages and pacemaker ECGs kept)",
           base, counts(run1),
           detail=f"records with >=1 superclass: {len(run1)}; with none: {len(db) - len(run1)}")
    run1_cols = [cfg.ID_COLUMN, cfg.PATIENT_COLUMN, cfg.FOLD_COLUMN, cfg.SEX_COLUMN, cfg.AGE_COLUMN,
                 cfg.FILENAME_COLUMN] + cfg.OUTCOMES
    run1_out = run1[run1_cols].copy()

    # 5. Run 2: start from the Run 1 cohort.
    c = run1.copy()
    # Flag and recode age 300 (stored as ages over 89).
    c["age_recoded"] = (c[cfg.AGE_COLUMN] == cfg.AGE_300_CODE).astype(int)
    n_recoded = int(c["age_recoded"].sum())
    before = counts(c)
    c.loc[c["age_recoded"] == 1, cfg.AGE_COLUMN] = cfg.AGE_300_RECODE
    record(f"Run 2: recode age {cfg.AGE_300_CODE} to {cfg.AGE_300_RECODE} "
           f"(age_recoded = 1 for these)", before, counts(c), detail=f"recoded: {n_recoded}")

    # Exclude pacemaker ECGs (any non-empty pacemaker value): paced rhythms make QRS and ST morphology uninterpretable.
    before = counts(c)
    pace = ~is_blank(c[cfg.PACEMAKER_COLUMN])
    c = c[~pace].copy()
    record("Run 2: exclude pacemaker ECGs (non-empty pacemaker field)", before, counts(c),
           detail=f"excluded: {int(pace.sum())}")

    # Exclude under-18s: pediatric ECGs differ from adults' (Mayourian et al., Circulation 2024).
    before = counts(c)
    young = c[cfg.AGE_COLUMN] < cfg.MIN_AGE
    c = c[~young].copy()
    record(f"Run 2: exclude ECGs with age < {cfg.MIN_AGE}", before, counts(c),
           detail=f"excluded: {int(young.sum())}")

    # 6. Join the 12SL features on ecg_id, with checks.
    feat = pd.read_csv(cfg.FEATURES_12SL_CSV)
    if cfg.ID_COLUMN not in feat.columns:
        fail("12sl_features.csv has no ecg_id column")
    if feat[cfg.ID_COLUMN].duplicated().any():
        fail("12sl_features.csv has duplicate ecg_id values")
    missing = set(c[cfg.ID_COLUMN]) - set(feat[cfg.ID_COLUMN])
    if missing:
        fail(f"{len(missing)} Run 2 ecg_id values are missing from 12sl_features.csv "
             f"(first 10: {sorted(missing)[:10]})")
    n12 = len(feat)
    feat = feat[feat[cfg.ID_COLUMN].isin(c[cfg.ID_COLUMN])]  # keep only cohort rows
    before = counts(c)
    c = c.merge(feat, on=cfg.ID_COLUMN, how="left", validate="one_to_one")
    record("Run 2: join 12sl_features.csv on ecg_id (no ECG removed)", before, counts(c),
           detail=f"12SL rows in file: {n12}; rows matched to Run 2 cohort: {len(feat)}; "
                  f"Run 2 ecg_id missing from 12SL: 0")

    # 7. Drop the six columns (config.DROPPED).
    record(f"Run 2: drop {cfg.N_DROPPED} 12SL columns (no ECG removed)", counts(c), counts(c),
           detail=", ".join(cfg.DROPPED))
    c = c.drop(columns=cfg.DROPPED)
    feature_cols = cfg.FEATURES  # already checked in config.py: N_FEATURES names
    if len(feature_cols) != cfg.N_FEATURES or any(f not in c.columns for f in feature_cols):
        fail(f"Feature columns missing from the merged table or not {cfg.N_FEATURES} ({len(feature_cols)})")

    # Exclude ECGs with an empty axis value (config.AXIS_COLUMNS): an empty axis value cannot be used as a model input.
    before = counts(c)
    axis_empty = c[cfg.AXIS_COLUMNS].isna().any(axis=1)
    c = c[~axis_empty].copy()
    record(f"Run 2: exclude ECGs with empty {' or '.join(cfg.AXIS_COLUMNS)}",
           before, counts(c), detail=f"excluded: {int(axis_empty.sum())}")

    # 8. Checks after exclusion: no missing values, exact feature count.
    na_cols = [col for col in feature_cols if c[col].isna().any()]
    if na_cols:
        fail(f"12SL feature columns still contain missing values after axis exclusion: {na_cols}")
    record("Run 2: check no missing values in 12SL feature columns (no ECG removed)",
           counts(c), counts(c), detail="passed")
    record(f"Run 2: check 12SL feature column count = {cfg.N_FEATURES} (no ECG removed)",
           counts(c), counts(c), detail=f"feature columns: {len(feature_cols)}")

    non_numeric = [col for col in feature_cols if not pd.api.types.is_numeric_dtype(c[col])]
    if non_numeric:
        fail(f"Non-numeric 12SL feature columns: {non_numeric}")

    # 9. Bookkeeping columns.
    if not set(c[cfg.SEX_COLUMN].unique()) <= set(cfg.SEX_CODING):
        fail(f"Unexpected sex values: {sorted(c[cfg.SEX_COLUMN].unique())}")
    non_int_age = int((c[cfg.AGE_COLUMN] % 1 != 0).sum())
    c[cfg.AGE_COLUMN] = c[cfg.AGE_COLUMN].round().astype("int64")
    c["age_band"] = pd.cut(c[cfg.AGE_COLUMN], bins=BAND_EDGES, labels=BAND_LABELS, right=True).astype(str)
    noise_any = np.zeros(len(c), dtype=bool)
    for col in cfg.NOISE_FIELDS:
        noise_any |= (~is_blank(c[col])).to_numpy()
    c["noise_flag"] = noise_any.astype(int)
    c[cfg.SEX_COLUMN] = c[cfg.SEX_COLUMN].astype("int64")
    c[cfg.PATIENT_COLUMN] = c[cfg.PATIENT_COLUMN].astype("int64")
    c[cfg.FOLD_COLUMN] = c[cfg.FOLD_COLUMN].astype("int64")
    c["age_recoded"] = c["age_recoded"].astype("int64")
    c[cfg.AGE_COLUMN] = c[cfg.AGE_COLUMN].astype("int64")

    run2_cols = [cfg.ID_COLUMN, cfg.PATIENT_COLUMN, cfg.FOLD_COLUMN, cfg.SEX_COLUMN, cfg.AGE_COLUMN,
                 "age_recoded", "age_band", "noise_flag", cfg.FILENAME_COLUMN] + cfg.OUTCOMES + feature_cols
    run2_out = c[run2_cols]
    final2 = counts(c)

    # 10. Statistics for the notes.
    def fold_rows(df):
        vc = df[cfg.FOLD_COLUMN].value_counts()
        return [(f, int(vc.get(f, 0))) for f in cfg.ALL_FOLDS]

    def prev_rows(df):
        n = len(df)
        return [(s, int(df[s].sum()), pct(int(df[s].sum()), n)) for s in cfg.OUTCOMES]

    def sex_rows(df):
        n = len(df)
        vc = df[cfg.SEX_COLUMN].value_counts()
        return [(k, int(vc.get(k, 0)), pct(int(vc.get(k, 0)), n)) for k in cfg.SEX_CODING]

    def band_rows(df):
        n = len(df)
        vc = df["age_band"].value_counts()
        return [(b, int(vc.get(b, 0)), pct(int(vc.get(b, 0)), n)) for b in BAND_LABELS]

    def flag_rows(df, col):
        out = []
        if col == cfg.SEX_COLUMN:
            groups = [(k, df[df[col] == k]) for k in cfg.SEX_CODING]
        else:
            groups = [(b, df[df["age_band"] == b]) for b in BAND_LABELS]
        for key, grp in groups:
            f = int(grp["noise_flag"].sum())
            out.append((key, f, len(grp), pct(f, len(grp))))
        return out

    def field_group_rows(df, field, col):
        out = []
        keys = list(cfg.SEX_CODING) if col == cfg.SEX_COLUMN else BAND_LABELS
        for key in keys:
            grp = df[df[col] == key]
            ne = int((~is_blank(grp[field])).sum())
            out.append((key, ne, len(grp), pct(ne, len(grp))))
        return out

    n2 = final2[0]
    f_overall = int(c["noise_flag"].sum())
    noise_overall = (f_overall, n2, pct(f_overall, n2))
    field_info = []
    for field in cfg.NOISE_FIELDS:
        ne = int((~is_blank(c[field])).sum())
        field_info.append((field, (ne, n2, pct(ne, n2)),
                           field_group_rows(c, field, cfg.SEX_COLUMN),
                           field_group_rows(c, field, "age_band")))

    extra = [
        "NOTES ON AGE",
        f"Non-integer ages found after recode (rounded to integers for output): {non_int_age}",
        "Age band thresholds applied to integer age: "
        + "; ".join(f"<= {upper} -> {label}" for label, upper in cfg.AGE_BANDS if upper is not None)
        + f"; > {cfg.AGE_BANDS[-2][1]} -> {cfg.AGE_BANDS[-1][0]}.",
    ]

    # Feature list file: one row per 12SL column except ecg_id, with checks.
    feat_rows = []
    for name in cfg.ALL_12SL_COLUMNS:
        if name == cfg.ID_COLUMN:
            continue
        used = name in cfg.FEATURES
        feat_rows.append({
            "feature_name": name,
            "used_in_models": "yes" if used else "no",
            "in_baseline": "yes" if name in cfg.BASELINE_FEATURES else "no",
            "reason_if_not_used": cfg.DROP_REASON if name in cfg.DROPPED else "",
        })
    feat_df = pd.DataFrame(feat_rows)
    n_used = int((feat_df["used_in_models"] == "yes").sum())
    n_dropped = int((feat_df["used_in_models"] == "no").sum())
    n_baseline = int((feat_df["in_baseline"] == "yes").sum())
    if (len(feat_df) != cfg.TOTAL_12SL_COLUMNS or n_used != cfg.N_FEATURES
            or n_dropped != cfg.N_DROPPED or n_baseline != cfg.N_BASELINE):
        fail(f"features_12sl check failed: rows={len(feat_df)}, used={n_used}, "
             f"dropped={n_dropped}, baseline={n_baseline}; expected {cfg.TOTAL_12SL_COLUMNS}, "
             f"{cfg.N_FEATURES}, {cfg.N_DROPPED}, {cfg.N_BASELINE}")
    feat_counts = {"total": len(feat_df), "used": n_used, "dropped": n_dropped, "baseline": n_baseline}

    run1_final = counts(run1)
    run1_notes = build_notes_run1(started, inputs, run1_final, fold_rows(run1), prev_rows(run1), run1_cols)
    run2_notes = build_notes_run2(started, inputs, final2, fold_rows(c), prev_rows(c), run2_cols,
                                  feature_cols, sex_rows(c), band_rows(c), noise_overall,
                                  flag_rows(c, cfg.SEX_COLUMN), flag_rows(c, "age_band"),
                                  field_info, extra)
    feat_notes = build_notes_features(started, inputs, feat_counts)

    # 11. Write everything at once (reached only if every check passed).
    out_dir.mkdir(parents=True, exist_ok=True)
    run1_out.to_csv(out_dir / "run1_sanity_check.csv", index=False)
    (out_dir / "run1_sanity_check.txt").write_text(run1_notes, encoding="utf-8")
    run2_out.to_csv(out_dir / "run2.csv", index=False)
    (out_dir / "run2.txt").write_text(run2_notes, encoding="utf-8")
    feat_df.to_csv(out_dir / "features_12sl.csv", index=False)
    (out_dir / "features_12sl.txt").write_text(feat_notes, encoding="utf-8")

    print(f"Run 1: {run1_final[0]} ECGs, {run1_final[1]} patients")
    print(f"Run 2: {final2[0]} ECGs, {final2[1]} patients, {len(feature_cols)} feature columns")
    print("Wrote:")
    for name in ["run1_sanity_check.csv", "run1_sanity_check.txt", "run2.csv", "run2.txt",
                 "features_12sl.csv", "features_12sl.txt"]:
        print(f"  {out_dir / name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PTB-XL cohort preparation")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="output folder (default: config.OUTPUT_DIR)")
    args = parser.parse_args()
    try:
        main(args.out_dir if args.out_dir else cfg.OUTPUT_DIR)
    except PrepError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
