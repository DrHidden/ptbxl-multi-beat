"""Run 2, Layer 2, descriptive: NORM and a disease class called on the same fold 10 ECG.

Purpose : counts the fold 10 ECGs on which NORM and at least one disease class (MI, STTC, CD, HYP)
          are both positive: for each Layer 2 model at its saved fold 9 thresholds, and in the
          cardiologist labels. README.md quotes these counts; this file is their source.
Inputs  : fold10_predictions.csv and thresholds.csv of each model in config.CONTRA_MODELS, and
          results/layer2/threshold_metrics_overall.csv (written by 22) for the check below.
Outputs : in config.CONTRA_OUTPUT_DIR (results/layer2/): norm_contradictions.csv and its .txt note.
          Stops if either already exists.
Usage   : .venv\\Scripts\\python.exe scripts/26_norm_contradictions.py
Rules   : - Settings come from scripts/config.py section 28 (and 19, 23 for the shared names).
          - Fold 10 is read, never re-evaluated: the probabilities are the saved predictions and the
            thresholds are read from thresholds.csv, never recomputed (CLAUDE.md: fold 10 is
            evaluated once per model; thresholds are set on fold 9 only, config.THRESHOLD_RULE).
          - A class is called when its probability is at or above its threshold, the same rule as
            22_threshold_metrics.py l.151 to 158 (config.THRESH_CALL_IS_GREATER_EQUAL).
          - Check before writing: each model's count of ECGs called NORM must equal TP + FP for NORM
            in threshold_metrics_overall.csv, and the label columns of every model's predictions file
            must be identical, or the run stops.
          - Counts only. No per-ECG row is written or printed.
"""
import datetime
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg

SCRIPT = "scripts/26_norm_contradictions.py"
OUT = cfg.CONTRA_OUTPUT_DIR
NORM = cfg.CONTRA_NORMAL_CLASS
DISEASE = list(cfg.CONTRA_DISEASE_CLASSES)


class ContraError(Exception):
    pass


def fail(msg):
    raise ContraError(f"{SCRIPT}: {msg}")


# ---------------------------------------------------------------- step 0: never overwrite
def check_targets(folder=OUT):
    for t in cfg.CONTRA_TARGETS:
        if (folder / t).exists():
            fail(f"{cfg.repo_path(folder / t)} already exists; not overwritten")


# ---------------------------------------------------------------- step 1: calls from the saved thresholds
def model_calls(name, folder):
    pred_p = folder / f"fold{cfg.CONTRA_FOLD}_predictions.csv"
    thr_p = folder / cfg.THRESH_THRESHOLD_FILE
    for p in (pred_p, thr_p):
        if not p.exists():
            fail(f"missing {cfg.repo_path(p)}")
    pred = pd.read_csv(pred_p, float_precision="round_trip")
    thr = pd.read_csv(thr_p, float_precision="round_trip").set_index("superclass")
    if set(thr.index) != set(cfg.OUTCOMES):
        fail(f"{cfg.repo_path(thr_p)}: thresholds for {sorted(thr.index)}, expected {cfg.OUTCOMES}")
    if not cfg.THRESH_CALL_IS_GREATER_EQUAL:
        fail("only the 'at or above the threshold' call rule is supported")
    calls = pd.DataFrame({c: (pred[f"prob_{c}"].to_numpy() >= float(thr.loc[c, cfg.THRESH_THRESHOLD_COLUMN]))
                          .astype(int) for c in cfg.OUTCOMES})
    return pred, calls


def count(table):
    # NORM positive and at least one disease class positive, on the same ECG.
    both = (table[NORM] == 1) & (table[DISEASE].sum(axis=1) > 0)
    return int(both.sum()), int((table[NORM] == 1).sum())


# ---------------------------------------------------------------- main
def main():
    started = datetime.datetime.now()
    check_targets()
    overall = pd.read_csv(cfg.THRESH_OUTPUT_DIR / "threshold_metrics_overall.csv")
    rows, labels, checks = [], None, []
    for name, folder in cfg.CONTRA_MODELS:
        pred, calls = model_calls(name, folder)
        lab = pred[cfg.OUTCOMES].astype(int).reset_index(drop=True)
        if labels is None:
            labels, n_ecgs = lab, len(pred)
        elif not lab.equals(labels):
            fail(f"{name}: the label columns differ from those of {cfg.CONTRA_MODELS[0][0]}")
        n_both, n_norm = count(calls)
        # Check: the NORM calls made here must be the ones 22 counted (TP + FP for NORM).
        r = overall[(overall.model == name) & (overall["class"] == NORM)]
        if len(r) != 1 or int(r.TP.iloc[0] + r.FP.iloc[0]) != n_norm:
            fail(f"{name}: {n_norm} ECGs called {NORM} here, but threshold_metrics_overall.csv has "
                 f"TP + FP = {int(r.TP.iloc[0] + r.FP.iloc[0]) if len(r) == 1 else 'no row'}")
        checks.append(f"  {name}: {n_norm} ECGs called {NORM}, equal to TP + FP in "
                      f"threshold_metrics_overall.csv (PASS)")
        rows.append({"source": name, "n_ecgs": len(pred), "n_norm_positive": n_norm,
                     "n_norm_and_disease": n_both, "share_norm_and_disease": n_both / len(pred)})
    n_both, n_norm = count(labels)
    rows.append({"source": cfg.CONTRA_LABEL_SOURCE, "n_ecgs": n_ecgs, "n_norm_positive": n_norm,
                 "n_norm_and_disease": n_both, "share_norm_and_disease": n_both / n_ecgs})
    checks.append(f"  label columns identical across {', '.join(m for m, _ in cfg.CONTRA_MODELS)} (PASS)")
    table = pd.DataFrame(rows)

    OUT.mkdir(parents=True, exist_ok=True)
    csv = OUT / cfg.CONTRA_CSV
    table.to_csv(csv, index=False)
    note = [
        csv.name,
        f"Built: {started:%Y-%m-%d %H:%M:%S} by {SCRIPT}",
        "",
        f"WHAT IT IS: fold {cfg.CONTRA_FOLD} ECGs on which {NORM} and at least one disease class "
        f"({', '.join(DISEASE)}) are both positive. One row per model, called at its saved fold "
        f"{cfg.VALIDATION_FOLD} thresholds, and one row for the {cfg.CONTRA_LABEL_SOURCE}' labels. "
        "Descriptive. Counts only, no per-ECG row.",
        "",
        f"ROWS: {len(table)} (excluding the header). COLUMNS:",
        "  source: the model, or the cardiologist labels",
        f"  n_ecgs: fold {cfg.CONTRA_FOLD} ECGs",
        f"  n_norm_positive: ECGs with {NORM} positive",
        f"  n_norm_and_disease: ECGs with {NORM} positive and at least one disease class positive",
        "  share_norm_and_disease: n_norm_and_disease / n_ecgs (unrounded)",
        "",
        "RESULTS",
    ] + [f"  {r.source}: {r.n_norm_and_disease} of {r.n_ecgs} ({100 * r.share_norm_and_disease:.1f}%)"
         for r in table.itertuples()] + [
        "",
        "CHECKS",
    ] + checks + [
        "",
        "SETTINGS (scripts/config.py section 28)",
        f"  Models and folders: {[(m, cfg.repo_path(f)) for m, f in cfg.CONTRA_MODELS]}",
        f"  Thresholds: {cfg.THRESH_THRESHOLD_FILE}, column '{cfg.THRESH_THRESHOLD_COLUMN}', set on fold "
        f"{cfg.VALIDATION_FOLD} by {cfg.THRESHOLD_RULE}; called when the probability is at or above it",
    ]
    csv.with_suffix(".txt").write_text("\n".join(note) + "\n", encoding="utf-8")
    print("\n".join(note))


if __name__ == "__main__":
    main()
