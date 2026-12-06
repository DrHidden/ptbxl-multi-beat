#!/usr/bin/env python3
"""Run 2: combined ROC and precision-recall figures per model, fold 10.

Purpose : one ROC figure and one PR figure per model in config.CURVE_MODELS, each with the 5 class
          curves. Reads only the existing fold10_predictions.csv and metrics_fold10.csv of each model;
          nothing is refitted or re-thresholded. Every AUROC and AUPRC printed on a figure must equal
          that model's metrics_fold10.csv to full precision; stop otherwise, before writing anything.
Inputs  : <folder>/fold10_predictions.csv and <folder>/metrics_fold10.csv for each (model, folder)
          in config.CURVE_MODELS. Settings from scripts/config.py (sections 4 and 14).
Outputs : config.FIGURES_DIR (results/figures/): roc_<model>_fold10.png, pr_<model>_fold10.png,
          each with a .txt note. Stops if any target PNG already exists.
Usage   : .venv\\Scripts\\python.exe scripts/07_combined_curves.py [--only MODEL]
          --only MODEL: every model is still loaded and checked (ecg_id sets, every printed value vs
          metrics_fold10.csv), but only MODEL's two figures are written, and only those must not exist.
"""
import datetime
import sys

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

import config as cfg  # all settings; this script defines none of its own

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCRIPT = "scripts/07_combined_curves.py"
OUT = cfg.FIGURES_DIR
PROB_COLUMNS = [f"prob_{c}" for c in cfg.OUTCOMES]

# Plot colours: dataviz skill reference palette (same as 04_run2_lasso.py); class colours from config.
PLOT_SURFACE = "#fcfcfb"
PLOT_TEXT = "#0b0b0b"
PLOT_TEXT_2 = "#52514e"
PLOT_GRID = "#e4e3df"


class CurveError(Exception):
    pass


def fail(msg):
    raise CurveError(msg)


def load_model(name, folder):
    pred_path, met_path = folder / "fold10_predictions.csv", folder / "metrics_fold10.csv"
    for p in (pred_path, met_path):
        if not p.exists():
            fail(f"{name}: missing {p}")
    pred = pd.read_csv(pred_path, float_precision="round_trip")
    met = pd.read_csv(met_path, float_precision="round_trip").set_index("superclass")
    need = [cfg.ID_COLUMN] + cfg.OUTCOMES + PROB_COLUMNS
    missing = [c for c in need if c not in pred.columns]
    if missing:
        fail(f"{name}: fold10_predictions.csv lacks {missing}")
    if pred[need].isna().any().any():
        fail(f"{name}: missing values in fold10_predictions.csv")
    if list(met.index) != cfg.OUTCOMES + ["macro"]:
        fail(f"{name}: metrics_fold10.csv rows {list(met.index)}")
    return pred, met


def compute(pred):
    # Same functions and macro definition as metrics_table in 03/04/05/08: sklearn per class,
    # macro = pandas mean of the 5 class values (unweighted).
    rows = {}
    for c in cfg.OUTCOMES:
        y = pred[c].to_numpy()
        p = pred[f"prob_{c}"].to_numpy()
        rows[c] = {"AUROC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p),
                   "prevalence": float(y.mean()), "n": len(y), "positives": int(y.sum())}
    t = pd.DataFrame(rows).T
    rows["macro"] = {"AUROC": pd.Series([rows[c]["AUROC"] for c in cfg.OUTCOMES]).mean(),
                     "AUPRC": pd.Series([rows[c]["AUPRC"] for c in cfg.OUTCOMES]).mean()}
    return rows


def check(name, vals, met):
    # Full-precision equality with metrics_fold10.csv, and the printed 3-decimal text made from it.
    lines, ok = [], True
    for c in cfg.OUTCOMES + ["macro"]:
        for m in ("AUROC", "AUPRC"):
            mine, theirs = float(vals[c][m]), float(met.loc[c, m])
            eq = mine == theirs
            ok &= eq
            lines.append(f"{name} {c} {m}: computed {mine!r}, metrics_fold10.csv {theirs!r}, "
                         f"printed {mine:.3f}, {'equal' if eq else 'DIFFERENT'}")
        if c != "macro":
            prev_csv = int(met.loc[c, "positives"]) / int(met.loc[c, "n"])
            eq = vals[c]["prevalence"] == prev_csv
            ok &= eq
            lines.append(f"{name} {c} prevalence: computed {vals[c]['prevalence']!r}, positives/n in metrics_fold10.csv "
                         f"{prev_csv!r}, printed {vals[c]['prevalence']:.3f}, {'equal' if eq else 'DIFFERENT'}")
    return ok, lines


def style(ax):
    ax.set_facecolor(PLOT_SURFACE)
    ax.grid(True, color=PLOT_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(PLOT_GRID)
    ax.tick_params(colors=PLOT_TEXT_2, labelsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_aspect("equal")


def legend(ax, loc, **kw):
    leg = ax.legend(loc=loc, fontsize=8, frameon=True, facecolor=PLOT_SURFACE, edgecolor=PLOT_GRID, **kw)
    for t in leg.get_texts():
        t.set_color(PLOT_TEXT)


def plot_model(name, pred, vals):
    paths = []
    # ROC: 5 class curves, diagonal reference, no macro curve.
    fig, ax = plt.subplots(figsize=(5.5, 5.5), dpi=150, facecolor=PLOT_SURFACE)
    style(ax)
    ax.plot([0, 1], [0, 1], color=PLOT_TEXT_2, linewidth=1, linestyle="--")
    for c in cfg.OUTCOMES:
        fpr, tpr, _ = roc_curve(pred[c].to_numpy(), pred[f"prob_{c}"].to_numpy())
        ax.plot(fpr, tpr, color=cfg.CURVE_CLASS_COLOURS[c], linewidth=1.6, label=f"{c} (AUROC {vals[c]['AUROC']:.3f})")
    ax.set_xlabel("1 - specificity (false positive rate)", color=PLOT_TEXT, fontsize=10)
    ax.set_ylabel("Sensitivity (true positive rate)", color=PLOT_TEXT, fontsize=10)
    ax.set_title(f"{name}, fold {cfg.CURVE_FOLD}, macro AUROC {vals['macro']['AUROC']:.3f}",
                 color=PLOT_TEXT, fontsize=11, loc="left")
    legend(ax, "lower right")
    fig.tight_layout()
    p = OUT / f"roc_{name}_fold{cfg.CURVE_FOLD}.png"
    fig.savefig(p, facecolor=PLOT_SURFACE)
    plt.close(fig)
    paths.append(("ROC", p))

    # PR: 5 class curves, no no-skill lines. Legend below the axes: low-precision curves (e.g. a
    # weak model's HYP) run along the bottom of the plot, where an inside legend would cover them.
    fig, ax = plt.subplots(figsize=(5.5, 6.6), dpi=150, facecolor=PLOT_SURFACE)
    style(ax)
    for c in cfg.OUTCOMES:
        prec, rec, _ = precision_recall_curve(pred[c].to_numpy(), pred[f"prob_{c}"].to_numpy())
        ax.step(rec, prec, where="post", color=cfg.CURVE_CLASS_COLOURS[c], linewidth=1.6,
                label=f"{c} (AUPRC {vals[c]['AUPRC']:.3f}, prevalence {vals[c]['prevalence']:.3f})")
    ax.set_xlabel("Recall (sensitivity)", color=PLOT_TEXT, fontsize=10)
    ax.set_ylabel("Precision (positive predictive value)", color=PLOT_TEXT, fontsize=10)
    ax.set_title(f"{name}, fold {cfg.CURVE_FOLD}, macro AUPRC {vals['macro']['AUPRC']:.3f}",
                 color=PLOT_TEXT, fontsize=11, loc="left")
    legend(ax, "upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    p = OUT / f"pr_{name}_fold{cfg.CURVE_FOLD}.png"
    fig.savefig(p, facecolor=PLOT_SURFACE)
    plt.close(fig)
    paths.append(("PR", p))
    return paths


def write_note(path, kind, name, folder, check_lines):
    what = (f"{name}, fold {cfg.CURVE_FOLD}: {'ROC curves' if kind == 'ROC' else 'precision-recall curves (step)'} of the "
            f"5 superclasses on one plot, colours {cfg.CURVE_CLASS_COLOURS}. "
            + ("Grey dashed diagonal = chance. Legend '<class> (AUROC x.xxx)'; title macro AUROC = unweighted mean of the "
               "5 class AUROCs. No macro-averaged curve." if kind == "ROC" else
               "Legend '<class> (AUPRC x.xxx, prevalence x.xxx)'; AUPRC = sklearn average_precision_score; prevalence = "
               "positives / n; title macro AUPRC = unweighted mean of the 5 class AUPRCs. No no-skill lines."))
    metric = "AUROC" if kind == "ROC" else "AUPRC"
    rel = [l for l in check_lines if f" {metric}:" in l or (kind == "PR" and "prevalence" in l)]
    lines = [path.name, f"Written: {datetime.datetime.now():%Y-%m-%d %H:%M:%S} by {SCRIPT}", "", "WHAT IT IS", what,
             "", "SOURCE", f"{cfg.repo_path(folder / 'fold10_predictions.csv')}", f"{cfg.repo_path(folder / 'metrics_fold10.csv')}",
             "", "CHECK (values behind every printed number vs metrics_fold10.csv, full precision)"] + rel
    path.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(only=None):
    print(f"Combined curves, fold {cfg.CURVE_FOLD}: {[m for m, _ in cfg.CURVE_MODELS]}"
          + (f"; writing {only} only" if only else ""), flush=True)
    names = [m for m, _ in cfg.CURVE_MODELS]
    if only is not None and only not in names:
        fail(f"--only {only!r} is not one of {names}")
    write = [only] if only else names
    targets = [OUT / f"{k}_{m}_fold{cfg.CURVE_FOLD}.png" for m in write for k in ("roc", "pr")]
    exist = [t.name for t in targets if t.exists()]
    if exist:
        fail(f"Figures already exist, not overwriting: {exist}")

    loaded, all_lines, all_ok, ids0 = {}, [], True, None
    for name, folder in cfg.CURVE_MODELS:
        pred, met = load_model(name, folder)
        ids = set(pred[cfg.ID_COLUMN])
        if ids0 is None:
            ids0 = ids
        elif ids != ids0:
            fail(f"{name}: fold 10 ecg_id set differs from {cfg.CURVE_MODELS[0][0]}")
        vals = compute(pred)
        ok, lines = check(name, vals, met)
        all_ok &= ok
        all_lines += lines
        loaded[name] = (folder, pred, vals, lines)
    print("\n".join(all_lines))
    if not all_ok:
        fail("Check failed: a value differs from metrics_fold10.csv; no figures written")
    print(f"Check: all {sum(1 for l in all_lines if l.endswith('equal'))} values equal metrics_fold10.csv "
          f"(of {len(all_lines)})", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    for name, (folder, pred, vals, lines) in loaded.items():
        if name not in write:
            continue
        for kind, p in plot_model(name, pred, vals):
            write_note(p, kind, name, folder, lines)
            print(f"Written: {p}")


if __name__ == "__main__":
    try:
        main(sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None)
    except CurveError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
