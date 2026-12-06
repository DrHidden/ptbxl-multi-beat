#!/usr/bin/env python3
"""Run 2, Model 2: exact TreeSHAP for the 5 frozen XGBoost models.

Purpose : explains the final XGBoost models saved by 05_run2_xgboost.py with exact TreeSHAP
          (XGBoost pred_contribs=True), on the log-odds scale, on fold 10 (config.SHAP_FOLD).
          No refitting, no tuning, no thresholds; no SHAP result feeds back into any model.
Inputs  : config.XGB_MODELS_DIR/xgb_<class>.json, config.XGB_OUTPUT_DIR/best_params.csv and
          fold10_predictions.csv, config.LASSO_OUTPUT_DIR/coefficients.csv, config.RUN2_COHORT_CSV.
          Every setting comes from scripts/config.py (sections 5, 11, 12 and 13).
Outputs : in config.SHAP_OUTPUT_DIR (results/run2_xgboost_shap/), each file with a .txt note:
          shap_values_<class>.npz, shap_importance.csv, shap_top20.csv, lasso_comparison.csv,
          shap_bar_<class>.png, shap_beeswarm_<class>.png, shap_results.txt.
Usage   : .venv\\Scripts\\python.exe scripts/06_run2_xgboost_shap.py
Rules   : - Reads only; writes only to SHAP_OUTPUT_DIR. Stops if shap_results.txt already exists.
          - The saved models carry no feature names (trained on numpy arrays), so the inputs are
            checked as: XGB_INPUTS == FEATURES_DISTINCT (772, same order), num_feature == 772 in
            every model, and the identity check below (any column reordering changes predictions).
          - best_iteration from best_params.csv must equal the one stored in each model; stop otherwise.
          - Identity check: probabilities from the loaded models must equal fold10_predictions.csv
            exactly (same ecg_id order); stop otherwise.
          - Additivity check: |sum(SHAP) + bias - log-odds output| <= SHAP_ADDITIVITY_TOL for every
            ECG and class; stop otherwise.
          - Ranking ties (mean |SHAP| and |LASSO coefficient|) go to the earlier feature in
            FEATURES_DISTINCT order.
"""
import datetime
import platform
import sys

import matplotlib
import numpy as np
import pandas as pd
import scipy
import xgboost as xgb
from scipy.stats import rankdata, spearmanr

import config as cfg  # all settings; this script defines none of its own

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

OUT = cfg.SHAP_OUTPUT_DIR
XGB_DIR = cfg.XGB_OUTPUT_DIR
BEST_CSV = XGB_DIR / "best_params.csv"
FOLD10_PRED_CSV = XGB_DIR / "fold10_predictions.csv"
LASSO_COEF_CSV = cfg.LASSO_OUTPUT_DIR / "coefficients.csv"
IMPORTANCE_CSV = OUT / "shap_importance.csv"
TOP_CSV = OUT / f"shap_top{cfg.SHAP_TOP_N}.csv"
COMPARE_CSV = OUT / "lasso_comparison.csv"
RESULTS_TXT = OUT / "shap_results.txt"

INPUTS = list(cfg.XGB_INPUTS)
N = cfg.SHAP_TOP_N
SCRIPT = "scripts/06_run2_xgboost_shap.py"

# Plot colours: dataviz skill reference palette (same as 04_run2_lasso.py).
PLOT_SURFACE = "#fcfcfb"
PLOT_SERIES = "#2a78d6"
PLOT_TEXT = "#0b0b0b"
PLOT_TEXT_2 = "#52514e"
PLOT_GRID = "#e4e3df"
# Beeswarm colour = feature value (magnitude): sequential single-hue blue ramp of the same palette,
# light (low) to dark (high); starts at step 250 so the lowest values stay visible on the surface.
VALUE_CMAP = LinearSegmentedColormap.from_list(
    "value", ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"])


class ShapError(Exception):
    pass


def fail(msg):
    raise ShapError(msg)


# ---------------------------------------------------------------- 1. notes and text
def settings_lines():
    return [
        f"Models            : {cfg.repo_path(cfg.XGB_MODELS_DIR)}/xgb_<class>.json (frozen, from 05_run2_xgboost.py), classes {cfg.OUTCOMES}",
        f"Fold              : {cfg.SHAP_FOLD} (SHAP_FOLD = TEST_FOLD)",
        f"Inputs            : config.XGB_INPUTS = FEATURES_DISTINCT, {len(INPUTS)} columns, same order as training",
        f"Method            : exact TreeSHAP, booster.predict(DMatrix, pred_contribs=True, "
        f"iteration_range=(0, best_iteration + 1)); best_iteration from best_params.csv",
        f"Scale             : {cfg.SHAP_SCALE} (SHAP values + bias = output_margin)",
        f"Additivity tol    : {cfg.SHAP_ADDITIVITY_TOL!r} absolute",
        f"Top N             : {N}; ties -> earlier feature in FEATURES_DISTINCT order",
        f"LASSO importance  : |coefficient| from {cfg.repo_path(LASSO_COEF_CSV)}, each DUPLICATES pair (dropped, kept) "
        f"merged as |coef_dropped + coef_kept| under the kept name (772 names)",
        f"Spearman          : scipy.stats.spearmanr (average ranks for ties), mean |SHAP| vs LASSO |coefficient|",
        f"Cohort file       : {cfg.repo_path(cfg.RUN2_COHORT_CSV)}",
    ]


def write_note(path, what, extra=(), rows=None, columns=None):
    lines = [path.name, f"Written: {datetime.datetime.now():%Y-%m-%d %H:%M:%S} by {SCRIPT}", "", "WHAT IT IS", what]
    if rows is not None:
        lines += ["", "ROWS AND COLUMNS", f"Rows: {rows}", f"Columns: {', '.join(columns)}"]
    lines += list(extra) + ["", "SETTINGS"] + settings_lines()
    path.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(df, path, what, extra=()):
    df.to_csv(path, index=False)
    write_note(path, what, extra, rows=len(df), columns=list(df.columns))


def table_text(df):
    return df.to_string(index=False, float_format=lambda x: repr(float(x)), na_rep="")


# ---------------------------------------------------------------- 2. inputs
def check_inputs():
    if INPUTS != cfg.FEATURES_DISTINCT or len(INPUTS) != cfg.N_FEATURES_DISTINCT:
        fail("XGB_INPUTS must be exactly FEATURES_DISTINCT (772 names, same order)")
    for p in [BEST_CSV, FOLD10_PRED_CSV, LASSO_COEF_CSV, cfg.RUN2_COHORT_CSV] + \
             [cfg.XGB_MODELS_DIR / f"xgb_{c}.json" for c in cfg.OUTCOMES]:
        if not p.exists():
            fail(f"Missing input: {p}")


def load_fold():
    path = cfg.RUN2_COHORT_CSV
    needed = [cfg.ID_COLUMN, cfg.FOLD_COLUMN] + INPUTS
    header = list(pd.read_csv(path, nrows=0).columns)
    missing = [c for c in needed if c not in header]
    if missing:
        fail(f"Columns missing from {path.name}: {missing[:10]} ({len(missing)} in total)")
    df = pd.read_csv(path, usecols=needed)[needed]
    df = df[df[cfg.FOLD_COLUMN] == cfg.SHAP_FOLD].reset_index(drop=True)
    if list(df.columns[2:]) != INPUTS:
        fail("Feature columns are not in FEATURES_DISTINCT order")
    if df.isna().any().any():
        fail(f"Missing values in columns: {df.columns[df.isna().any()].tolist()[:10]}")
    return df


def load_models(best):
    models = {}
    for c in cfg.OUTCOMES:
        m = xgb.XGBClassifier()
        m.load_model(cfg.XGB_MODELS_DIR / f"xgb_{c}.json")
        b = m.get_booster()
        if b.num_features() != len(INPUTS):
            fail(f"Model {c} has {b.num_features()} features, expected {len(INPUTS)}")
        if b.feature_names is not None and list(b.feature_names) != INPUTS:
            fail(f"Model {c} feature names differ from FEATURES_DISTINCT")
        stored = int(b.attr("best_iteration"))
        it = int(best.loc[c, "final_best_iteration"])
        if stored != it:
            fail(f"Model {c}: best_iteration in model ({stored}) differs from best_params.csv ({it})")
        models[c] = (m, it)
    return models


# ---------------------------------------------------------------- 3. LASSO importance
def lasso_importance():
    coef = pd.read_csv(LASSO_COEF_CSV, float_precision="round_trip")
    coef = coef[coef["term"] != "intercept"]
    out = {}
    for c in cfg.OUTCOMES:
        s = coef[coef["superclass"] == c].set_index("term")["coefficient"]
        if sorted(s.index) != sorted(cfg.FEATURES) or len(s) != len(cfg.FEATURES):
            fail(f"coefficients.csv terms for {c} are not exactly FEATURES")
        s = s.copy()
        for dropped, kept in cfg.DUPLICATES:
            s[kept] = s[kept] + s[dropped]  # signed sum into the kept name
        out[c] = s.reindex(INPUTS).abs()   # then absolute value, 772 names in FEATURES_DISTINCT order
    return out


def top_names(values, n):
    # Largest first; ties -> earlier position (stable sort on the FEATURES_DISTINCT order).
    order = np.argsort(-np.asarray(values, dtype=float), kind="stable")
    return [INPUTS[i] for i in order[:n]]


# ---------------------------------------------------------------- 4. plots
def style(ax):
    ax.set_facecolor(PLOT_SURFACE)
    ax.grid(True, axis="x", color=PLOT_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(PLOT_GRID)
    ax.tick_params(colors=PLOT_TEXT_2, labelsize=8)


def plot_bar(c, imp_c):
    top = imp_c.nsmallest(N, "rank")
    fig, ax = plt.subplots(figsize=(7, 6.5), dpi=150, facecolor=PLOT_SURFACE)
    style(ax)
    y = np.arange(len(top))[::-1]
    ax.barh(y, top["mean_abs_shap"], color=PLOT_SERIES, height=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(top["feature"], color=PLOT_TEXT, fontsize=8)
    ax.set_xlabel("Mean |SHAP value| (log-odds)", color=PLOT_TEXT, fontsize=10)
    ax.set_title(f"{c}: top {N} features by mean |SHAP|, fold {cfg.SHAP_FOLD}", color=PLOT_TEXT, fontsize=11, loc="left")
    fig.tight_layout()
    path = OUT / f"shap_bar_{c}.png"
    fig.savefig(path, facecolor=PLOT_SURFACE)
    plt.close(fig)
    write_note(path, f"{c}: horizontal bars of mean |SHAP| (log-odds) for the top {N} features on fold "
                     f"{cfg.SHAP_FOLD}, rank 1 at the top. Values are those in {TOP_CSV.name}.")
    return path


def swarm_offsets(x, rng, n_bins=100, half_height=0.4):
    # Vertical offsets for a beeswarm row: points in the same x bin are stacked symmetrically
    # (0, +1, -1, +2, -2, ...), in a seeded random order so colour is not sorted within a bin;
    # offsets scaled so the densest bin fills +-half_height.
    lo, hi = float(x.min()), float(x.max())
    bins = np.zeros(len(x), dtype=int) if hi == lo else np.floor((x - lo) / (hi - lo) * (n_bins - 1)).astype(int)
    offs = np.zeros(len(x))
    for b in np.unique(bins):
        idx = np.flatnonzero(bins == b)
        idx = idx[rng.permutation(len(idx))]
        k = np.arange(len(idx))
        offs[idx] = np.where(k % 2 == 1, (k + 1) // 2, -(k // 2))
    m = np.abs(offs).max()
    return offs if m == 0 else offs / m * half_height


def plot_beeswarm(c, shap, X, imp_c):
    top = imp_c.nsmallest(N, "rank")["feature"].tolist()
    rng = np.random.default_rng(cfg.SEED)  # jitter order only; does not touch any value
    fig, ax = plt.subplots(figsize=(8, 7.5), dpi=150, facecolor=PLOT_SURFACE)
    style(ax)
    ax.axvline(0, color=PLOT_TEXT_2, linewidth=1)
    for r, f in enumerate(top):
        j = INPUTS.index(f)
        x = shap[:, j].astype(float)
        col = (rankdata(X[:, j]) - 1) / (len(x) - 1)  # percentile rank of the feature value, 0 low to 1 high
        y = (N - 1 - r) + swarm_offsets(x, rng)
        sc = ax.scatter(x, y, c=col, cmap=VALUE_CMAP, vmin=0, vmax=1, s=6, linewidths=0, rasterized=True)
    ax.set_yticks(np.arange(N)[::-1])
    ax.set_yticklabels(top, color=PLOT_TEXT, fontsize=8)
    ax.set_ylim(-0.7, N - 0.3)
    ax.set_xlabel("SHAP value (log-odds); each dot is one ECG", color=PLOT_TEXT, fontsize=10)
    ax.set_title(f"{c}: SHAP values, top {N} features, fold {cfg.SHAP_FOLD}", color=PLOT_TEXT, fontsize=11, loc="left")
    cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02, ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"], color=PLOT_TEXT_2, fontsize=8)
    cb.set_label("Feature value (percentile rank in fold 10)", color=PLOT_TEXT, fontsize=9)
    cb.outline.set_edgecolor(PLOT_GRID)
    fig.tight_layout()
    path = OUT / f"shap_beeswarm_{c}.png"
    fig.savefig(path, facecolor=PLOT_SURFACE)
    plt.close(fig)
    write_note(path, f"{c}: beeswarm of SHAP values (log-odds) for the top {N} features by mean |SHAP| on fold "
                     f"{cfg.SHAP_FOLD}, rank 1 at the top. Each dot is one ECG at x = its SHAP value; vertical "
                     f"spread only separates overlapping dots (100 x bins, seeded order). Colour = the ECG's "
                     f"percentile rank of that feature's value within fold {cfg.SHAP_FOLD} (average ranks for ties), "
                     f"light blue = low to dark blue = high. Drawn with matplotlib (no shap package).")
    return path


# ---------------------------------------------------------------- 5. main
def main():
    started = datetime.datetime.now()
    print(f"Run 2, Model 2 SHAP: started {started:%Y-%m-%d %H:%M:%S}", flush=True)
    if RESULTS_TXT.exists():
        fail(f"{RESULTS_TXT} already exists: SHAP step has been run. Not re-running.")
    check_inputs()

    # Step 1: data and models.
    df = load_fold()
    X = df[INPUTS].to_numpy(dtype=float)
    ids = df[cfg.ID_COLUMN].to_numpy()
    best = pd.read_csv(BEST_CSV, float_precision="round_trip").set_index("superclass")
    if list(best.index) != cfg.OUTCOMES:
        fail("best_params.csv superclasses differ from OUTCOMES")
    models = load_models(best)
    old = pd.read_csv(FOLD10_PRED_CSV, float_precision="round_trip")
    if not np.array_equal(old[cfg.ID_COLUMN].to_numpy(), ids):
        fail("fold 10 ecg_id order differs from fold10_predictions.csv")
    print(f"Fold {cfg.SHAP_FOLD}: {len(df)} ECGs, {len(INPUTS)} features", flush=True)

    # Step 2: identity check (same prediction path as 05_run2_xgboost.py predict_model).
    identity = {}
    for c, (m, it) in models.items():
        p = m.predict_proba(X, iteration_range=(0, it + 1))[:, 1].astype(np.float64)
        identity[c] = bool(np.array_equal(p, old[f"prob_{c}"].to_numpy()))
    bad = [c for c, ok in identity.items() if not ok]
    if bad:
        fail(f"Identity check failed: probabilities differ from fold10_predictions.csv for {bad}")
    print("Identity check: probabilities equal fold10_predictions.csv exactly for all 5 classes", flush=True)

    # Steps 3 and 4: SHAP and additivity.
    OUT.mkdir(parents=True, exist_ok=True)
    dm = xgb.DMatrix(X)
    shap, bias, maxdiff = {}, {}, {}
    for c, (m, it) in models.items():
        b = m.get_booster()
        contrib = b.predict(dm, pred_contribs=True, iteration_range=(0, it + 1))
        if contrib.shape != (len(X), len(INPUTS) + 1):
            fail(f"pred_contribs shape for {c} is {contrib.shape}")
        margin = b.predict(dm, output_margin=True, iteration_range=(0, it + 1)).astype(np.float64)
        total = contrib.astype(np.float64).sum(axis=1)
        maxdiff[c] = float(np.abs(total - margin).max())
        shap[c], bias[c] = contrib[:, :-1], contrib[:, -1]
    over = [c for c, d in maxdiff.items() if d > cfg.SHAP_ADDITIVITY_TOL]
    print("Additivity, largest |sum(SHAP) + bias - log-odds|: "
          + "; ".join(f"{c} {d!r}" for c, d in maxdiff.items()), flush=True)
    if over:
        fail(f"Additivity check failed (> {cfg.SHAP_ADDITIVITY_TOL!r}) for {over}")

    # Step 5: outputs.
    for c in cfg.OUTCOMES:
        path = OUT / f"shap_values_{c}.npz"
        np.savez_compressed(path, ecg_id=ids, feature_names=np.array(INPUTS), shap=shap[c], bias=bias[c])
        write_note(path, f"{c}: per-ECG SHAP values on fold {cfg.SHAP_FOLD}, {cfg.SHAP_SCALE} scale, numpy "
                         f"compressed archive. Arrays: ecg_id ({len(ids)}), feature_names ({len(INPUTS)}, "
                         f"FEATURES_DISTINCT order), shap ({len(ids)} x {len(INPUTS)}, float32 as returned by "
                         f"XGBoost; rows in ecg_id order, columns in feature_names order), bias ({len(ids)}, the "
                         f"pred_contribs bias column). shap row sum + bias = log-odds output. Kept local.")

    rows = []
    for c in cfg.OUTCOMES:
        mabs = np.abs(shap[c].astype(np.float64)).mean(axis=0)
        mean = shap[c].astype(np.float64).mean(axis=0)
        order = np.argsort(-mabs, kind="stable")
        rank = np.empty(len(INPUTS), dtype=int)
        rank[order] = np.arange(1, len(INPUTS) + 1)
        rows.append(pd.DataFrame({"superclass": c, "feature": INPUTS, "mean_abs_shap": mabs,
                                  "rank": rank, "mean_shap": mean}))
    imp = pd.concat(rows, ignore_index=True)
    write_csv(imp, IMPORTANCE_CSV,
              f"Per class and feature, on fold {cfg.SHAP_FOLD} ({len(ids)} ECGs), {cfg.SHAP_SCALE} scale: mean |SHAP| "
              f"(mean over ECGs of the absolute SHAP value), rank (1 = largest mean |SHAP| within the class; ties -> "
              f"earlier feature in FEATURES_DISTINCT order), mean SHAP (signed mean over ECGs). Rows in class order, "
              f"then FEATURES_DISTINCT order.")
    top = imp[imp["rank"] <= N].sort_values(["superclass", "rank"],
                                            key=lambda s: s.map(cfg.OUTCOMES.index) if s.name == "superclass" else s)
    write_csv(top.reset_index(drop=True), TOP_CSV,
              f"The rank <= {N} rows of {IMPORTANCE_CSV.name}: top {N} features per class by mean |SHAP|.")

    lasso = lasso_importance()
    comp = []
    for c in cfg.OUTCOMES:
        imp_c = imp[imp["superclass"] == c]
        x_top = imp_c.nsmallest(N, "rank")["feature"].tolist()
        l_top = top_names(lasso[c].to_numpy(), N)
        shared = [f for f in x_top if f in set(l_top)]
        xa = imp_c["mean_abs_shap"].to_numpy()
        la = lasso[c].to_numpy()
        nz = la != 0.0
        comp.append({"superclass": c, "n_overlap": len(shared), "shared_features": ";".join(shared),
                     "spearman_rho": float(spearmanr(xa, la).statistic), "n_features": len(INPUTS),
                     "spearman_rho_lasso_nonzero": float(spearmanr(xa[nz], la[nz]).statistic),
                     "n_lasso_nonzero": int(nz.sum()),
                     "xgb_top": ";".join(x_top), "lasso_top": ";".join(l_top)})
    comp = pd.DataFrame(comp)
    write_csv(comp, COMPARE_CSV,
              f"Per class: overlap between the XGBoost top {N} (mean |SHAP|, fold {cfg.SHAP_FOLD}) and the LASSO top {N} "
              f"(|coefficient| per 1 SD, final LASSO model, DUPLICATES pairs merged as |coef_dropped + coef_kept| under "
              f"the kept name so both use the 772 FEATURES_DISTINCT names). n_overlap and shared_features (';'-separated, "
              f"XGBoost rank order). spearman_rho: Spearman correlation of mean |SHAP| and LASSO |coefficient| over all "
              f"n_features. spearman_rho_lasso_nonzero: the same over the n_lasso_nonzero features with a nonzero merged "
              f"LASSO coefficient. xgb_top and lasso_top: the two top-{N} lists in rank order (ties -> FEATURES_DISTINCT order).")

    pngs = []
    for c in cfg.OUTCOMES:
        imp_c = imp[imp["superclass"] == c]
        pngs.append(plot_bar(c, imp_c))
        pngs.append(plot_beeswarm(c, shap[c], X, imp_c))

    # Report.
    lines = ["Run 2, Model 2: XGBoost SHAP (exact TreeSHAP, frozen models)",
             f"Date run: {started:%Y-%m-%d %H:%M:%S}",
             f"Script: {SCRIPT} (Python {platform.python_version()} at {cfg.repo_path(sys.executable)}, xgboost {xgb.__version__}, "
             f"pandas {pd.__version__}, numpy {np.__version__}, scipy {scipy.__version__}, matplotlib {matplotlib.__version__})",
             "", "SETTINGS"] + settings_lines() + [
             "", "CHECKS",
             f"Inputs: XGB_INPUTS == FEATURES_DISTINCT ({len(INPUTS)} names, same order); every model num_feature == "
             f"{len(INPUTS)}; models store no feature names (trained on numpy arrays)",
             "best_iteration (best_params.csv == stored in model): "
             + "; ".join(f"{c} {it}" for c, (_, it) in models.items()),
             f"Fold {cfg.SHAP_FOLD}: {len(ids)} ECGs; ecg_id order equals fold10_predictions.csv",
             "Identity check (probabilities == fold10_predictions.csv, exact): "
             + "; ".join(f"{c} {'equal' if ok else 'DIFFERENT'}" for c, ok in identity.items()),
             f"Additivity check (max |sum(SHAP) + bias - log-odds output|, tol {cfg.SHAP_ADDITIVITY_TOL!r}): "
             + "; ".join(f"{c} {d!r}" for c, d in maxdiff.items())
             + f"; overall {max(maxdiff.values())!r}; passed",
             "", "TOP 10 PER CLASS (mean |SHAP|, mean SHAP; log-odds)"]
    for c in cfg.OUTCOMES:
        t = imp[(imp["superclass"] == c) & (imp["rank"] <= 10)].sort_values("rank")
        lines += [f"{c}:", table_text(t[["rank", "feature", "mean_abs_shap", "mean_shap"]])]
    lines += ["", f"LASSO COMPARISON (top {N} overlap; Spearman over all features and over LASSO-nonzero features)",
              table_text(comp[["superclass", "n_overlap", "spearman_rho", "n_features",
                               "spearman_rho_lasso_nonzero", "n_lasso_nonzero"]])]
    lines += [f"{r.superclass} shared: {r.shared_features}" for r in comp.itertuples()]
    lines += ["", f"Files written: {len(cfg.OUTCOMES)} npz, {IMPORTANCE_CSV.name}, {TOP_CSV.name}, {COMPARE_CSV.name}, "
                  f"{len(pngs)} PNG, each with a .txt note"]
    RESULTS_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nOutputs in {OUT}")


if __name__ == "__main__":
    try:
        main()
    except ShapError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
