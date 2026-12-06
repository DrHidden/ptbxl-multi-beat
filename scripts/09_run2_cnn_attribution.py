#!/usr/bin/env python3
"""Run 2, Model 3: attribution for the frozen Run 2 CNN (Guided Grad-CAM |.| and integrated gradients).

Purpose : explains results/run2_cnn/model_final.pt on fold 10 with two methods, each with a cascading
          weight-randomisation sanity check, and measures how far the two agree. Working doc, Model 3
          row 5. No retraining; nothing here feeds back into any model. Plain PyTorch (no captum).
          Guided Grad-CAM with absolute values was the best method by localisation and cardiologist
          ratings on PTB-XL (Suh et al., Comput Biol Med 2024;182:109088). Integrated gradients
          (Sundararajan et al., ICML 2017) performed well on perturbation metrics (Suh 2024) and sums
          exactly to the change in the model's output. Attribution methods can be unstable and must be
          reported with sanity checks (Arends et al., Eur Heart J Digit Health 2026;7:ztag038;
          Adebayo et al., NeurIPS 2018).
Inputs  : config.CNN2_MODEL_PT (only this model file), results/run2_cnn/fold10_predictions.csv and
          thresholds.csv, config.RUN2_COHORT_CSV, 100 Hz WFDB records. Settings from scripts/config.py
          (sections 9, 15 and 16).
Outputs : config.ATTR_OUTPUT_DIR (results/run2_cnn_attribution/), each CSV with a .txt note:
          lead_importance.csv, lead_importance_all_positives.csv, per_ecg_lead_shares.csv, agreement.csv,
          ig_completeness.csv, randomisation_check.csv, examples.csv, attr_<method>_<class>.npz,
          lead_importance_<method>.png, example_<class>_<n>_<method>.png, attribution_results.txt.
Usage   : .venv\\Scripts\\python.exe scripts/09_run2_cnn_attribution.py
Rules   : - Stop unless the model file is CNN2_MODEL_PT, its stored script is 08_run2_cnn.py and its
            stored training ecg_ids equal folds 1 to 8 of run2.csv. Stored mean and SD are used.
          - Stop unless fold 10 probabilities reproduced with 08's evaluation path equal
            fold10_predictions.csv exactly.
          - Every fold 10 positive (label 1) per class is explained (tp = 1 if prob >= fold 9 threshold,
            0 = false negative). lead_importance.csv and agreement.csv use true positives;
            lead_importance_all_positives.csv uses all positives. Example and randomisation draws are
            from true positives only.
          - Stop if the IG completeness check fails over all explained windows.
          - All methods run on deep copies of the model; the loaded model is never modified.
          - Stops if attribution_results.txt already exists.
"""
import copy
import datetime
import importlib.util
import platform
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
import torch
import torch.nn as nn
import torch.nn.functional as F
import wfdb
from scipy.stats import spearmanr

import config as cfg  # all settings; this script defines none of its own

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Data, model and evaluation functions imported from 08_run2_cnn.py (which imports them from
# 02_run1_cnn.py), without running either script's main code; neither script is edited.
_spec = importlib.util.spec_from_file_location("run2_cnn", Path(__file__).with_name("08_run2_cnn.py"))
cnn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cnn)
run1 = cnn.run1

SCRIPT = "scripts/09_run2_cnn_attribution.py"
OUT = cfg.ATTR_OUTPUT_DIR
CNN_DIR = cfg.CNN2_OUTPUT_DIR
FOLD10_PRED_CSV = CNN_DIR / "fold10_predictions.csv"
THRESHOLDS_CSV = CNN_DIR / "thresholds.csv"
RESULTS_TXT = OUT / "attribution_results.txt"
EXPECTED_SIG_NAMES = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]  # PTB-XL lead order
W = cfg.WINDOW_SAMPLES
K = len(cfg.OUTCOMES)
SHARE_COLS = [f"share_{l}" for l in LEADS]

# Plot colours: dataviz skill reference palette (same as 04 and 06).
PLOT_SURFACE = "#fcfcfb"
PLOT_TEXT = "#0b0b0b"
PLOT_TEXT_2 = "#52514e"
PLOT_GRID = "#e4e3df"
# Attribution magnitude: sequential single-hue blue ramp, surface (zero) to dark blue (high).
ATTR_CMAP = LinearSegmentedColormap.from_list(
    "attr", [PLOT_SURFACE, "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])


class AttrError(Exception):
    pass


def fail(msg):
    raise AttrError(msg)


# ---------------------------------------------------------------- 1. attribution methods
class _GuidedReLUFn(torch.autograd.Function):
    # Guided backpropagation ReLU: forward is ReLU; backward passes only positive gradients,
    # and only where the forward input was positive.
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.clamp(min=0)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g.clamp(min=0) * (x > 0).to(g.dtype)


class GuidedReLU(nn.Module):
    def forward(self, x):
        return _GuidedReLUFn.apply(x)


def guided_copy(model):
    # Deep copy with every nn.ReLU replaced by GuidedReLU (4 in fcn_wang: 3 conv blocks, 1 head).
    m = copy.deepcopy(model).eval()
    n = 0
    for _, parent in list(m.named_modules()):
        for key, child in list(parent._modules.items()):
            if isinstance(child, nn.ReLU):
                parent._modules[key] = GuidedReLU()
                n += 1
    if n != 4:
        fail(f"Expected 4 ReLU modules in fcn_wang, replaced {n}")
    return m


def get_module(model, name):
    m = model
    for part in name.split("."):
        m = m._modules[part]
    return m


class Explainer:
    # Holds three deep copies of one model state: plain (Grad-CAM, IG) and guided (guided backprop).
    def __init__(self, model):
        self.plain = copy.deepcopy(model).eval()
        self.guided = guided_copy(model)
        self._act = None
        get_module(self.plain, cfg.GRADCAM_LAYER).register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self._act = out

    def gradcam(self, x, cls):
        # Channel weights = time-mean of d(logit)/d(activation); map = ReLU(weighted sum), resized to W.
        x = x.clone().requires_grad_(True)  # parameters are frozen; the graph must reach the activations
        logits = self.plain(x)
        act = self._act
        sel = logits.gather(1, cls[:, None]).sum()
        g, = torch.autograd.grad(sel, act)
        wts = g.mean(dim=2, keepdim=True)
        cam = F.relu((wts * act).sum(dim=1))  # (B, T)
        t_len = cam.shape[1]
        if t_len != W:
            cam = F.interpolate(cam[:, None, :], size=W, mode="linear", align_corners=False)[:, 0, :]
        return cam.detach(), t_len

    def guided_backprop(self, x, cls):
        x = x.clone().requires_grad_(True)
        logits = self.guided(x)
        g, = torch.autograd.grad(logits.gather(1, cls[:, None]).sum(), x)
        return g.detach()

    def guided_gradcam_abs(self, x, cls):
        cam, t_len = self.gradcam(x, cls)
        return self.guided_backprop(x, cls).abs() * cam[:, None, :], t_len

    def integrated_gradients(self, x, cls):
        # Zero baseline; 51 points alpha = 0..1; trapezoid rule over the 50 intervals.
        # Points are evaluated in chunks of IG_CHUNK_POINTS (memory only); weighted gradients are summed.
        n = cfg.IG_STEPS
        alphas = torch.linspace(0, 1, n + 1, dtype=x.dtype)
        w = torch.ones(n + 1, dtype=x.dtype)
        w[0] = w[-1] = 0.5
        B = x.shape[0]
        acc = torch.zeros_like(x)
        sel_all = []
        for a0 in range(0, n + 1, cfg.IG_CHUNK_POINTS):
            al = alphas[a0:a0 + cfg.IG_CHUNK_POINTS]
            na = len(al)
            pts = (al[:, None, None, None] * x[None]).reshape(na * B, *x.shape[1:]).requires_grad_(True)
            logits = self.plain(pts)
            sel = logits.gather(1, cls.repeat(na)[:, None])[:, 0]
            g, = torch.autograd.grad(sel.sum(), pts)
            acc += (w[a0:a0 + na, None, None, None] * g.reshape(na, B, *x.shape[1:])).sum(0)
            sel_all.append(sel.detach().reshape(na, B))
        avg = acc / n
        ig = (x - 0.0) * avg
        sel = torch.cat(sel_all, 0)
        return ig.detach(), sel[-1], sel[0]  # IG, logit(x), logit(baseline)


def run_methods(expl, X, cls, want_ig=True):
    ggc, ig, lx, lb, tlen = [], [], [], [], None
    for b in range(0, len(X), cfg.ATTR_BATCH_WINDOWS):
        xb = torch.from_numpy(X[b:b + cfg.ATTR_BATCH_WINDOWS])
        cb = torch.from_numpy(cls[b:b + cfg.ATTR_BATCH_WINDOWS])
        m, tlen = expl.guided_gradcam_abs(xb, cb)
        ggc.append(m.numpy())
        if want_ig:
            a, l1, l0 = expl.integrated_gradients(xb, cb)
            ig.append(a.numpy())
            lx.append(l1.numpy())
            lb.append(l0.numpy())
    out = {"ggc": np.concatenate(ggc), "tlen": tlen}
    if want_ig:
        out.update(ig=np.concatenate(ig), logit_x=np.concatenate(lx), logit_b=np.concatenate(lb))
    return out


# ---------------------------------------------------------------- 2. summaries
def lead_shares(maps):
    # Per ECG: sum over time of |attribution| per lead / total over the 12 leads. All-zero map -> NaN.
    s = np.abs(maps.astype(np.float64)).sum(axis=2)
    tot = s.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, s / tot, np.nan)


def pearson(a, b):
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    if np.isnan(a).any() or np.isnan(b).any() or np.all(a == a[0]) or np.all(b == b[0]):
        return np.nan
    return float(spearmanr(a, b).statistic)


def importance_table(shares_df, subset):
    rows = []
    for c in cfg.OUTCOMES:
        for m in cfg.ATTR_METHODS:
            d = shares_df[(shares_df["class"] == c) & (shares_df["method"] == m)]
            if subset == "tp":
                d = d[d["tp"] == 1]
            ok = d[SHARE_COLS].notna().all(axis=1)
            for lead, col in zip(LEADS, SHARE_COLS):
                v = d.loc[ok, col]
                rows.append({"class": c, "method": m, "lead": lead, "mean_share": float(v.mean()),
                             "sd_share": float(v.std(ddof=1)), "n": int(ok.sum()), "n_zero_map": int((~ok).sum())})
    return pd.DataFrame(rows)


def q(v):
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    return tuple(float(x) for x in np.percentile(v, [50, 25, 75]))


# ---------------------------------------------------------------- 3. notes and plots
def settings_lines():
    return [
        f"Model             : {cfg.repo_path(cfg.CNN2_MODEL_PT)} (frozen; source checked)",
        f"Fold              : {cfg.ATTR_FOLD}; windows of {W} samples, stride {cfg.WINDOW_STRIDE}; explained window = "
        f"the one with the maximum sigmoid output for that class (first on ties)",
        f"Target            : {cfg.ATTR_TARGET} of the class",
        f"Methods           : {cfg.ATTR_METHODS}",
        f"Grad-CAM layer    : {cfg.GRADCAM_LAYER} (last conv block after ReLU); map resized to {W} by linear "
        f"interpolation (align_corners=False) when its length differs",
        f"Guided backprop   : every nn.ReLU (4) replaced by a ReLU passing only positive gradients where the input was positive",
        f"Guided Grad-CAM   : |guided backprop| x Grad-CAM map broadcast over 12 leads (Suh 2024, absolute-value variant)",
        f"IG                : baseline {cfg.IG_BASELINE} (training mean after normalisation), {cfg.IG_STEPS} intervals, "
        f"trapezoid rule; |IG| for lead shares, agreement, randomisation and overlays",
        f"IG completeness   : |sum(IG) - delta_logit| <= {cfg.IG_COMPLETENESS_TOL} x max(|delta_logit|, "
        f"{cfg.IG_COMPLETENESS_FLOOR}), delta_logit = logit(x) - logit(0), for >= {cfg.IG_COMPLETENESS_MIN_SHARE} of explained "
        f"windows (all positives); stop otherwise. IG points per chunk {cfg.IG_CHUNK_POINTS} (memory only)",
        f"Lead share        : per ECG, sum over time of |attribution| per lead / 12-lead total; all-zero maps excluded (n_zero_map)",
        f"Randomisation     : cascading, layers {cfg.ATTR_RANDOMISATION_LAYERS}; each step torch.manual_seed({cfg.SEED}) then "
        f"reset_parameters() (BatchNorm: weight 1, bias 0, running stats reset)",
        f"Draws             : numpy default_rng({cfg.SEED}), classes in order {cfg.OUTCOMES}: {cfg.ATTR_N_EXAMPLES} examples, then "
        f"{cfg.ATTR_N_RANDOMISATION} further, from true positives",
        f"Torch threads     : {cfg.CNN2_TORCH_THREADS}; batch {cfg.ATTR_BATCH_WINDOWS} windows (implementation choice)",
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


def plot_heatmap(imp, method, path):
    d = imp[imp["method"] == method].pivot(index="class", columns="lead", values="mean_share").loc[cfg.OUTCOMES, LEADS]
    v = d.to_numpy()
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150, facecolor=PLOT_SURFACE)
    ax.set_facecolor(PLOT_SURFACE)
    im = ax.imshow(v, cmap=ATTR_CMAP, vmin=0, vmax=np.nanmax(v), aspect="auto")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            ax.text(j, i, f"{v[i, j]:.3f}", ha="center", va="center", fontsize=7,
                    color="#ffffff" if v[i, j] > 0.6 * np.nanmax(v) else PLOT_TEXT)
    ax.set_xticks(range(len(LEADS)))
    ax.set_xticklabels(LEADS, color=PLOT_TEXT, fontsize=8)
    ax.set_yticks(range(K))
    ax.set_yticklabels(cfg.OUTCOMES, color=PLOT_TEXT, fontsize=8)
    for s in ax.spines.values():
        s.set_color(PLOT_GRID)
    ax.tick_params(colors=PLOT_TEXT_2, length=0)
    ax.set_title(f"{method}: mean lead share, fold {cfg.ATTR_FOLD} true positives", color=PLOT_TEXT, fontsize=10, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.ax.tick_params(colors=PLOT_TEXT_2, labelsize=7)
    cb.outline.set_edgecolor(PLOT_GRID)
    fig.tight_layout()
    fig.savefig(path, facecolor=PLOT_SURFACE)
    plt.close(fig)


def plot_example(path, sig_mv, attr, title, start):
    # 12 rows: signal (mV) as a dark line over a band shaded by |attribution| (scale shared in the figure).
    a = np.abs(attr)
    vmax = float(a.max()) if a.max() > 0 else 1.0
    t = (start + np.arange(W)) / cfg.CNN_SAMPLING_RATE_HZ
    fig, axes = plt.subplots(12, 1, figsize=(8, 11), dpi=150, sharex=True, facecolor=PLOT_SURFACE)
    for i, ax in enumerate(axes):
        y = sig_mv[i]
        lo, hi = float(y.min()), float(y.max())
        pad = max(0.1, 0.1 * (hi - lo))
        lo, hi = lo - pad, hi + pad
        im = ax.imshow(a[i][None, :], cmap=ATTR_CMAP, vmin=0, vmax=vmax, aspect="auto",
                       extent=(t[0], t[-1], lo, hi), interpolation="nearest")
        ax.plot(t, y, color=PLOT_TEXT, linewidth=0.8)
        ax.set_ylim(lo, hi)
        ax.set_ylabel(LEADS[i], color=PLOT_TEXT, fontsize=8, rotation=0, ha="right", va="center")
        ax.tick_params(colors=PLOT_TEXT_2, labelsize=6)
        for s in ax.spines.values():
            s.set_color(PLOT_GRID)
    axes[-1].set_xlabel("Time in record (s)", color=PLOT_TEXT, fontsize=9)
    axes[0].set_title(title, color=PLOT_TEXT, fontsize=9, loc="left")
    fig.subplots_adjust(left=0.1, right=0.86, top=0.96, bottom=0.05, hspace=0.25)
    cb = fig.colorbar(im, cax=fig.add_axes([0.89, 0.3, 0.015, 0.4]))
    cb.set_label("|attribution| (shared scale)", color=PLOT_TEXT, fontsize=8)
    cb.ax.tick_params(colors=PLOT_TEXT_2, labelsize=6)
    cb.outline.set_edgecolor(PLOT_GRID)
    fig.savefig(path, facecolor=PLOT_SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- 4. main
def main():
    started = datetime.datetime.now()
    t_start = time.perf_counter()
    print(f"Run 2 CNN attribution: started {started:%Y-%m-%d %H:%M:%S}", flush=True)
    if RESULTS_TXT.exists():
        fail(f"{RESULTS_TXT} already exists: attribution step has been run. Not re-running.")
    for p in [cfg.CNN2_MODEL_PT, FOLD10_PRED_CSV, THRESHOLDS_CSV]:
        if not p.exists():
            fail(f"Missing input: {p}")
    torch.set_num_threads(cfg.CNN2_TORCH_THREADS)
    checks = []

    # Step 1: model with source guard; stored normalisation.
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

    # Step 2: identity check on fold 10.
    test = cnn.fold_frame(df, [cfg.ATTR_FOLD])
    X = cnn.read_signals(test, "test")
    cnn.apply_scaler(X, mean, sd)
    Y = test[cfg.OUTCOMES].to_numpy(dtype=np.int64)
    _, _, _, scores = run1.evaluate(model, X, Y, X.shape[2])
    old = pd.read_csv(FOLD10_PRED_CSV, float_precision="round_trip")
    if not old[cfg.ID_COLUMN].equals(test[cfg.ID_COLUMN].reset_index(drop=True)):
        fail("fold 10 ecg_id order differs from fold10_predictions.csv")
    probs = scores.astype(np.float64)
    if not np.array_equal(probs, old[[f"prob_{c}" for c in cfg.OUTCOMES]].to_numpy()):
        fail("Identity check failed: reproduced fold 10 probabilities differ from fold10_predictions.csv")
    checks.append(f"Identity check: fold {cfg.ATTR_FOLD} probabilities ({len(test)} ECGs x {K} classes) reproduced with "
                  f"08's evaluation path equal fold10_predictions.csv exactly")
    print(checks[-1], flush=True)

    # Step 3: per-window sigmoid outputs, in the same record blocks as evaluate; window = argmax per class.
    starts = run1.window_starts(X.shape[2])
    S = len(starts)
    win_p = np.empty((len(X), S, K), dtype=np.float32)
    with torch.no_grad():
        for b in range(0, len(X), run1.EVAL_RECORDS):
            xb = X[b:b + run1.EVAL_RECORDS]
            B = xb.shape[0]
            w = np.stack([xb[:, :, s:s + W] for s in starts], axis=1).reshape(B * S, cfg.CNN_LEADS, W)
            win_p[b:b + B] = torch.sigmoid(model(torch.from_numpy(w))).reshape(B, S, K).numpy()
    best_w = win_p.argmax(axis=1)  # (n, K), first on ties
    n_match = int((win_p.max(axis=1).astype(np.float64) == probs).sum())
    checks.append(f"Explained window: max per-window sigmoid equals the stored probability for {n_match} of "
                  f"{probs.size} ECG-class pairs; window starts {starts}")
    print(checks[-1], flush=True)

    thr = pd.read_csv(THRESHOLDS_CSV, float_precision="round_trip").set_index("superclass")["threshold"]
    OUT.mkdir(parents=True, exist_ok=True)
    trained = Explainer(model)

    # Step 4: explain every fold 10 positive per class, on its window.
    per_class, shares_rows, comp_rows = {}, [], []
    tlen_seen = None
    for k, c in enumerate(cfg.OUTCOMES):
        idx = np.flatnonzero(Y[:, k] == 1)
        tp = (probs[idx, k] >= thr[c]).astype(int)
        st = np.array([starts[best_w[i, k]] for i in idx])
        Xw = np.stack([X[i, :, s:s + W] for i, s in zip(idx, st)]).astype(np.float32)
        cls = np.full(len(idx), k, dtype=np.int64)
        t0 = time.perf_counter()
        r = run_methods(trained, Xw, cls)
        tlen_seen = r["tlen"]
        print(f"{c}: {len(idx)} positives ({int(tp.sum())} TP) explained in {time.perf_counter() - t0:.1f} s", flush=True)
        ids = test[cfg.ID_COLUMN].to_numpy()[idx]
        per_class[c] = dict(idx=idx, ids=ids, tp=tp, st=st, Xw=Xw, ggc=r["ggc"], ig=r["ig"])
        delta = r["logit_x"].astype(np.float64) - r["logit_b"].astype(np.float64)
        sig = r["ig"].astype(np.float64).sum(axis=(1, 2))
        diff = np.abs(sig - delta)
        with np.errstate(invalid="ignore", divide="ignore"):
            rel = np.where(delta != 0, diff / np.abs(delta), np.where(diff == 0, 0.0, np.inf))
        allowed = cfg.IG_COMPLETENESS_TOL * np.maximum(np.abs(delta), cfg.IG_COMPLETENESS_FLOOR)
        comp_rows.append(pd.DataFrame({"ecg_id": ids, "class": c, "tp": tp, "window_start": st,
                                       "logit_x": r["logit_x"].astype(np.float64), "logit_baseline": r["logit_b"].astype(np.float64),
                                       "delta_logit": delta, "sum_ig": sig, "abs_diff": diff, "rel_diff": rel,
                                       "below_floor": np.abs(delta) < cfg.IG_COMPLETENESS_FLOOR,
                                       "allowed_diff": allowed, "pass": diff <= allowed,
                                       "pass_plain": rel <= cfg.IG_COMPLETENESS_TOL}))
        meta = test.iloc[idx][[cfg.ID_COLUMN, cfg.SEX_COLUMN, "age_band"]].reset_index(drop=True)
        for m, maps in (("guided_gradcam_abs", r["ggc"]), ("integrated_gradients", r["ig"])):
            sh = pd.DataFrame(lead_shares(maps), columns=SHARE_COLS)
            shares_rows.append(pd.concat([meta, pd.DataFrame({"class": c, "method": m, "tp": tp, "window_start": st})
                                          .reset_index(drop=True), sh], axis=1))
            np.savez_compressed(OUT / f"attr_{m}_{c}.npz", ecg_id=ids, window_start=st, tp=tp, maps=maps.astype(np.float32))
            write_note(OUT / f"attr_{m}_{c}.npz",
                       f"{c}, {m}: per-ECG attribution maps for every fold {cfg.ATTR_FOLD} positive ({len(ids)}), on the "
                       f"explained window. Arrays: ecg_id, window_start (sample in the 1000-sample record), tp (1 = prob >= "
                       f"fold 9 threshold, 0 = false negative), maps ({len(ids)} x 12 x {W}, float32, PTB-XL lead order; "
                       + ("Guided Grad-CAM abs, >= 0)" if m == "guided_gradcam_abs" else "signed IG on the logit)")
                       + ". Kept local.")

    # IG completeness over all explained windows.
    comp = pd.concat(comp_rows, ignore_index=True)
    share_pass = float(comp["pass"].mean())
    rel = comp["rel_diff"].to_numpy()
    comp_summary = [f"IG completeness ({cfg.IG_STEPS} steps; all {len(comp)} explained windows, all positives): share with "
                    f"abs_diff <= {cfg.IG_COMPLETENESS_TOL} x max(|delta_logit|, {cfg.IG_COMPLETENESS_FLOOR}) = {share_pass!r} "
                    f"(required >= {cfg.IG_COMPLETENESS_MIN_SHARE}); share under the plain 5% rule (rel_diff <= "
                    f"{cfg.IG_COMPLETENESS_TOL}) = {float(comp['pass_plain'].mean())!r}; windows with |delta_logit| < "
                    f"{cfg.IG_COMPLETENESS_FLOOR}: {int(comp['below_floor'].sum())}",
                    f"  rel_diff min {np.min(rel)!r}, median {np.median(rel)!r}, 95th percentile {np.percentile(rel, 95)!r}, "
                    f"max {np.max(rel)!r}; abs_diff max {comp['abs_diff'].max()!r}; |delta_logit| min "
                    f"{comp['delta_logit'].abs().min()!r}, median {comp['delta_logit'].abs().median()!r}"]
    for c in cfg.OUTCOMES:
        d = comp[comp["class"] == c]
        comp_summary.append(f"  {c}: n {len(d)}, share pass {float(d['pass'].mean())!r}, share pass plain "
                            f"{float(d['pass_plain'].mean())!r}, |delta_logit| < {cfg.IG_COMPLETENESS_FLOOR}: "
                            f"{int(d['below_floor'].sum())}, rel_diff median {float(d['rel_diff'].median())!r}, 95th pct "
                            f"{float(np.percentile(d['rel_diff'], 95))!r}, max {float(d['rel_diff'].max())!r}")
    write_csv(comp, OUT / "ig_completeness.csv",
              f"One row per fold {cfg.ATTR_FOLD} positive and class ({cfg.IG_STEPS} IG steps): tp, explained window start, "
              f"logit(x), logit(baseline = zeros), delta_logit = logit(x) - logit(baseline), sum_ig (sum of IG over 12 x {W}), "
              f"abs_diff = |sum_ig - delta_logit|, rel_diff = abs_diff / |delta_logit|, below_floor = |delta_logit| < "
              f"{cfg.IG_COMPLETENESS_FLOOR}, allowed_diff = {cfg.IG_COMPLETENESS_TOL} x max(|delta_logit|, "
              f"{cfg.IG_COMPLETENESS_FLOOR}), pass = abs_diff <= allowed_diff (the check), pass_plain = rel_diff <= "
              f"{cfg.IG_COMPLETENESS_TOL} (plain 5% rule, reported only).",
              comp_summary)
    print("\n".join(comp_summary), flush=True)
    if share_pass < cfg.IG_COMPLETENESS_MIN_SHARE:
        fail(f"IG completeness check failed: share {share_pass!r} < {cfg.IG_COMPLETENESS_MIN_SHARE}")

    # Step 5: lead importance.
    shares = pd.concat(shares_rows, ignore_index=True)
    write_csv(shares, OUT / "per_ecg_lead_shares.csv",
              f"Per fold {cfg.ATTR_FOLD} positive, class and method: ecg_id, sex (0 = male, 1 = female), age_band, class, "
              f"method, tp (1 = prob >= fold 9 threshold, 0 = false negative), window_start, and the 12 lead shares (sum "
              f"over time of |attribution| per lead / 12-lead total; empty if the map is all zero). Kept local, for Layer 2.")
    imp = importance_table(shares, "tp")
    imp_all = importance_table(shares, "all")
    write_csv(imp, OUT / "lead_importance.csv",
              f"Per class, method and lead, over fold {cfg.ATTR_FOLD} TRUE POSITIVES: mean and SD (ddof 1) of the lead share, "
              f"n ECGs with a non-zero map, n_zero_map excluded.")
    write_csv(imp_all, OUT / "lead_importance_all_positives.csv",
              f"As lead_importance.csv, over ALL fold {cfg.ATTR_FOLD} positives (true positives and false negatives).")
    for m in cfg.ATTR_METHODS:
        p = OUT / f"lead_importance_{m}.png"
        plot_heatmap(imp, m, p)
        write_note(p, f"Heatmap, classes x leads (PTB-XL order), mean lead share for {m} over fold {cfg.ATTR_FOLD} true "
                      f"positives; values written in cells; sequential blue scale. Values are those in lead_importance.csv.")

    # Step 6: agreement on true positives.
    agr = []
    for c in cfg.OUTCOMES:
        d = per_class[c]
        sh_g, sh_i = lead_shares(d["ggc"]), lead_shares(d["ig"])
        pr, sp = [], []
        for i in np.flatnonzero(d["tp"] == 1):
            pr.append(pearson(d["ggc"][i], np.abs(d["ig"][i])))
            sp.append(spearman(sh_g[i], sh_i[i]))
        pm, p1, p3 = q(pr)
        sm, s1, s3 = q(sp)
        agr.append({"class": c, "n": len(pr), "pearson_map_median": pm, "pearson_map_q1": p1, "pearson_map_q3": p3,
                    "pearson_map_n_undefined": int(np.isnan(pr).sum()), "spearman_shares_median": sm,
                    "spearman_shares_q1": s1, "spearman_shares_q3": s3, "spearman_shares_n_undefined": int(np.isnan(sp).sum())})
    agr = pd.DataFrame(agr)
    write_csv(agr, OUT / "agreement.csv",
              f"Per class, over fold {cfg.ATTR_FOLD} true positives (Arends 2026 approach): per ECG, Pearson correlation between "
              f"the Guided Grad-CAM abs map and the |IG| map (12 x {W} flattened), and Spearman correlation between their "
              f"12-lead share vectors; median, Q1, Q3 (numpy percentile, linear) over ECGs; n_undefined = constant map or "
              f"all-zero shares (excluded).")

    # Steps 7 and 8: draws from true positives (examples, then randomisation set).
    rng = np.random.default_rng(cfg.SEED)
    ex_rows, rand_sel = [], {}
    for c in cfg.OUTCOMES:
        d = per_class[c]
        tp_pos = np.flatnonzero(d["tp"] == 1)
        ex = rng.choice(tp_pos, cfg.ATTR_N_EXAMPLES, replace=False)
        rest = np.array([i for i in tp_pos if i not in set(ex)])
        rnd = rng.choice(rest, cfg.ATTR_N_RANDOMISATION, replace=False)
        rand_sel[c] = np.concatenate([ex, rnd])
        for j, i in enumerate(ex):
            ex_rows.append({"class": c, "role": "example", "draw": j + 1, "ecg_id": int(d["ids"][i]),
                            "prob": float(probs[d["idx"][i], cfg.OUTCOMES.index(c)]), "window_start": int(d["st"][i])})
        for j, i in enumerate(rnd):
            ex_rows.append({"class": c, "role": "randomisation", "draw": j + 1, "ecg_id": int(d["ids"][i]),
                            "prob": float(probs[d["idx"][i], cfg.OUTCOMES.index(c)]), "window_start": int(d["st"][i])})
    exdf = pd.DataFrame(ex_rows)

    # Step 7: cascading weight randomisation.
    rand_rows = []
    rmodel = copy.deepcopy(model)
    t0 = time.perf_counter()
    for step, layer in enumerate(cfg.ATTR_RANDOMISATION_LAYERS, start=1):
        torch.manual_seed(cfg.SEED)
        get_module(rmodel, layer).reset_parameters()
        for p in rmodel.parameters():
            p.requires_grad_(False)
        ex_r = Explainer(rmodel)
        for k, c in enumerate(cfg.OUTCOMES):
            d = per_class[c]
            sel = rand_sel[c]
            r = run_methods(ex_r, d["Xw"][sel], np.full(len(sel), k, dtype=np.int64))
            for m, new, ref in (("guided_gradcam_abs", r["ggc"], d["ggc"][sel]),
                                ("integrated_gradients", np.abs(r["ig"]), np.abs(d["ig"][sel]))):
                v = np.array([pearson(a, b) for a, b in zip(new, ref)])
                rand_rows.append({"class": c, "method": m, "step": step, "layer_randomised": layer,
                                  "mean_pearson": float(np.nanmean(v)) if (~np.isnan(v)).any() else np.nan,
                                  "n": len(v), "n_undefined": int(np.isnan(v).sum())})
        print(f"Randomisation step {step} ({layer}) done, {time.perf_counter() - t0:.1f} s", flush=True)
    rand = pd.DataFrame(rand_rows)
    write_csv(rand, OUT / "randomisation_check.csv",
              f"Cascading weight randomisation (Adebayo 2018; Arends 2026): per class, the {cfg.ATTR_N_EXAMPLES} examples plus "
              f"{cfg.ATTR_N_RANDOMISATION} further true positives; at each step one more layer (layer_randomised, output back to "
              f"first conv) is re-initialised (torch.manual_seed({cfg.SEED}), reset_parameters) on top of the earlier steps; both "
              f"methods recomputed on the same windows and class logits. mean_pearson = mean over ECGs of the Pearson correlation "
              f"between the randomised-model map and the trained-model map (IG: |IG| vs |IG|); n_undefined = constant map "
              f"(excluded from the mean). Report only; no stop rule.")

    # Step 8: example figures.
    for _, row in exdf[exdf["role"] == "example"].iterrows():
        c = row["class"]
        d = per_class[c]
        i = int(np.flatnonzero(d["ids"] == row["ecg_id"])[0])
        rec = test.iloc[d["idx"][i]]
        names = wfdb.rdheader(str(cfg.PTBXL_DIR / rec[cfg.FILENAME_COLUMN])).sig_name
        if names != EXPECTED_SIG_NAMES:
            fail(f"ecg_id {row['ecg_id']}: lead order {names}, expected {EXPECTED_SIG_NAMES}")
        sig_mv = d["Xw"][i].astype(np.float64) * sd + mean
        for m, maps in (("guided_gradcam_abs", d["ggc"]), ("integrated_gradients", np.abs(d["ig"]))):
            p = OUT / f"example_{c}_{row['draw']}_{m}.png"
            title = (f"ecg_id {row['ecg_id']}, {c}, {m}{' (|IG|)' if m == 'integrated_gradients' else ''}, "
                     f"prob {row['prob']:.3f}, window start {row['window_start']} ({row['window_start'] / cfg.CNN_SAMPLING_RATE_HZ:.2f} s)")
            plot_example(p, sig_mv, maps[i], title, int(row["window_start"]))
            write_note(p, f"Example {row['draw']} of {c} (true positive, drawn with default_rng({cfg.SEED})), {m}: the "
                          f"explained {W}-sample window in mV, 12 leads in PTB-XL order, with |attribution| as a shaded band "
                          f"behind each lead (one scale for the whole figure, surface = 0, dark blue = maximum).",
                       [f"ecg_id {row['ecg_id']}, prob {row['prob']!r}, window start {row['window_start']}"])
    write_csv(exdf, OUT / "examples.csv",
              f"Draws from fold {cfg.ATTR_FOLD} true positives with numpy default_rng({cfg.SEED}), classes in order "
              f"{cfg.OUTCOMES}: per class, rng.choice of {cfg.ATTR_N_EXAMPLES} examples, then rng.choice of "
              f"{cfg.ATTR_N_RANDOMISATION} from the remaining true positives (randomisation set = examples + these). "
              f"role, draw order, ecg_id, prob, window_start.")

    # Report.
    total = time.perf_counter() - t_start
    cols_imp = ["class", "lead", "mean_share", "sd_share", "n", "n_zero_map"]
    lines = ["Run 2, Model 3: CNN attribution (Guided Grad-CAM abs, integrated gradients)",
             f"Date run: {started:%Y-%m-%d %H:%M:%S}",
             f"Script: {SCRIPT} (Python {platform.python_version()} at {cfg.repo_path(sys.executable)}, torch {torch.__version__}, "
             f"threads {torch.get_num_threads()}, numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__})",
             "", "SETTINGS"] + settings_lines() + ["", "CHECKS"] + checks + [
             f"Grad-CAM layer output length: {tlen_seen} samples; resized to {W} by linear interpolation"
             if tlen_seen != W else f"Grad-CAM layer output length: {W} (no resizing)"] + comp_summary + [
             "Positives explained per class (TP / FN): " + "; ".join(
                 f"{c} {len(per_class[c]['ids'])} ({int(per_class[c]['tp'].sum())} / {int((per_class[c]['tp'] == 0).sum())})"
                 for c in cfg.OUTCOMES)]
    for m in cfg.ATTR_METHODS:
        lines += ["", f"LEAD IMPORTANCE, {m} (true positives)", table_text(imp[imp["method"] == m][cols_imp])]
    for m in cfg.ATTR_METHODS:
        lines += ["", f"LEAD IMPORTANCE, {m} (all positives)", table_text(imp_all[imp_all["method"] == m][cols_imp])]
    lines += ["", "AGREEMENT (true positives)", table_text(agr),
              "", "RANDOMISATION CHECK", table_text(rand),
              "", f"Run time: {total:.1f} s ({total / 60:.1f} min)"]
    RESULTS_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nOutputs in {OUT}")


def table_text(df):
    return df.to_string(index=False, float_format=lambda x: repr(float(x)), na_rep="")


if __name__ == "__main__":
    try:
        with cnn.KeepAwake():
            main()
    except (AttrError, cnn.Cnn2Error, run1.CnnError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
