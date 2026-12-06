#!/usr/bin/env python3
"""Manuscript figure: missed LVH and false LVH calls in women and men, for the seven methods.

Purpose : one full width figure for the paper. Panel (a) is the proportion of cardiologist LVH
          cases each method missed; panel (b) is the proportion of non-LVH records each method
          called LVH. Both are shown separately for women and men, with 95% intervals, and the
          women minus men gap is printed beside each method.
Method  : drawing only. Every number comes from a stored aggregate table and is plotted as it is
          stored. Nothing is recomputed, no model is read, no per-ECG file is opened. The one
          thing derived here is whether a gap interval excludes zero, which decides bold text.
Inputs  : results/lvh/lvh_agreement_sex.csv (fn_proportion and fp_proportion by sex, with
          intervals and the cell sizes) and results/lvh/lvh_gaps.csv (the women minus men gap).
          Settings from scripts/config.py section 24.
Outputs : in config.FIG_LVH_SEX_DIR (results/figures/): fig_lvh_sex.pdf, fig_lvh_sex.png at
          config.FIG_LVH_SEX_DPI, and fig_lvh_sex.txt. Stops if any of them already exists.
Usage   : .venv\\Scripts\\python.exe scripts/23_fig_lvh_sex.py
Rules   : - Read only on results/: no existing file is changed and nothing is downloaded.
          - The counts in the note are read from the tables, never typed.
          - Every plotted point and printed gap is checked against the stored value to
            config.FIG_LVH_SEX_CHECK_DECIMALS decimals, and the run stops on any mismatch.
          - Sex is a subgroup variable here, as everywhere in this project, never a model input.
          - The two sexes differ in marker shape and fill as well as colour, so the figure reads
            in black and white and for any colour vision.
          - A true minus sign (U+2212) in the figure; the .txt note uses "to" for ranges and no
            dash of any kind.
"""
import argparse
import datetime
import sys
from pathlib import Path

import matplotlib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg

matplotlib.use("Agg")                       # no display is needed and none is assumed
import matplotlib.pyplot as plt             # noqa: E402  (after the backend is fixed)
from matplotlib.lines import Line2D         # noqa: E402

SCRIPT = "scripts/23_fig_lvh_sex.py"
OUT = cfg.FIG_LVH_SEX_DIR
# Every method row, flattened from the groups, in the order they are drawn top to bottom.
METHODS = [(source, label, group)
           for group, members in cfg.FIG_LVH_SEX_GROUPS for source, label in members]


class FigureError(Exception):
    pass


def fail(msg):
    raise FigureError(f"{SCRIPT}: {msg}")


def rel(p):
    return Path(p).resolve().relative_to(cfg.ROOT).as_posix()


# ---------------------------------------------------------------- step 0: nothing is overwritten
def check_targets():
    existing = [t for t in cfg.FIG_LVH_SEX_TARGETS if (OUT / t).exists()]
    if existing:
        fail(f"these outputs already exist and are not overwritten: {', '.join(existing)}")
    return f"Step 0: none of the {len(cfg.FIG_LVH_SEX_TARGETS)} target files exists yet (OK)"


# ---------------------------------------------------------------- step 1: the stored values
def load_values(log):
    # The per-sex estimates and their intervals, and the cell sizes used in the note. Only the two
    # discordance measures and the seven compared sources are taken.
    if not cfg.FIG_LVH_SEX_SOURCE_SEX.exists():
        fail(f"missing {rel(cfg.FIG_LVH_SEX_SOURCE_SEX)}")
    if not cfg.FIG_LVH_SEX_SOURCE_GAP.exists():
        fail(f"missing {rel(cfg.FIG_LVH_SEX_SOURCE_GAP)}")
    by_sex = pd.read_csv(cfg.FIG_LVH_SEX_SOURCE_SEX, float_precision="round_trip")
    gaps = pd.read_csv(cfg.FIG_LVH_SEX_SOURCE_GAP, float_precision="round_trip")

    measures = [p["measure"] for p in cfg.FIG_LVH_SEX_PANELS]
    sources = [s for s, _, _ in METHODS]
    missing = sorted(set(sources) - set(by_sex["source"]))
    if missing:
        fail(f"{rel(cfg.FIG_LVH_SEX_SOURCE_SEX)} has no rows for {missing}")

    # points[(measure, source, sex)] = (estimate, ci_low, ci_high)
    points = {}
    for sex, stratum in cfg.FIG_LVH_SEX_STRATA.items():
        for measure in measures:
            sub = by_sex[(by_sex["stratum"] == stratum) & (by_sex["measure"] == measure)]
            for source in sources:
                row = sub[sub["source"] == source]
                if len(row) != 1:
                    fail(f"{rel(cfg.FIG_LVH_SEX_SOURCE_SEX)}: {len(row)} rows for {stratum}, "
                         f"{source}, {measure}; expected exactly 1")
                r = row.iloc[0]
                points[(measure, source, sex)] = (float(r["estimate"]), float(r["ci_low"]),
                                                  float(r["ci_high"]))

    # gap[(measure, source)] = (estimate, ci_low, ci_high)
    gsub = gaps[(gaps["stratum_kind"] == cfg.FIG_LVH_SEX_GAP_KIND)
                & (gaps["stratum"] == cfg.FIG_LVH_SEX_GAP_STRATUM)]
    if gsub.empty:
        fail(f"{rel(cfg.FIG_LVH_SEX_SOURCE_GAP)} has no rows with stratum_kind "
             f"'{cfg.FIG_LVH_SEX_GAP_KIND}' and stratum '{cfg.FIG_LVH_SEX_GAP_STRATUM}'")
    gap = {}
    for measure in measures:
        for source in sources:
            row = gsub[(gsub["source"] == source) & (gsub["measure"] == measure)]
            if len(row) != 1:
                fail(f"{rel(cfg.FIG_LVH_SEX_SOURCE_GAP)}: {len(row)} gap rows for {source}, "
                     f"{measure}; expected exactly 1")
            r = row.iloc[0]
            gap[(measure, source)] = (float(r["estimate"]), float(r["ci_low"]),
                                      float(r["ci_high"]))

    # The caption counts, read from the same table rather than typed. Every row of a stratum
    # carries the same cell size, so one distinct value per stratum is expected.
    sizes = {}
    for sex, stratum in cfg.FIG_LVH_SEX_STRATA.items():
        cell = by_sex[by_sex["stratum"] == stratum][["n_ecgs", "cardiologist_positives"]]
        unique = cell.drop_duplicates()
        if len(unique) != 1:
            fail(f"{rel(cfg.FIG_LVH_SEX_SOURCE_SEX)}: stratum '{stratum}' reports "
                 f"{len(unique)} different cell sizes; expected one")
        sizes[sex] = (int(unique.iloc[0]["n_ecgs"]),
                      int(unique.iloc[0]["cardiologist_positives"]))

    log.append(f"Step 1: read {len(points)} stored points and {len(gap)} stored gaps from "
               f"{rel(cfg.FIG_LVH_SEX_SOURCE_SEX)} and {rel(cfg.FIG_LVH_SEX_SOURCE_GAP)}")
    log.append("Step 1: cell sizes read from the table: "
               + "; ".join(f"{sex} {n} ECGs, {pos} with LVH" for sex, (n, pos) in sizes.items()))
    return points, gap, sizes


# ---------------------------------------------------------------- step 2: text helpers
def signed(value):
    # A true minus sign, so the figure does not carry a hyphen where a minus belongs.
    text = f"{value:.{cfg.FIG_LVH_SEX_GAP_DECIMALS}f}"
    return text.replace("-", cfg.FIG_LVH_SEX_MINUS)


def gap_text(estimate, low, high):
    return f"{signed(estimate)} ({signed(low)} to {signed(high)})"


def excludes_zero(low, high):
    # Bold marks an interval that does not contain zero. This is the only thing derived here, and
    # it is a comparison, not a new number.
    return not (low <= 0.0 <= high)


# ---------------------------------------------------------------- step 3: the figure
def draw(points, gap, log):
    # Type and weights first, so every element inherits them.
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": cfg.FIG_LVH_SEX_FONT,
        "font.size": cfg.FIG_LVH_SEX_LABEL_PT,
        "axes.linewidth": cfg.FIG_LVH_SEX_LINE_PT,
        "xtick.major.width": cfg.FIG_LVH_SEX_LINE_PT,
        "ytick.major.width": cfg.FIG_LVH_SEX_LINE_PT,
        "lines.linewidth": cfg.FIG_LVH_SEX_LINE_PT,
        "pdf.fonttype": cfg.FIG_LVH_SEX_PDF_FONTTYPE,
        "ps.fonttype": cfg.FIG_LVH_SEX_PDF_FONTTYPE,
        "axes.unicode_minus": True,
    })

    # The y positions, top to bottom: a heading row for each group, then its methods. Rows are
    # numbered downwards and the axis is inverted, so the first group sits at the top.
    y_of, tick_pos, tick_text, bold_ticks = {}, [], [], []
    row = 0.0
    for group, members in cfg.FIG_LVH_SEX_GROUPS:
        tick_pos.append(row)
        tick_text.append(group)
        bold_ticks.append(True)
        row += 1.0
        for source, label in members:
            y_of[source] = row
            tick_pos.append(row)
            tick_text.append(cfg.FIG_LVH_SEX_METHOD_INDENT + label)
            bold_ticks.append(False)
            row += 1.0
    top, bottom = -0.6, row - 0.4

    fig = plt.figure(figsize=(cfg.FIG_LVH_SEX_WIDTH_IN, cfg.FIG_LVH_SEX_HEIGHT_IN))
    grid = fig.add_gridspec(1, len(cfg.FIG_LVH_SEX_WIDTH_RATIOS),
                            width_ratios=cfg.FIG_LVH_SEX_WIDTH_RATIOS,
                            wspace=cfg.FIG_LVH_SEX_WSPACE, **cfg.FIG_LVH_SEX_MARGINS)

    drawn, printed = [], []
    for pi, panel in enumerate(cfg.FIG_LVH_SEX_PANELS):
        ax = fig.add_subplot(grid[0, 2 * pi])
        text_ax = fig.add_subplot(grid[0, 2 * pi + 1], sharey=ax)

        # Light vertical gridlines only; no horizontal rule anywhere.
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color=cfg.FIG_LVH_SEX_GRID_COLOUR,
                      linewidth=cfg.FIG_LVH_SEX_GRID_WIDTH)
        ax.yaxis.grid(False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

        for source, label, group in METHODS:
            y = y_of[source]
            # The thin grey line joining a method's two points, drawn first so it sits behind.
            xs = [points[(panel["measure"], source, sex)][0] for sex in cfg.FIG_LVH_SEX_ORDER]
            ys = [y + cfg.FIG_LVH_SEX_STYLE[sex]["offset"] for sex in cfg.FIG_LVH_SEX_ORDER]
            ax.plot(xs, ys, color=cfg.FIG_LVH_SEX_JOIN_COLOUR,
                    linewidth=cfg.FIG_LVH_SEX_JOIN_WIDTH, zorder=2)
            for sex in cfg.FIG_LVH_SEX_ORDER:
                style = cfg.FIG_LVH_SEX_STYLE[sex]
                est, lo, hi = points[(panel["measure"], source, sex)]
                yy = y + style["offset"]
                # The stored interval, as a horizontal bar with caps.
                ax.errorbar(est, yy, xerr=[[est - lo], [hi - est]], fmt="none",
                            ecolor=style["colour"], elinewidth=cfg.FIG_LVH_SEX_LINE_PT,
                            capsize=cfg.FIG_LVH_SEX_CAP_SIZE,
                            capthick=cfg.FIG_LVH_SEX_LINE_PT, zorder=3)
                ax.plot([est], [yy], marker=style["marker"],
                        markersize=cfg.FIG_LVH_SEX_MARKER_SIZE,
                        markerfacecolor=style["colour"] if style["filled"] else "white",
                        markeredgecolor=style["colour"],
                        markeredgewidth=cfg.FIG_LVH_SEX_LINE_PT, linestyle="none", zorder=4)
                drawn.append((panel["measure"], source, sex, est, lo, hi))

            # The gap, in its own column so it can never cover the data.
            est, lo, hi = gap[(panel["measure"], source)]
            bold = cfg.FIG_LVH_SEX_BOLD_EXCLUDES_ZERO and excludes_zero(lo, hi)
            text_ax.text(1.0, y, gap_text(est, lo, hi), ha="right", va="center",
                         fontsize=cfg.FIG_LVH_SEX_GAP_PT,
                         fontweight="bold" if bold else "normal")
            printed.append((panel["measure"], source, est, lo, hi, bold))

        ax.set_xlim(*panel["xlim"])
        ax.set_xticks(panel["xticks"])
        ax.set_ylim(bottom, top)                       # inverted: the first group is at the top
        ax.set_yticks(tick_pos)
        ax.set_yticklabels(tick_text if pi == 0 else [""] * len(tick_pos))
        ax.tick_params(axis="y", length=0)
        if pi == 0:
            for label_obj, is_bold in zip(ax.get_yticklabels(), bold_ticks):
                label_obj.set_fontweight("bold" if is_bold else "normal")
                label_obj.set_horizontalalignment("left")
            # Push the labels clear of the axis, left aligned so the groups line up.
            ax.tick_params(axis="y", pad=cfg.FIG_LVH_SEX_WIDTH_IN * 15)
        ax.set_xlabel(panel["xlabel"], fontsize=cfg.FIG_LVH_SEX_LABEL_PT)

        # The panel label. Not a figure title: the caption carries the title.
        ax.text(0.0, 1.03, f"({panel['letter']}) {panel['heading']}", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=cfg.FIG_LVH_SEX_LABEL_PT, fontweight="bold")
        text_ax.text(1.0, 1.03, cfg.FIG_LVH_SEX_GAP_HEADER, transform=text_ax.transAxes,
                     ha="right", va="bottom", fontsize=cfg.FIG_LVH_SEX_GAP_PT)

        # The gap column is text only.
        text_ax.set_xlim(0.0, 1.0)
        text_ax.axis("off")

        if pi == 0:
            handles = [Line2D([], [], marker=cfg.FIG_LVH_SEX_STYLE[s]["marker"],
                              color=cfg.FIG_LVH_SEX_STYLE[s]["colour"],
                              markerfacecolor=(cfg.FIG_LVH_SEX_STYLE[s]["colour"]
                                               if cfg.FIG_LVH_SEX_STYLE[s]["filled"] else "white"),
                              markeredgecolor=cfg.FIG_LVH_SEX_STYLE[s]["colour"],
                              markersize=cfg.FIG_LVH_SEX_MARKER_SIZE,
                              markeredgewidth=cfg.FIG_LVH_SEX_LINE_PT,
                              linestyle="none", label=s.capitalize())
                       for s in cfg.FIG_LVH_SEX_ORDER]
            ax.legend(handles=handles, loc=cfg.FIG_LVH_SEX_LEGEND_LOC, frameon=False,
                      fontsize=cfg.FIG_LVH_SEX_LABEL_PT, handletextpad=0.4,
                      borderaxespad=0.3, labelspacing=0.3)

    log.append(f"Step 2: drew {len(drawn)} points and printed {len(printed)} gaps, "
               f"{sum(1 for p in printed if p[5])} of them bold because the interval excludes 0")
    return fig, drawn, printed


# ---------------------------------------------------------------- step 4: the checks
def check_drawn(drawn, printed, points, gap, log):
    # Every plotted point and printed gap must equal the stored value at the agreed precision.
    nd = cfg.FIG_LVH_SEX_CHECK_DECIMALS
    bad = []
    for measure, source, sex, est, lo, hi in drawn:
        stored = points[(measure, source, sex)]
        for name, mine, theirs in zip(("estimate", "ci_low", "ci_high"), (est, lo, hi), stored):
            if round(mine, nd) != round(theirs, nd):
                bad.append(f"point {source} {sex} {measure} {name}: drew {mine}, stored {theirs}")
    for measure, source, est, lo, hi, _ in printed:
        stored = gap[(measure, source)]
        for name, mine, theirs in zip(("estimate", "ci_low", "ci_high"), (est, lo, hi), stored):
            if round(mine, nd) != round(theirs, nd):
                bad.append(f"gap {source} {measure} {name}: printed {mine}, stored {theirs}")
    if bad:
        fail(f"check failed at {nd} decimals:\n  " + "\n  ".join(bad[:20]))
    log.append(f"Check: all {len(drawn)} plotted points and {len(printed)} printed gaps equal "
               f"the stored values to {nd} decimals (PASS)")


def check_no_dashes(fig, log):
    # No em dash and no en dash anywhere in the figure. The minus sign U+2212 is neither and is
    # what the gap text uses.
    found = []
    for text in fig.findobj(matplotlib.text.Text):
        s = text.get_text()
        if "—" in s or "–" in s:
            found.append(s)
    if found:
        fail(f"{len(found)} pieces of figure text carry an em dash or an en dash, "
             f"for example {found[0]!r}")
    log.append("Check: no em dash and no en dash anywhere in the figure (PASS)")


# ---------------------------------------------------------------- step 5: write
def write_note(sizes, drawn, printed, log, started):
    # "to" for every range and no dash of any kind, as the brief asks. A negative number keeps a
    # plain ASCII minus here; the true minus sign belongs in the figure.
    panels = {p["measure"]: p for p in cfg.FIG_LVH_SEX_PANELS}
    lines = [
        f"{cfg.FIG_LVH_SEX_STEM}.pdf and {cfg.FIG_LVH_SEX_STEM}.png",
        f"Built: {started:%Y-%m-%d %H:%M:%S} by {SCRIPT}",
        f"Date built: {started:%Y-%m-%d}",
        "",
        "WHAT IT IS",
        "One manuscript figure, full text width, of how often each of the seven methods missed a "
        "cardiologist LVH diagnosis and how often it called LVH where the cardiologists did not, "
        "shown separately for women and for men on the fold 10 evaluation set.",
        "",
        "SOURCE FILES",
        f"  {rel(cfg.FIG_LVH_SEX_SOURCE_SEX)}: the per sex estimates and their 95% intervals, "
        "and the cell sizes quoted below.",
        f"  {rel(cfg.FIG_LVH_SEX_SOURCE_GAP)}: the women minus men gap and its 95% interval, "
        f"rows with stratum_kind '{cfg.FIG_LVH_SEX_GAP_KIND}' and stratum "
        f"'{cfg.FIG_LVH_SEX_GAP_STRATUM}'.",
        "Every value in the figure is copied from one of these two files and plotted as stored. "
        "Nothing was recomputed and no per-ECG file was opened.",
        "",
        "WHAT EACH ELEMENT SHOWS",
        f"  Panel (a), {panels['fn_proportion']['heading']}: fn_proportion, the share of the "
        "cardiologist LVH cases in that group that the method did not call. Scale "
        f"{panels['fn_proportion']['xlim'][0]} to {panels['fn_proportion']['xlim'][1]}.",
        f"  Panel (b), {panels['fp_proportion']['heading']}: fp_proportion, the share of the "
        "records without a cardiologist LVH diagnosis that the method did call. Scale "
        f"{panels['fp_proportion']['xlim'][0]} to {panels['fp_proportion']['xlim'][1]}. The two "
        "panels use different scales, which both axis labels state.",
        "  A marker is the stored estimate and the bar through it is the stored 95% interval.",
        "  Filled circle in vermillion: women. Open square in blue: men. The shape and the fill "
        "carry the distinction on their own, so the figure reads in black and white.",
        "  The thin grey line joins the two sexes of one method, to show the distance between "
        "them.",
        "  The text at the right of each panel is the women minus men gap with its 95% interval, "
        "from the gaps file. It is printed in bold where the interval excludes zero; that "
        "comparison is the only thing worked out while drawing.",
        "  Methods are grouped as guideline criteria, the commercial algorithm and the learned "
        "models, in the order the paper discusses them.",
        "",
        "EVALUATION SET (read from the source file, not typed)",
    ]
    lines += [f"  {sex.capitalize()}: {n} ECGs, {pos} with a cardiologist LVH diagnosis"
              for sex, (n, pos) in sizes.items()]
    lines += [
        "",
        "FORMAT",
        f"  {cfg.FIG_LVH_SEX_WIDTH_IN} in wide by {cfg.FIG_LVH_SEX_HEIGHT_IN} in tall, the full "
        "text width of an IEEE two column page.",
        f"  Font {cfg.FIG_LVH_SEX_FONT[0]}, {cfg.FIG_LVH_SEX_LABEL_PT} pt for labels and "
        f"{cfg.FIG_LVH_SEX_GAP_PT} pt for the gap text; lines {cfg.FIG_LVH_SEX_LINE_PT} pt.",
        f"  fig_lvh_sex.pdf is vector with TrueType fonts (pdf.fonttype "
        f"{cfg.FIG_LVH_SEX_PDF_FONTTYPE}); fig_lvh_sex.png is {cfg.FIG_LVH_SEX_DPI} dpi.",
        "  Light vertical gridlines only. No title inside the figure: the caption carries it.",
        "",
        "CHECKS",
    ]
    lines += [f"  {line}" for line in log]
    lines += [
        "",
        "SETTINGS",
        "  scripts/config.py section 24 (FIG_LVH_SEX_*). The script holds none of its own.",
        f"  Methods, in figure order: "
        + "; ".join(f"{group}: {', '.join(label for _, label in members)}"
                    for group, members in cfg.FIG_LVH_SEX_GROUPS),
        f"  Colours: women {cfg.FIG_LVH_SEX_STYLE['women']['colour']}, "
        f"men {cfg.FIG_LVH_SEX_STYLE['men']['colour']} (Okabe-Ito).",
        "",
    ]
    text = "\n".join(lines) + "\n"
    for bad in ("—", "–"):
        if bad in text:
            fail("the .txt note carries an em dash or an en dash")
    (OUT / f"{cfg.FIG_LVH_SEX_STEM}.txt").write_text(text, encoding="utf-8")


def main():
    started = datetime.datetime.now()
    log = [check_targets()]
    points, gap, sizes = load_values(log)
    fig, drawn, printed = draw(points, gap, log)
    check_drawn(drawn, printed, points, gap, log)
    check_no_dashes(fig, log)

    OUT.mkdir(parents=True, exist_ok=True)
    pdf = OUT / f"{cfg.FIG_LVH_SEX_STEM}.pdf"
    png = OUT / f"{cfg.FIG_LVH_SEX_STEM}.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=cfg.FIG_LVH_SEX_DPI)
    plt.close(fig)
    write_note(sizes, drawn, printed, log, started)

    for line in log:
        print(line, flush=True)
    print(f"{SCRIPT}: wrote {rel(pdf)}, {rel(png)} and "
          f"{rel(OUT / (cfg.FIG_LVH_SEX_STEM + '.txt'))}", flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    try:
        main()
    except FigureError as e:
        print(f"STOPPED: {e}", flush=True)
        sys.exit(1)
