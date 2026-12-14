#!/usr/bin/env python3
"""Plot the comparisons and the connectivity ablation from aggregate statistics."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RES_DIR = ROOT / "results"
DEFAULT_FIG_DIR = ROOT / "figures"
DS_ORDER = ("Synthetic", "NYC", "TKY")
CITIES = DS_ORDER[1:]
FULL, NP = "DPDC-SW", "NP-DPDC"
PRIVATE = (FULL, "DP-DBSCAN", "MOSAIC", "DP-DBSCAN-Reuse")
FOREST = (FULL, "w/o EADF", "w/o Expiration")
BACKEND = {FULL: "DPDC-SW (EADF)", "w/o EADF": "w/o EADF (FullRebuild)",
           "w/o Expiration": "w/o Expiration"}

# Keep method identities fixed across experiments. Only the complete method
# belongs in both the comparison and ablation figures.
STYLE = {
    FULL: ("#D55E00", "o", "-"),
    "DP-DBSCAN": ("#0072B2", "s", "-"),
    "MOSAIC": ("#009367", "^", "-"),
    "DP-DBSCAN-Reuse": ("#D99800", "D", "-"),
    NP: ("#383838", "None", "--"),
    "w/o EADF": ("#53699D", "s", "--"),
    "w/o Expiration": ("#00866D", "^", "-."),
}
NAMES = {NP: "Non-Private", "MOSAIC": "Mosaic"}
X_TITLE = {"epsilon": r"Privacy budget $\epsilon$", "window_size": r"Window size $w$",
           "grid_size": r"Grid side $G$"}
X_VALUES = {"epsilon": [0.1, 0.25, 0.5, 1, 2, 4, 8], "window_size": [4, 8, 12, 16, 20],
            "grid_size": [48, 76, 104, 132, 160]}
Y_TITLE = {"ARI_db": r"$\mathrm{ARI}_{\mathrm{DB}}$", "ARI_grid": r"$\mathrm{ARI}_{\mathrm{grid}}$",
           "event_F1_grid": r"Event $\mathrm{F1}_{\mathrm{grid}}$", "runtime_ms": "Time (ms)"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.4, "axes.labelsize": 7.4,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.labelpad": 1.4,
    "axes.linewidth": 0.55, "axes.edgecolor": "#404040", "axes.axisbelow": True,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2,
    "ytick.major.size": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "grid.color": "#DDDDDD", "grid.linewidth": 0.4, "lines.linewidth": 1.05,
    "lines.markersize": 3.1, "lines.markeredgewidth": 0.35, "lines.markeredgecolor": "white",
    "figure.facecolor": "white", "axes.facecolor": "white", "pdf.fonttype": 42,
    "ps.fonttype": 42, "axes.unicode_minus": True,
})


def layout(rows, cols, *, wide=False, panel_h=53, gap=17, left=27, top=17):
    """All layout distances are in points at the final IEEE column width."""
    width, bottom, row_gap = (510 if wide else 252), 32, 38
    height = top + rows * panel_h + (rows - 1) * row_gap + bottom
    panel_w = (width - left - 5 - (cols - 1) * gap) / cols
    fig, axes = plt.subplots(rows, cols, squeeze=False, figsize=(width / 72, height / 72))
    fig.subplots_adjust(left=left / width, right=1 - 5 / width, top=1 - top / height,
                        bottom=bottom / height, wspace=gap / panel_w, hspace=row_gap / panel_h)
    for ax in axes.flat:
        ax.grid(True)
        ax.margins(y=0.085)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    return fig, axes


def panel(ax, index, title):
    ax.annotate(f"({chr(97 + index)}) {title}", (0.5, 0), xycoords="axes fraction",
                xytext=(0, -22), textcoords="offset points", annotation_clip=False,
                va="top", ha="center", fontsize=7.4)


def style(key):
    color, marker, ls = STYLE[key]
    return dict(color=color, marker=marker, ls=ls, label=NAMES.get(key, key))


def save(fig, out, keys=(), extra=()):
    if keys:
        plotted = {line.get_label() for ax in fig.axes for line in ax.lines}
        if any(m.startswith("w/o ") for m in plotted) and plotted & ({NAMES.get(k, k) for k in PRIVATE[1:]} | {NAMES[NP]}):
            raise ValueError("Comparison methods and ablations must be in separate figures")
        handles = [Line2D([], [], **style(k)) for k in keys] + list(extra)
        legend = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1),
                            ncol=len(handles), frameon=False, borderaxespad=0, borderpad=0.2,
                            handlelength=1.35, handletextpad=0.3, columnspacing=0.72,
                            fontsize=6.25 if len(handles) == 5 else 7.1)
        fig.canvas.draw()
        if legend.get_window_extent().width > fig.bbox.width:
            raise ValueError(f"Legend wider than print width in {out.name}")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.022)
    plt.close(fig)


def series(df, xkey, ykey):
    data = df.sort_values(xkey)
    x = data[xkey].to_numpy(float)
    y = data[ykey].to_numpy(float)
    if not np.array_equal(x, X_VALUES[xkey]) or not np.isfinite(y).all():
        raise ValueError(f"Incomplete or duplicate series for {xkey}, {ykey}")
    return x, y


def line(ax, data, key, xkey, metric, band=False):
    x, y = series(data, xkey, metric + "_mean")
    if band:
        _, sd = series(data, xkey, metric + "_std")
        # ARI can be negative. Let the axes include the entire measured band.
        ax.fill_between(x, y - sd, y + sd, color=STYLE[key][0], lw=0, alpha=0.13)
    ax.plot(x, y, **style(key), zorder=5 if key == FULL else 3)


def xaxis(ax, key):
    ticks = X_VALUES[key]
    if key == "epsilon":
        ax.set_xscale("log", base=2)
        ticks = [0.1, 0.5, 1, 2, 8]
    ax.set_xticks(ticks, [f"{n:g}" for n in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    if key == "epsilon":
        ax.set_xticks([0.25, 4], minor=True)
        ax.set_xticklabels([], minor=True)
    ax.set_xlabel(X_TITLE[key])
    ax.margins(x=0.065 if key != "grid_size" else 0.09)


def metric_scale(ax, low, high, ticks):
    """Keep related panels comparable without clipping new results."""
    lo, hi = ax.dataLim.intervaly
    margin = (high - low) * 0.04
    ax.set_ylim(min(low, lo - margin), max(high, hi + margin))
    if low <= lo and hi <= high:
        ax.set_yticks(ticks)


def measurement(ax, df, ds, xkey, metric, methods, *, ylabel=True):
    sub = df[df.dataset == ds]
    for method in methods:
        rows = sub[sub.method == method]
        if method == NP:
            if metric.startswith("ARI"):
                if xkey == "epsilon":
                    ax.axhline(rows[metric + "_mean"].item(), lw=0.85, **style(NP))
                else:
                    line(ax, rows, NP, xkey, metric)
            continue
        line(ax, rows, method, xkey, metric, band=(metric != "runtime_ms"))
    xaxis(ax, xkey)
    if ylabel:
        ax.set_ylabel(Y_TITLE[metric])
    if metric.startswith("ARI") and xkey == "epsilon":
        metric_scale(ax, -0.15 if NP in methods else -0.03, 1.06, [0, 0.25, 0.5, 0.75, 1])
    elif metric == "event_F1_grid":
        metric_scale(ax, -0.05, 1.02, [0, 0.25, 0.5, 0.75, 1])
    elif metric.startswith("ARI"):
        metric_scale(ax, 0.06, 1.02, [0.2, 0.4, 0.6, 0.8, 1])
    elif metric == "runtime_ms":
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())


def comparison(df, out, xkey, metrics, datasets=DS_ORDER, reference=False):
    methods = PRIVATE + ((NP,) if reference else ())
    fig, axes = layout(len(metrics), len(datasets), panel_h=53,
                       gap=21, left=28)
    for row, metric in enumerate(metrics):
        for col, ds in enumerate(datasets):
            ax = axes[row, col]
            measurement(ax, df, ds, xkey, metric, methods, ylabel=(col == 0))
            panel(ax, row * len(datasets) + col, ds)
    save(fig, out, methods)


def connectivity_ablation(grid, out):
    """Two cities, five measured grid sizes and three connectivity metrics."""
    # Component recomputation never searches for replacement edges.
    configs = (
        ("conn_ms_mean", "Time (ms)", "Time"),
        ("rep_links_mean", "Links per step", "Links"),
        ("rep_probes_mean", "Probes per step", "Probes"),
    )
    fig, axes = layout(2, 3, panel_h=46, gap=29, left=20, top=16)
    for row, city in enumerate(CITIES):
        for col, (metric, ylabel, title) in enumerate(configs):
            ax = axes[row, col]
            for method in (FOREST if col == 0 else FOREST[::2]):
                subset = grid[(grid.dataset == city) & (grid.backend == BACKEND[method])]
                line(ax, subset, method, "grid_size", metric)
            xaxis(ax, "grid_size")
            ax.set_xlim(40, 168)
            ymax = ax.dataLim.ymax
            ax.set_ylim(-0.07 * ymax, 1.12 * ymax)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=3))
            ax.tick_params(axis="both", labelsize=6.2, pad=1.1)
            ax.set_ylabel(ylabel, fontsize=6.8)
            ax.set_xlabel(X_TITLE["grid_size"], fontsize=6.9)
            panel(ax, row * 3 + col, f"{title} ({city})")
    save(fig, out, FOREST)


def fmt_ms(mean: float, std: float, digits: int = 3) -> str:
    if math.isnan(mean):
        return "--"
    if math.isnan(std) or std == 0.0:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f}$\\pm${std:.{digits}f}"


def generate_latex_tables(res_dir: Path, out_tex: Path, df5a: pd.DataFrame) -> None:
    """Write the main comparison and measured connectivity rows for inspection."""

    df1 = pd.read_csv(res_dir / "exp1_privacy_summary.csv")
    wil_path = res_dir / "exp1_wilcoxon.csv"
    wil1 = pd.read_csv(wil_path) if wil_path.exists() and wil_path.stat().st_size > 10 else pd.DataFrame(columns=["dataset", "epsilon", "competitor", "metric", "p_value"])

    lines: List[str] = ["% === Main comparison and connectivity rows ===\n"]
    lines.append("% --- TABLE: MAIN COMPARISON AT EPS=1.0 ---")
    for ds in DS_ORDER:
        lines.append(f"% Dataset: {ds}")
        sub = df1[(df1["dataset"] == ds) & ((df1["epsilon"] == 1.0) | (df1["method"] == "NP-DPDC"))]
        wsub = wil1[(wil1["dataset"] == ds) & (wil1["epsilon"] == 1.0)]
        for m in ("NP-DPDC", "DPDC-SW", "DP-DBSCAN-Reuse", "DP-DBSCAN", "MOSAIC"):
            r = sub[sub["method"] == m]
            if r.empty:
                continue
            r = r.iloc[0]
            star = ""
            if m not in {"NP-DPDC", "DPDC-SW"}:
                wr = wsub[(wsub["competitor"] == m) & (wsub["metric"] == "ARI_db")]
                if not wr.empty and wr.iloc[0]["p_value"] < 0.01:
                    star = "$^\\dagger$"
                elif not wr.empty and wr.iloc[0]["p_value"] < 0.05:
                    star = "$^*$"
            lines.append(
                f"{ds} & {NAMES.get(m, m)} & "
                f"{fmt_ms(r['ARI_db_mean'], r['ARI_db_std'])}{star} & "
                f"{fmt_ms(r['ARI_grid_mean'], r['ARI_grid_std'])} & "
                f"{fmt_ms(r['AMI_db_mean'], r['AMI_db_std'])} & "
                f"{fmt_ms(r['adj_var_mean'], r['adj_var_std'])} & "
                f"{fmt_ms(r['event_F1_grid_mean'], r['event_F1_grid_std'])} & "
                f"{r['runtime_ms_mean']:.2f} & {r['peak_mem_mb_mean']:.2f} \\\\"
            )

    lines.append("\n% --- TABLE: EADF GRID SCALABILITY ---")
    for _, r in df5a.sort_values(["dataset", "grid_size", "backend"]).iterrows():
        lines.append(
            f"{r['dataset']} & {int(r['grid_size'])}x{int(r['grid_size'])} & {r['backend']} & "
            f"{r['active_cores_mean']:.0f} & {r['conn_ms_mean_mean']:.2f} & {r['conn_ms_p95_mean']:.2f} & "
            f"{r['horizon_ms_mean_mean']:.2f} & {r['rep_links_mean_mean']:.1f} & {r['rep_probes_mean_mean']:.1f} & "
            f"{r['peak_conn_mem_mb_mean']:.2f} \\\\"
        )
    out_tex.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--res-dir", type=Path, default=DEFAULT_RES_DIR, help="Directory containing aggregate CSV files")
    parser.add_argument("--grid-dir", type=Path, help="Directory containing the five-resolution connectivity sweep")
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR, help="Directory for generated PDFs and LaTeX rows")
    args = parser.parse_args()

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    data, out = args.res_dir, args.fig_dir
    grid_dir = args.grid_dir or data
    grid = pd.read_csv(grid_dir / "exp5a_eadf_grid_summary.csv")
    privacy = pd.read_csv(data / "exp1_privacy_summary.csv")
    window = pd.read_csv(data / "exp2_window_summary.csv")
    comparison(privacy, out / "privacy_utility.pdf", "epsilon",
               ("ARI_db", "ARI_grid"), reference=True)
    comparison(window, out / "window_sensitivity.pdf", "window_size",
               ("ARI_db", "runtime_ms"), reference=True)
    comparison(privacy, out / "event_quality.pdf", "epsilon", ("event_F1_grid",))
    connectivity_ablation(grid, out / "eadf_scalability.pdf")
    generate_latex_tables(data, out / "table_rows.tex", grid)
    print(f"Generated 3 method comparisons and 1 connectivity ablation in {out}")


if __name__ == "__main__":
    main()
