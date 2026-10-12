"""Paper figures from the saved run CSVs. Reads runs/*.csv, writes PNGs to outputs/ only.

ROC, plane comparison and calibration use the held-out test split (226 exams) scored by the
v2 checkpoints; training curves and sanity checks use the v2 sagittal runs (fit/val split).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from dataset import ROOT, TASKS

RUNS_DIR = ROOT / "runs"
OUT_DIR = ROOT / "outputs"
DPI = 300
PREDICTIONS = RUNS_DIR / "test_predictions.csv"
TEST_RESULTS = RUNS_DIR / "test_results.csv"
TRAINING_RUN = RUNS_DIR / "v2_sagittal_results.csv"
SHUFFLE_SEEDS = [42, 1, 2]
SHUFFLE_RUN = "v2_sagittal_shuffle_seed{seed}_results.csv"
OVERFIT_RUN = RUNS_DIR / "v2_sagittal_overfit_results.csv"

# Figures are drawn ~7 in wide; at 14 pt base they print at ~7 pt when scaled to half page width.
plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 14,
    "xtick.labelsize": 12.5,
    "ytick.labelsize": 12.5,
    "legend.fontsize": 11.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.0,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
    "legend.frameon": False,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
})

# Fixed per-method encoding. Greyscale levels step ~0 / 28 / 47 / 64 % so the four
# stay apart without colour; line style, marker and hatch differ as well.
STYLE = {
    "axial":    {"color": "#1B4F9C", "ls": "--", "marker": "s", "hatch": "///"},
    "coronal":  {"color": "#E69F00", "ls": ":",  "marker": "^", "hatch": "..."},
    "sagittal": {"color": "#D55E00", "ls": "-.", "marker": "D", "hatch": "\\\\\\"},
    "average":  {"color": "#111111", "ls": "-",  "marker": "o", "hatch": ""},
}
METHODS = ["axial", "coronal", "sagittal", "average"]
REF_COLOR = "#8C8C8C"
INK = "#222222"


def latest_run(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df[df["run_id"] == df["run_id"].iloc[-1]].sort_values("epoch")


def method_probs(preds: pd.DataFrame, task: str) -> dict[str, np.ndarray]:
    planes = {p: preds[f"{p}_{task}"].to_numpy() for p in METHODS[:3]}
    planes["average"] = np.mean(list(planes.values()), axis=0)
    return planes


def label_name(task: str) -> str:
    return "ACL" if task == "acl" else task


def save(fig, name: str) -> None:
    fig.savefig(OUT_DIR / name)
    plt.close(fig)


def roc_curves(preds: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=True)
    for ax, task in zip(axes, TASKS):
        y = preds[f"true_{task}"].to_numpy()
        ax.plot([0, 1], [0, 1], color=REF_COLOR, lw=1.0, ls=(0, (2, 2)), zorder=1)
        for m, p in method_probs(preds, task).items():
            fpr, tpr, _ = roc_curve(y, p)
            s = STYLE[m]
            ax.plot(fpr, tpr, color=s["color"], ls=s["ls"], lw=2.6 if m == "average" else 2.0,
                    label=f"{m} ({roc_auc_score(y, p):.3f})", zorder=3 if m == "average" else 2)
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_aspect("equal")
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel("False positive rate")
        # Panel name as the legend heading: the lower-right corner is always clear of ROC curves.
        ax.legend(loc="lower right", handlelength=2.2, borderaxespad=0.2, labelspacing=0.3,
                  title=label_name(task), title_fontproperties={"weight": "bold", "size": 13},
                  alignment="left")
    axes[0].set_ylabel("True positive rate")
    fig.tight_layout(w_pad=1.2)
    save(fig, "roc_curves.png")


def plane_comparison(results: pd.DataFrame, preds: pd.DataFrame) -> None:
    """Test AUROC per method and label, with 95% bootstrap CI error bars from test_results.csv."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    width = 0.2
    x = np.arange(len(TASKS))
    # White halo keeps the error bar visible where it crosses a dark or hatched bar.
    halo = [pe.withStroke(linewidth=3.2, foreground="white")]
    for j, m in enumerate(METHODS):
        s = STYLE[m]
        rows = results[results["method"] == m].set_index("label").loc[TASKS]
        aucs = rows["auroc"].to_numpy()
        lo, hi = rows["auroc_ci_low"].to_numpy(), rows["auroc_ci_high"].to_numpy()

        # The bars must agree with the ROC legend, which is computed from the predictions.
        for task, v in zip(TASKS, aucs):
            check = roc_auc_score(preds[f"true_{task}"], method_probs(preds, task)[m])
            if abs(check - v) > 1e-5:
                raise ValueError(f"{m}/{task}: test_results AUROC {v} != predictions {check}")

        pos = x + (j - 1.5) * width
        ax.bar(pos, aucs - 0.5, width=width * 0.9, bottom=0.5, color=s["color"],
               hatch=s["hatch"], edgecolor="white" if m != "average" else s["color"],
               linewidth=0, label=m)
        eb = ax.errorbar(pos, aucs, yerr=[aucs - lo, hi - aucs], fmt="none", ecolor=INK,
                         elinewidth=1.3, capsize=3.5, capthick=1.3, zorder=4)
        for artist in (*eb.lines[1], *eb.lines[2]):
            artist.set_path_effects(halo)
        for xi, top, v in zip(pos, hi, aucs):
            ax.text(xi, top + 0.016, f"{v:.3f}", ha="center", va="bottom", rotation=90,
                    fontsize=11, color=INK, clip_on=False)
    ax.set_xticks(x, ["abnormal", "ACL", "meniscus"])
    ax.set_ylim(0.5, 1.0)
    ax.set_yticks(np.arange(0.5, 1.01, 0.1))
    ax.set_ylabel("AUROC")
    ax.yaxis.grid(True, color="#E3E3E3", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.11), ncol=4, handlelength=1.6,
              columnspacing=1.4)
    save(fig, "plane_comparison.png")


def training_curves() -> None:
    df = latest_run(TRAINING_RUN)
    best = int(df.loc[df["auc_macro"].idxmax(), "epoch"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.9))

    ax1.plot(df["epoch"], df["train_loss"], color=STYLE["axial"]["color"], ls="-", marker="o",
             label="train loss")
    ax1.plot(df["epoch"], df["valid_loss"], color=STYLE["coronal"]["color"], ls="--", marker="s",
             label="valid loss")
    ax1.set_ylabel("BCE loss")
    ax1.set_ylim(0, None)
    # Right-hand middle sits between the diverging train and valid curves, clear of the best-epoch line.
    ax1.legend(loc="center right")

    ax2.plot(df["epoch"], df["auc_macro"], color=STYLE["average"]["color"], ls="-", marker="o")
    ax2.set_ylabel("Validation macro AUROC")

    for ax in (ax1, ax2):
        ax.axvline(best, color=REF_COLOR, ls="--", lw=1.3, zorder=0)
        ax.set_xlabel("Epoch")
        ax.set_xticks(df["epoch"])
    ax2.annotate(f"best epoch ({best})", xy=(best, 1.0), xycoords=("data", "axes fraction"),
                 xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                 fontsize=11.5, color="#555555", annotation_clip=False)
    fig.tight_layout(w_pad=2.5)
    save(fig, "training_curves.png")


def sanity_checks() -> None:
    overfit = latest_run(OVERFIT_RUN)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.9))

    # One thin grey line per label permutation (line style + marker differ), thick black mean.
    seed_styles = [("--", "s", "#5A5A5A"), (":", "^", "#7A7A7A"), ("-.", "D", "#9A9A9A")]
    ax1.axhline(0.5, color=REF_COLOR, ls=(0, (2, 2)), lw=1.0, zorder=0, label="chance (0.50)")
    runs = []
    for seed, (ls, marker, colour) in zip(SHUFFLE_SEEDS, seed_styles):
        run = latest_run(RUNS_DIR / SHUFFLE_RUN.format(seed=seed)).set_index("epoch")["auc_macro"]
        runs.append(run)
        ax1.plot(run.index, run.values, color=colour, ls=ls, lw=1.5, marker=marker, markersize=5,
                 label=f"seed {seed}", zorder=2)
    mean = pd.concat(runs, axis=1).mean(axis=1)
    ax1.plot(mean.index, mean.values, color=STYLE["average"]["color"], ls="-", lw=3.0,
             marker="o", markersize=7, label=f"mean of {len(runs)}", zorder=3)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xticks(mean.index)
    ax1.set_xlabel("Epoch (shuffled labels)")
    ax1.set_ylabel("Validation macro AUROC")
    # Seeds, then mean, then the chance line; the band above 0.65 is clear of all shuffled runs.
    handles, labels = ax1.get_legend_handles_labels()
    order = [1, 2, 3, 4, 0]
    ax1.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center",
               ncol=2, columnspacing=1.5, handlelength=2.6)

    ax2.plot(overfit["epoch"], overfit["train_loss"], color=STYLE["axial"]["color"], ls="-",
             marker="o", markersize=4)
    ax2.set_ylim(0, None)
    ax2.set_xlabel(f"Epoch (overfit, {len(overfit)} epochs on 40 exams)")
    ax2.set_ylabel("Train loss")

    fig.tight_layout(w_pad=2.5)
    save(fig, "sanity_checks.png")


def calibration(preds: pd.DataFrame, n_bins: int = 10, min_support: int = 5) -> None:
    """Reliability diagram for the 3-plane average, with per-bin counts beneath."""
    edges = np.linspace(0, 1, n_bins + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.1], "hspace": 0.08})
    colour = STYLE["average"]["color"]

    for col, task in enumerate(TASKS):
        ax, hax = axes[0, col], axes[1, col]
        y = preds[f"true_{task}"].to_numpy()
        p = method_probs(preds, task)["average"]
        # np.digitize with right-closed last bin so p == 1.0 lands in bin 10.
        idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
        counts = np.bincount(idx, minlength=n_bins)
        conf = np.array([p[idx == b].mean() if counts[b] else np.nan for b in range(n_bins)])
        freq = np.array([y[idx == b].mean() if counts[b] else np.nan for b in range(n_bins)])
        filled = counts > 0
        ece = np.nansum(counts / len(p) * np.abs(freq - conf))

        ax.plot([0, 1], [0, 1], color=REF_COLOR, lw=1.0, ls=(0, (2, 2)), zorder=1)
        ax.plot(conf[filled], freq[filled], color=colour, ls="-", lw=1.6, zorder=2)
        strong = filled & (counts >= min_support)
        weak = filled & (counts < min_support)
        ax.plot(conf[strong], freq[strong], ls="none", marker="o", ms=7, color=colour,
                zorder=3, label=f"bin n ≥ {min_support}")
        ax.plot(conf[weak], freq[weak], ls="none", marker="o", ms=7, mfc="white",
                mec=colour, mew=1.6, zorder=3, label=f"bin n < {min_support}")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.03, 1.03)
        ax.set_yticks([0, 0.5, 1])
        # Put the panel name + ECE on the side of the diagonal the curve mostly avoids.
        above = np.sum(freq[filled] > conf[filled]) > filled.sum() / 2
        tx, ty, ha, va = (0.97, 0.03, "right", "bottom") if above else (0.03, 0.97, "left", "top")
        ax.text(tx, ty, f"$\\bf{{{label_name(task)}}}$\nECE = {ece:.3f}", transform=ax.transAxes,
                ha=ha, va=va, fontsize=13, color=INK, linespacing=1.5,
                multialignment=ha)

        hax.bar(centres, counts, width=0.1 * 0.88, color="#9A9A9A", linewidth=0)
        for c, n in zip(centres, counts):
            hax.text(c, n, str(n), ha="center", va="bottom", fontsize=10, color=INK)
        hax.set_ylim(0, counts.max() * 1.35)
        hax.set_yticks([])
        hax.spines["left"].set_visible(False)
        hax.set_xticks([0, 0.5, 1])
        hax.set_xlabel("Mean predicted probability")

    axes[0, 0].set_ylabel("Observed frequency")
    axes[1, 0].set_ylabel("Exams\nper bin", fontsize=12.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.9), ncol=2,
               handletextpad=0.3, columnspacing=2.0)
    fig.align_ylabels(axes[:, 0])
    save(fig, "calibration.png")


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    preds = pd.read_csv(PREDICTIONS, dtype={"exam_id": str})
    results = pd.read_csv(TEST_RESULTS)
    print(f"Predictions: {PREDICTIONS.name} ({len(preds)} exams)")
    roc_curves(preds)
    plane_comparison(results, preds)
    training_curves()
    sanity_checks()
    calibration(preds)
    for name in ["roc_curves.png", "plane_comparison.png", "training_curves.png",
                 "sanity_checks.png", "calibration.png"]:
        path = OUT_DIR / name
        print(f"{path}  {path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
