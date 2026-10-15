"""Generate every paper figure from results JSON (no numbers are typed by hand).

Usage: python src/make_figures.py [--tag full]
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from resultsio import load_results, ROOT

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#222222", "#6b6b6b", "#dddddd"
NAMES = {"taco": "TACO", "uavvaste": "UAVVaste", "zerowaste": "ZeroWaste-f"}
MODEL_NAMES = {"yolo11n": "YOLO11n", "yolo11s": "YOLO11s"}

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "legend.frameon": False})


def headline(res):
    """Headline model (smallest available) and the cross-domain pair that best preserves accuracy.

    The pair maximizes target mAP@50 relative to the source model's in-domain mAP@50, i.e. the
    transfer a practitioner would judge most successful from accuracy alone.
    """
    model = "yolo11n" if "yolo11n" in res["matrix"] else sorted(res["matrix"])[0]
    mx = res["matrix"][model]
    cross = [(mx[s][t]["map50"] / mx[s][s]["map50"], s, t) for s in mx for t in mx[s] if s != t]
    _, s, t = max(cross)
    return model, s, t


def pairs(res, model):
    return [(s, t) for s in res["threshold"][model] for t in res["threshold"][model][s]]


def fig_reliability(res, out):
    model, s, t = headline(res)
    rel = res["reliability"][model][s]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.95), sharey=True)
    for ax, tgt, title in [(axes[0], s, "In-domain"), (axes[1], t, "Cross-domain")]:
        r = rel[tgt]["none"]
        cnt = np.array(r["count"], float)
        conf, prec = np.array(r["conf"]), np.array(r["precision"])
        m = cnt >= 20  # hide bins too sparse to read
        centers = (np.arange(10) + 0.5) / 10
        ax.bar(centers[m], prec[m], width=0.1 - 0.012, color=BLUE, alpha=0.85, label="Precision")
        ax.bar(centers[m], conf[m] - prec[m], bottom=prec[m], width=0.1 - 0.012, color="none",
               edgecolor=ORANGE, hatch="////", linewidth=0.6, label="Gap to confidence")
        ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls="--")
        d = res["calibration"][model][s][tgt]["none"]["dece"]
        ax.set_title(f"{title}, test on {NAMES[tgt]}\nD-ECE {d:.3f}", fontsize=7, color=INK)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Precision")
    axes[1].legend(loc="upper left", fontsize=6.5, handlelength=1.2)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(os.path.join(out, "fig_reliability.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_acc_vs_cal(res, out):
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    markers = {"yolo11n": "o", "yolo11s": "s"}
    for model in res["matrix"]:
        for s in res["matrix"][model]:
            for t, cell in res["matrix"][model][s].items():
                d = res["calibration"][model][s][t]["none"]["dece"]
                same = s == t
                ax.scatter(cell["map50"], d, s=28, marker=markers.get(model, "o"),
                           facecolor=BLUE if same else ORANGE, edgecolor="white", linewidth=0.8, zorder=3)
    for model, mk in markers.items():
        if model in res["matrix"]:
            ax.scatter([], [], marker=mk, facecolor=MUTED, edgecolor="white", label=MODEL_NAMES[model])
    ax.scatter([], [], marker="o", facecolor=BLUE, label="In-domain")
    ax.scatter([], [], marker="o", facecolor=ORANGE, label="Cross-domain")
    ax.set_xlabel("mAP@50 (test)")
    ax.set_ylabel("D-ECE (test, uncalibrated)")
    ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_xlim(left=0); ax.set_ylim(bottom=0)
    ax.legend(fontsize=6.5, loc="best", handletextpad=0.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out, "fig_acc_vs_cal.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_threshold(res, out):
    model, _, _ = headline(res)
    thr = res["threshold"][model]
    cross = [(s, t) for s, t in pairs(res, model) if s != t]
    methods = [("none", "Source threshold", BLUE, ""), ("source_temperature", "Source TS", ORANGE, "////"),
               ("target_temperature", "Target, 50 img", AQUA, "")]
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 2.9), sharex=True)
    x = np.arange(len(cross))
    w = 0.26
    for ax, metric, label in [(axes[0], "precision", "Precision"), (axes[1], "recall", "Recall")]:
        for k, (meth, name, col, hatch) in enumerate(methods):
            vals = []
            for s, t in cross:
                v = thr[s][t].get(meth, {})
                vals.append(v.get(metric + "_mean", v.get(metric)) if meth.startswith("target") else v.get(metric))
            vals = [np.nan if v is None else v for v in vals]
            ax.bar(x + (k - 1) * w, vals, width=w - 0.03, color=col if not hatch else "white",
                   edgecolor=col, hatch=hatch, linewidth=0.8, label=name)
            if metric == "precision":  # precision is undefined when the threshold raises no alerts
                for xi, v in zip(x + (k - 1) * w, vals):
                    if not np.isfinite(v):
                        ax.text(xi, 0.02, "n/a", rotation=90, ha="center", va="bottom", fontsize=5.5, color=MUTED)
        if metric == "precision":
            ax.axhline(0.9, color=INK, lw=0.8, ls="--")
            ax.text(len(cross) - 0.5, 0.91, "target 0.90", ha="right", va="bottom", fontsize=6.5, color=INK)
        ax.set_ylabel(label)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    axes[1].set_xticks(x)
    abbrev = {"taco": "T", "uavvaste": "U", "zerowaste": "Z"}
    axes[1].set_xticklabels([f"{abbrev[s]}$\\rightarrow${abbrev[t]}" for s, t in cross])
    axes[0].legend(fontsize=6.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.2)
    fig.tight_layout(pad=0.3, h_pad=0.4)
    fig.savefig(os.path.join(out, "fig_threshold.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    a = ap.parse_args()
    res = load_results(a.tag)
    out = os.path.join(ROOT, "figures") if a.tag == "full" else os.path.join(ROOT, "results", a.tag, "figures")
    os.makedirs(out, exist_ok=True)
    fig_reliability(res, out)
    fig_acc_vs_cal(res, out)
    fig_threshold(res, out)
    print("figures written to", out)


if __name__ == "__main__":
    main()
