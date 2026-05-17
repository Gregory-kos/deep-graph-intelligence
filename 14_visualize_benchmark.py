"""
Render publication-quality figures from the benchmark + robustness JSON dumps.

Outputs:
    processed/fig_benchmark.png       -- bar plot with error bars per dataset
    processed/fig_robustness_edge.png -- accuracy vs edge-drop probability
    processed/fig_robustness_noise.png-- accuracy vs feature-noise sigma
    processed/fig_calibration.png     -- ECE comparison per model/dataset
"""

from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 200,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load(path):
    with open(path) as f:
        return json.load(f)


def fig_benchmark(bench: dict, out_path: str):
    datasets = list(bench.keys())
    models = list(bench[datasets[0]].keys())
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4.5), sharey=False)
    if len(datasets) == 1:
        axes = [axes]
    for ax, ds in zip(axes, datasets):
        means = [bench[ds][m]["acc_mean"] for m in models]
        stds = [bench[ds][m]["acc_std"] for m in models]
        order = np.argsort(means)[::-1]
        m_sorted = [models[i] for i in order]
        means_s = [means[i] for i in order]
        stds_s = [stds[i] for i in order]
        colors = ["#aaaaaa" if "MLP" in m else "#1f77b4" for m in m_sorted]
        ax.bar(m_sorted, means_s, yerr=stds_s, capsize=4, color=colors, edgecolor="black")
        ax.set_title(f"{ds} -- node classification")
        ax.set_ylabel("Test accuracy")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=30)
        for lbl in ax.get_xticklabels():
            lbl.set_horizontalalignment("right")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def fig_robustness(rob: dict, perturb_key: str, level_key: str, xlabel: str, out_path: str):
    datasets = list(rob.keys())
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4.5), sharey=True)
    if len(datasets) == 1:
        axes = [axes]
    for ax, ds in zip(axes, datasets):
        d = rob[ds][perturb_key]
        for model_name, levels in d.items():
            xs = sorted(float(k) for k in levels.keys())
            ys = [levels[str(x) if str(x) in levels else f"{x}"]["mean"] for x in xs]
            errs = [levels[str(x) if str(x) in levels else f"{x}"]["std"] for x in xs]
            ax.errorbar(xs, ys, yerr=errs, marker="o", capsize=3, label=model_name)
        ax.set_title(f"{ds}: {perturb_key.replace('_', ' ')}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test accuracy")
        ax.grid(alpha=0.3)
    axes[-1].legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def fig_calibration(bench: dict, out_path: str):
    datasets = list(bench.keys())
    models = list(bench[datasets[0]].keys())
    x = np.arange(len(models))
    width = 0.8 / len(datasets)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, ds in enumerate(datasets):
        eces = [bench[ds][m].get("ece_mean", 0) for m in models]
        ax.bar(x + i * width, eces, width, label=ds)
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylabel("Expected Calibration Error")
    ax.set_title("Model calibration (lower is better)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    os.makedirs("processed", exist_ok=True)
    bench = load("processed/benchmark_results.json")
    fig_benchmark(bench, "processed/fig_benchmark.png")
    fig_calibration(bench, "processed/fig_calibration.png")

    rob_path = "processed/robustness_results.json"
    if os.path.exists(rob_path):
        rob = load(rob_path)
        fig_robustness(rob, "edge_drop", "p", "Edge drop probability p",
                       "processed/fig_robustness_edge.png")
        fig_robustness(rob, "feature_noise", "sigma", "Gaussian noise sigma",
                       "processed/fig_robustness_noise.png")
    else:
        print("(skip robustness figures: run 13_robustness_study.py first)")


if __name__ == "__main__":
    main()
