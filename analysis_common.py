"""Shared summaries, paired tests and boxplots for the Brock--Hommes repeated-fit analysis."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


METHODS = ("fullft", "lora", "gradspace_ttt_v2", "gradspace_pea_v2")
METHOD_LABELS = {
    "fullft": "SNPE-FPA",
    "lora": "SNPE-LoRA",
    "gradspace_ttt_v2": "GradSubspace-FPA",
    "gradspace_pea_v2": "GradSubspace-PEA",
}
BOXPLOT_COLORS = ("#3F6F9F", "#658DB4", "#8BAAC8", "#B2C7D9")
METHOD_COLORS = dict(zip(METHODS, BOXPLOT_COLORS))
METRIC_FILE_STEMS = {
    "wasserstein": "wasserstein",
    "mmd_squared": "mmd",
}


def summarise_rows(rows: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    summary: list[dict[str, object]] = []
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        for metric in ("wasserstein", "mmd_squared", "training_seconds"):
            values = np.asarray(
                [float(row[metric]) for row in selected if row[metric] != ""], dtype=float
            )
            if values.size == 0:
                continue
            summary.append(
                {
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "metric": metric,
                    "n": int(values.size),
                    "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                    "median": float(np.median(values)),
                    "q25": float(np.quantile(values, 0.25)),
                    "q75": float(np.quantile(values, 0.75)),
                    "min": float(values.min()),
                    "max": float(values.max()),
                }
            )
    return summary


def adjust_holm(p_values: Sequence[float]) -> list[float]:
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted_sorted = np.empty(values.size, dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (values.size - rank) * values[index]
        running = max(running, candidate)
        adjusted_sorted[rank] = min(1.0, running)
    adjusted = np.empty(values.size, dtype=float)
    for rank, index in enumerate(order):
        adjusted[index] = adjusted_sorted[rank]
    return adjusted.tolist()


def paired_tests(rows: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    from scipy.stats import wilcoxon

    comparisons = (
        ("gradspace_ttt_v2", "fullft"),
        ("gradspace_pea_v2", "fullft"),
        ("gradspace_pea_v2", "gradspace_ttt_v2"),
    )
    output: list[dict[str, object]] = []
    for metric in ("wasserstein", "mmd_squared"):
        by_method = {
            method: {int(row["seed"]): float(row[metric]) for row in rows if row["method"] == method}
            for method in METHODS
        }
        metric_rows: list[dict[str, object]] = []
        for left, right in comparisons:
            seeds = sorted(set(by_method[left]) & set(by_method[right]))
            left_values = np.asarray([by_method[left][seed] for seed in seeds])
            right_values = np.asarray([by_method[right][seed] for seed in seeds])
            result = wilcoxon(left_values, right_values, alternative="two-sided")
            metric_rows.append(
                {
                    "metric": metric,
                    "left_method": left,
                    "right_method": right,
                    "n": len(seeds),
                    "left_better_count": int(np.sum(left_values < right_values)),
                    "median_paired_difference_left_minus_right": float(np.median(left_values - right_values)),
                    "wilcoxon_p": float(result.pvalue),
                }
            )
        adjusted = adjust_holm([float(row["wilcoxon_p"]) for row in metric_rows])
        for row, value in zip(metric_rows, adjusted):
            row["holm_adjusted_p"] = value
        output.extend(metric_rows)
    return output


def write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    materialised = list(rows)
    if not materialised:
        raise ValueError(f"no rows to write to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(materialised[0]))
        writer.writeheader()
        writer.writerows(materialised)


def build_boxplot_figure(
    rows: Sequence[dict[str, object]],
):
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )
    counts = {method: sum(row["method"] == method for row in rows) for method in METHODS}
    if any(counts[method] == 0 for method in METHODS):
        raise ValueError("boxplot requires all four methods")
    labels = [METHOD_LABELS[method] for method in METHODS]
    fig, axes = plt.subplots(2, 1, figsize=(5.2, 5.3))
    positions = np.arange(1, len(METHODS) + 1)
    for axis, metric, xlabel in (
        (axes[0], "wasserstein", "(a) Wasserstein distances"),
        (axes[1], "mmd_squared", "(b) Maximum mean discrepancies"),
    ):
        values = [
            [float(row[metric]) for row in rows if row["method"] == method]
            for method in METHODS
        ]
        if any(value <= 0.0 or not np.isfinite(value) for group in values for value in group):
            raise ValueError("log-scale boxplot values must be finite and strictly positive")
        box = axis.boxplot(
            values,
            positions=positions,
            vert=False,
            patch_artist=True,
            widths=0.56,
            showfliers=True,
            boxprops={"edgecolor": "#222222", "linewidth": 0.75},
            whiskerprops={"color": "#222222", "linewidth": 0.75},
            capprops={"color": "#222222", "linewidth": 0.75},
            medianprops={"color": "#FFFFFF", "linewidth": 1.15},
            flierprops={
                "marker": "o", "markerfacecolor": "none", "markeredgecolor": "#222222",
                "markeredgewidth": 0.7, "markersize": 3.2, "linestyle": "none",
            },
        )
        for patch, method in zip(box["boxes"], METHODS):
            patch.set_facecolor(METHOD_COLORS[method])
            patch.set_alpha(1.0)
        axis.set_xscale("log")
        axis.set_yticks(positions)
        axis.set_ylim(0.45, len(METHODS) + 0.55)
        axis.invert_yaxis()
        axis.set_xlabel(xlabel, fontsize=8)
        axis.grid(axis="x", color="#D8D8D8", linewidth=0.55, linestyle=":")
        axis.tick_params(axis="both", labelsize=7, length=3)
    axes[0].set_yticklabels(labels)
    axes[1].set_yticklabels(labels)
    fig.subplots_adjust(left=0.29, right=0.97, bottom=0.10, top=0.98, hspace=0.38)
    return fig, axes


def draw_boxplot(rows: Sequence[dict[str, object]], output_prefix: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    fig, _ = build_boxplot_figure(rows)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    outputs = [
        output_prefix.with_suffix(".pdf"),
        output_prefix.with_suffix(".svg"),
        output_prefix.with_suffix(".png"),
    ]
    fig.savefig(outputs[0], bbox_inches="tight")
    fig.savefig(outputs[1], bbox_inches="tight")
    fig.savefig(outputs[2], dpi=600, bbox_inches="tight")
    plt.close(fig)
    return outputs


def build_metric_boxplot_figure(
    rows: Sequence[dict[str, object]], metric: str,
):
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    if metric not in METRIC_FILE_STEMS:
        raise ValueError(f"unknown boxplot metric: {metric}")
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )
    counts = {method: sum(row["method"] == method for row in rows) for method in METHODS}
    if any(counts[method] == 0 for method in METHODS):
        raise ValueError("boxplot requires all four methods")
    values = [
        [float(row[metric]) for row in rows if row["method"] == method]
        for method in METHODS
    ]
    if any(value <= 0.0 or not np.isfinite(value) for group in values for value in group):
        raise ValueError("log-scale boxplot values must be finite and strictly positive")

    fig, axis = plt.subplots(1, 1, figsize=(7.2, 1.5))
    positions = np.arange(1, len(METHODS) + 1)
    box = axis.boxplot(
        values,
        positions=positions,
        vert=False,
        patch_artist=True,
        widths=0.52,
        showfliers=True,
        boxprops={"edgecolor": "#222222", "linewidth": 0.75},
        whiskerprops={"color": "#222222", "linewidth": 0.75},
        capprops={"color": "#222222", "linewidth": 0.75},
        medianprops={"color": "#FFFFFF", "linewidth": 1.15},
        flierprops={
            "marker": "o", "markerfacecolor": "none", "markeredgecolor": "#222222",
            "markeredgewidth": 0.7, "markersize": 3.2, "linestyle": "none",
        },
    )
    for patch, method in zip(box["boxes"], METHODS):
        patch.set_facecolor(METHOD_COLORS[method])
        patch.set_alpha(1.0)
    axis.set_xscale("log")
    axis.set_yticks(positions, [METHOD_LABELS[method] for method in METHODS])
    axis.set_ylim(0.45, len(METHODS) + 0.55)
    axis.invert_yaxis()
    axis.set_xlabel("")
    axis.grid(axis="x", color="#D8D8D8", linewidth=0.55, linestyle=":")
    axis.tick_params(axis="both", labelsize=7, length=3)
    fig.subplots_adjust(left=0.22, right=0.985, bottom=0.23, top=0.97)
    return fig, axis


def draw_metric_boxplots(
    rows: Sequence[dict[str, object]], output_root: Path, prefix: str,
) -> list[Path]:
    import matplotlib.pyplot as plt

    output_root.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for metric, metric_stem in METRIC_FILE_STEMS.items():
        fig, _ = build_metric_boxplot_figure(rows, metric)
        output_prefix = output_root / f"{prefix}_{metric_stem}_boxplot"
        metric_outputs = [
            output_prefix.with_suffix(".pdf"),
            output_prefix.with_suffix(".svg"),
            output_prefix.with_suffix(".png"),
        ]
        fig.savefig(metric_outputs[0], bbox_inches="tight")
        fig.savefig(metric_outputs[1], bbox_inches="tight")
        fig.savefig(metric_outputs[2], dpi=600, bbox_inches="tight")
        plt.close(fig)
        outputs.extend(metric_outputs)
    return outputs
