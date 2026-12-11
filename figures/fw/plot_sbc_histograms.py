"""Marginal SBC rank histograms for the Franke--Westerhoff experiment (Figs. 8 and B2).

Reads the ranks written by ``resample_sbc_ranks.py``, bins the 0..999 ranks into ten bins of 100,
and draws one figure per method with the central 95% Binomial(n, 1/10) band.

    python figures/fw/plot_sbc_histograms.py
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
METHODS = ["source_only", "scratch", "full", "lora", "grad_fpa", "grad_pea"]
PARAMS = [r"$\alpha_w$", r"$\eta$", r"$\sigma_c$"]


def rank_counts(method_dir: Path):
    files = sorted(method_dir.glob("case_*/result.json"))
    if len(files) != 100:
        raise FileNotFoundError(f"expected 100 cases in {method_dir}, found {len(files)}")
    counts = np.zeros((3, 10), dtype=int)
    rows = []
    for path in files:
        r = json.loads(path.read_text())
        row = {"method": r["method"], "case": r["case"], "status": r["status"], "rank_alpha_w": "", "rank_eta": "", "rank_sigma_c": ""}
        if r["status"] == "completed":
            samples = np.load(path.parent / "samples.npy")
            ranks = (samples < np.asarray(r["truth"])).sum(axis=0)
            assert np.array_equal(ranks, r["metrics"]["ranks"][:3])
            counts[np.arange(3), ranks // 100] += 1
            row.update(zip(["rank_alpha_w", "rank_eta", "rank_sigma_c"], ranks.tolist()))
        rows.append(row)
    n = sum(r["status"] == "completed" for r in rows)
    assert (counts.sum(axis=1) == n).all()
    return counts, n, rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ranks", type=Path, default=ROOT / "outputs" / "fw-sbc-resampled")
    parser.add_argument("--out", type=Path, default=ROOT / "figures" / "output")
    args = parser.parse_args(argv)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.linewidth": 0.6, "pdf.fonttype": 42, "svg.fonttype": "none"})
    args.out.mkdir(parents=True, exist_ok=True)
    summary, all_rows = {}, []
    for method in METHODS:
        counts, n, rows = rank_counts(args.ranks / method)
        all_rows += rows
        summary[method] = {"completed": n, "rank_counts": counts.tolist(),
                           "excluded_cases": [r["case"] for r in rows if r["status"] != "completed"]}
        lo, hi = binom.ppf([0.025, 0.975], n, 0.1)
        fig, axes = plt.subplots(1, 3, figsize=(6.8, 1.72))
        for j, (ax, label) in enumerate(zip(axes, PARAMS)):
            ax.axhspan(lo, hi, color="#dddddd", zorder=0)
            ax.bar(np.arange(10) + 0.5, counts[j], width=0.96, color="#1f77b4", edgecolor="black", linewidth=0.45, zorder=2)
            ax.axhline(n / 10, color="black", linewidth=0.8, zorder=3)
            ax.set(xlim=(0, 10), ylim=(0, 30), xticks=[0, 5, 10], yticks=[0, 10, 20, 30], xlabel="Rank bin", title=label)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel("Count")
        fig.subplots_adjust(left=0.075, right=0.99, top=0.83, bottom=0.25, wspace=0.27)
        fig.savefig(args.out / f"fw_sbc_{method}.pdf")
        plt.close(fig)
    (args.out / "fw_sbc_summary.json").write_text(json.dumps(summary, indent=2))
    with (args.out / "fw_sbc_ranks.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    print(json.dumps({m: (v["completed"], v["excluded_cases"]) for m, v in summary.items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
