"""Franke--Westerhoff posterior panels (Figs. 6 and 7).

* ``fw_source_snpe_posterior.pdf``: the source SNPE posterior (beta = 0.8) at its source observation.
* ``fw_<method>_posterior.pdf`` for scratch, full, lora, grad_fpa, grad_pea: target posteriors
  (beta = 1) for formal observation 4, training seed 123 -- the first formal observation that all
  methods completed, chosen without looking at scores.

Each panel uses the saved 5,000 draws, plotted on the physical scale (alpha_w, eta, sigma_c) with
50 common bins per axis; red lines and points mark the generating parameters.

    python figures/fw/plot_fw_posteriors.py
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SCALES = np.array([15000.0, 1.0, 5.0])
LABELS = [r"$\alpha_w$", r"$\eta$", r"$\sigma_c$"]
RED = "#D62728"


def load_pairplot():
    from lf_experiments.models import activate_project

    activate_project(ROOT)
    spec = importlib.util.spec_from_file_location("sbi_pairplot", ROOT / "figures" / "sbi_pairplot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def panel(module, unit_samples: np.ndarray, unit_truth: np.ndarray, out: Path) -> None:
    assert unit_samples.shape == (5000, 3) and np.all((unit_samples >= 0) & (unit_samples <= 1))
    physical = unit_samples * SCALES
    truth = unit_truth * SCALES
    fig, axes = module.pairplot(
        physical, points=truth[None], limits=[[0, float(s)] for s in SCALES], ticks=[[0, float(s)] for s in SCALES],
        labels=LABELS, figsize=(3.4, 3.4), samples_colors=["#1f77b4"], points_colors=[RED],
        hist_diag={"bins": 50, "density": False, "histtype": "step", "alpha": 1.0, "linewidth": 0.75},
        hist_offdiag={"bins": 50}, points_diag={"linewidth": 0.75}, points_offdiag={"marker": ".", "markersize": 4},
        fig_subplots_adjust={"top": 0.97, "bottom": 0.12, "left": 0.09, "right": 0.95, "wspace": 0.17, "hspace": 0.20})
    # Common physical bin edges across methods, keeping the sbi4abm pairplot layout.
    for i in range(3):
        ax = axes[i, i]
        for patch in list(ax.patches):
            patch.remove()
        ax.hist(physical[:, i], bins=np.linspace(0, SCALES[i], 51), histtype="step", color="#1f77b4", linewidth=0.75)
        ax.relim()
        ax.autoscale_view(scalex=False, scaley=True)
        for line in list(ax.lines):
            if str(line.get_color()).lower() == RED.lower():
                line.remove()
        ax.axvline(truth[i], color=RED, linewidth=0.75)
        for j in range(i + 1, 3):
            ax = axes[i, j]
            hist, xedges, yedges = np.histogram2d(physical[:, j], physical[:, i],
                                                  bins=[np.linspace(0, SCALES[j], 51), np.linspace(0, SCALES[i], 51)])
            for image in list(ax.images):
                image.remove()
            ax.imshow(hist.T, origin="lower", aspect="auto", cmap="viridis",
                      extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]], zorder=0)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fw-root", type=Path, default=ROOT / "outputs" / "fw-paper-target-v2")
    parser.add_argument("--case", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "figures" / "output")
    args = parser.parse_args(argv)
    module = load_pairplot()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.linewidth": 0.6, "pdf.fonttype": 42, "svg.fonttype": "none", "image.cmap": "viridis"})
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.fw_root / "fw" / "source"
    panel(module, np.load(source / "round_10_samples.npy"),
          np.load(source / "source_observation.npz")["theta"], args.out / "fw_source_snpe_posterior.pdf")
    case_dir = args.fw_root / "fw" / "formal" / f"case_{args.case:03d}" / "seed_123"
    with np.load(args.fw_root / "fw" / "observations" / "formal" / f"case_{args.case:03d}" / "observation.npz") as f:
        truth = f["theta"].copy()
    for method in ["scratch", "full", "lora", "grad_fpa", "grad_pea"]:
        panel(module, np.load(case_dir / method / "samples.npy"), truth, args.out / f"fw_{method}_posterior.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
