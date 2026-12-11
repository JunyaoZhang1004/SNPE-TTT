"""Draw the Brock--Hommes scratch-SNPE posterior figure of Appendix A.2 (Fig. A1).

Uses the saved draws from ``single_seed_baselines.py`` and the sbi4abm pairplot
(``figures/sbi_pairplot.py``). The red marker is the mean of the MH reference posterior.

    python figures/bh_scratch_figure.py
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_pairplot():
    from fullft_lora_multiseed_runner import activate_project_package

    activate_project_package(ROOT)
    spec = importlib.util.spec_from_file_location("sbi_pairplot", ROOT / "figures" / "sbi_pairplot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--controls-root", type=Path, default=ROOT / "outputs" / "single-seed-baselines" / "bh" / "seed_123")
    parser.add_argument("--reference", type=Path, default=ROOT / "reference" / "gt_beta60_posterior.txt")
    parser.add_argument("--out", type=Path, default=ROOT / "figures" / "output")
    args = parser.parse_args(argv)

    module = load_pairplot()
    plt.rcParams.update({"font.size": 12, "font.family": "sans-serif", "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "image.cmap": "viridis"})
    reference = np.loadtxt(args.reference)
    arrays = {m: np.loadtxt(args.controls_root / m / "samples.txt") for m in ("scratch", "no_adaptation")}
    prior = np.array([(0, 1), (0, 1), (0, 1), (-1, 0)], dtype=float)
    labels = [r"$g_2$", r"$b_2$", r"$g_3$", r"$b_3$"]
    # Detail limits: pooled range of the controls and the reference, 4% padding, clipped to the prior.
    pooled = np.vstack([reference, *arrays.values()])
    lo, hi = pooled.min(0), pooled.max(0)
    pad = 0.04 * (hi - lo)
    detail = np.column_stack([np.maximum(prior[:, 0], lo - pad), np.minimum(prior[:, 1], hi + pad)])
    args.out.mkdir(parents=True, exist_ok=True)
    fig, axes = module.pairplot(arrays["scratch"], points=reference.mean(0), limits=detail.tolist(),
                                labels=labels, figsize=(10, 10), points_colors=["red"],
                                samples_colors=["#1f77b4"], warn_about_deprecation=False,
                                points_offdiag={"marker": ".", "markersize": 10})
    for j in range(len(labels)):
        axes[j, j].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    out = args.out / "bh_scratch_detail.pdf"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
