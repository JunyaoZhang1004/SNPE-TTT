from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT
OUT = ROOT / "figures" / "output"

POSTERIOR_BLUE = "#1F77B4"
REFERENCE_RED = "r"
REFERENCE_MARKER_SIZE = 10
PUBLICATION_POSTERIOR_SAMPLES = 10_000
DIAGONAL_BINS = 50
OFFDIAGONAL_BINS = 50
PAIRPLOT_FIGSIZE = (10.0, 10.0)
PAIRPLOT_FONT_SIZE = 14
PAIRPLOT_TITLE_SIZE = 18


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": PAIRPLOT_FONT_SIZE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
    }
)


@dataclass(frozen=True)
class PosteriorJob:
    task: str
    method: str
    sample_path: Path
    reference_path: Path
    labels: tuple[str, ...]
    limits: tuple[tuple[float, float], ...]
    title: str
    output_stem: Path


def load_sample_matrix(
    path: Path,
    expected_dim: int,
    *,
    expected_rows: int | None = None,
) -> np.ndarray:
    samples = np.asarray(np.loadtxt(path), dtype=float)
    if samples.ndim != 2 or samples.shape[1] != expected_dim:
        raise ValueError(f"posterior sample matrix must have {expected_dim} columns: {path}")
    if samples.shape[0] < 2:
        raise ValueError(f"posterior sample matrix must contain at least two rows: {path}")
    if expected_rows is not None and samples.shape[0] != expected_rows:
        raise ValueError(
            f"posterior sample matrix expected {expected_rows} rows, "
            f"got {samples.shape[0]}: {path}"
        )
    if not np.isfinite(samples).all():
        raise ValueError(f"posterior sample matrix must contain only finite values: {path}")
    return samples


def reference_mean(reference_samples: np.ndarray, expected_dim: int) -> np.ndarray:
    reference = np.asarray(reference_samples, dtype=float)
    if reference.ndim != 2 or reference.shape[1] != expected_dim:
        raise ValueError(f"reference posterior must have {expected_dim} columns")
    if reference.shape[0] < 2:
        raise ValueError("reference posterior must contain at least two rows")
    if not np.isfinite(reference).all():
        raise ValueError("reference posterior must contain only finite values")
    return reference.mean(axis=0)


def posterior_jobs(root: Path = ROOT, project_root: Path = PROJECT_ROOT, out: Path = OUT,
                   outputs_root: Path | None = None) -> list[PosteriorJob]:
    outputs_root = root / "outputs" if outputs_root is None else outputs_root
    bh_reference = root / "reference" / "gt_beta60_posterior.txt"
    bh_labels = (r"$g_2$", r"$b_2$", r"$g_3$", r"$b_3$")
    bh_limits = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (-1.0, 0.0))
    specifications = (
        (
            "bh", "snpe_ttt",
            outputs_root / "posterior-10000/fullft_lora_bh/seed_123/samples_fullft.txt",
            bh_reference, bh_labels, bh_limits,
            "Full Fine-Tuning Posterior for bh_beta60",
            out / "bh_snpe_ttt_posterior",
        ),
        (
            "bh", "snpe_lora",
            outputs_root / "posterior-10000/fullft_lora_bh/seed_123/samples_lora.txt",
            bh_reference, bh_labels, bh_limits,
            "LoRA Posterior for bh_beta60",
            out / "bh_snpe_lora_posterior",
        ),
        (
            "bh", "gradspace_ttt",
            outputs_root / "posterior-10000/gradspace_v2_bh/seed_123/samples_gradspace_ttt_v2.txt",
            bh_reference, bh_labels, bh_limits,
            "GradSubspace-TTT Posterior for bh_beta60",
            out / "bh_gradspace_ttt_posterior",
        ),
        (
            "bh", "gradspace_pea",
            outputs_root / "posterior-10000/gradspace_v2_bh/seed_123/samples_gradspace_pea_v2.txt",
            bh_reference, bh_labels, bh_limits,
            "GradSubspace-PEA Posterior for bh_beta60",
            out / "bh_gradspace_pea_posterior",
        ),
    )
    return [PosteriorJob(*specification) for specification in specifications]


def build_posterior_figure(
    *,
    samples: np.ndarray,
    reference_samples: np.ndarray,
    labels: Sequence[str],
    limits: Sequence[tuple[float, float]],
    title: str,
) -> tuple[plt.Figure, np.ndarray]:
    samples = np.asarray(samples, dtype=float)
    n_dim = len(labels)
    if samples.ndim != 2 or samples.shape[1] != n_dim:
        raise ValueError(f"posterior samples must have {n_dim} columns")
    if len(limits) != n_dim:
        raise ValueError("one fixed plotting limit is required per parameter")
    if not np.isfinite(samples).all():
        raise ValueError("posterior samples must contain only finite values")
    marker = reference_mean(reference_samples, expected_dim=n_dim)

    plt.rcParams.update({"font.size": PAIRPLOT_FONT_SIZE})
    fig, axes = plt.subplots(n_dim, n_dim, figsize=PAIRPLOT_FIGSIZE, squeeze=False)
    for row in range(n_dim):
        for col in range(n_dim):
            axis = axes[row, col]
            if row > col:
                axis.axis("off")
                continue
            if row == col:
                axis.hist(
                    samples[:, col],
                    bins=DIAGONAL_BINS,
                    range=limits[col],
                    density=False,
                    histtype="step",
                    color=POSTERIOR_BLUE,
                )
                axis.axvline(marker[col], color=REFERENCE_RED)
                axis.set_xlim(*limits[col])
                axis.set_xticks(np.linspace(limits[col][0], limits[col][1], 3))
                axis.set_yticks([])
                axis.set_xlabel(labels[col])
                axis.spines["bottom"].set_position(("outward", 5))
            else:
                histogram, x_edges, y_edges = np.histogram2d(
                    samples[:, col],
                    samples[:, row],
                    bins=OFFDIAGONAL_BINS,
                    range=[limits[col], limits[row]],
                )
                axis.imshow(
                    histogram.T,
                    origin="lower",
                    extent=(x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]),
                    aspect="auto",
                    cmap="viridis",
                    interpolation="antialiased",
                )
                axis.plot(
                    marker[col], marker[row], marker=".", markersize=REFERENCE_MARKER_SIZE,
                    color=REFERENCE_RED, zorder=3,
                )
                axis.set_xlim(*limits[col])
                axis.set_ylim(*limits[row])
                axis.set_xticks([])
                axis.set_yticks([])
                for spine in axis.spines.values():
                    spine.set_visible(False)
    fig.subplots_adjust(top=0.9)
    return fig, axes


def save_posterior_figure(
    *,
    samples: np.ndarray,
    reference_samples: np.ndarray,
    labels: Sequence[str],
    limits: Sequence[tuple[float, float]],
    title: str,
    output_stem: Path,
) -> list[Path]:
    fig, _ = build_posterior_figure(
        samples=samples,
        reference_samples=reference_samples,
        labels=labels,
        limits=limits,
        title=title,
    )
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    outputs = [output_stem.with_suffix(".jpg"), output_stem.with_suffix(".png")]
    try:
        fig.savefig(outputs[0], dpi=600, bbox_inches="tight", facecolor="white")
        fig.savefig(outputs[1], dpi=600, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)
    return outputs


def main(argv=None) -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Draw the Brock--Hommes posterior panels (Fig. 4).")
    parser.add_argument("--outputs-root", type=Path, default=ROOT / "outputs",
                        help="folder that holds posterior-10000/ from scripts/run_bh.sh")
    parser.add_argument("--reference", type=Path, default=ROOT / "reference" / "gt_beta60_posterior.txt")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    for job in posterior_jobs(out=args.out, outputs_root=args.outputs_root):
        expected_dim = len(job.labels)
        samples = load_sample_matrix(
            job.sample_path,
            expected_dim,
            expected_rows=PUBLICATION_POSTERIOR_SAMPLES,
        )
        reference_samples = load_sample_matrix(args.reference, expected_dim)
        outputs = save_posterior_figure(
            samples=samples,
            reference_samples=reference_samples,
            labels=job.labels,
            limits=job.limits,
            title=job.title,
            output_stem=job.output_stem,
        )
        print(f"wrote {', '.join(str(path) for path in outputs)}")


if __name__ == "__main__":
    main()
