from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from gradspace_v2 import METHOD_VERSION
from gradspace_v2_runner import VALID_METHODS, method_sample_filename, validate_bh_samples


WORKSPACE_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT_ROOT = WORKSPACE_ROOT / "outputs" / f"{METHOD_VERSION}-bh-beta60"
DEFAULT_OUTPUT_ROOT = WORKSPACE_ROOT / "outputs" / f"{METHOD_VERSION}-bh-beta60-analysis"
DEFAULT_REFERENCE_PATH = WORKSPACE_ROOT / "reference" / "gt_beta60_posterior.txt"
METHOD_LABELS = {
    "gradspace_ttt_v2": "GradSubspace-FPA",
    "gradspace_pea_v2": "GradSubspace-PEA",
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze validated GradSubspace V2 outputs.")
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--reference-samples", type=Path, default=DEFAULT_REFERENCE_PATH)
    parser.add_argument("--metric-samples", type=int, default=1000)
    parser.add_argument("--metric-seed", type=int, default=90210)
    return parser


def validate_metadata(metadata: dict[str, object]) -> None:
    if metadata.get("method_version") != METHOD_VERSION:
        raise ValueError(
            "legacy or incompatible GradSubspace metadata; only "
            f"{METHOD_VERSION} outputs are accepted"
        )
    if metadata.get("method") not in VALID_METHODS:
        raise ValueError(f"unknown V2 method in metadata: {metadata.get('method')!r}")


def _squared_distances(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    difference = left[:, None, :] - right[None, :, :]
    return np.sum(difference * difference, axis=2)


def reference_bandwidth_squared(reference: np.ndarray) -> float:
    if reference.ndim != 2 or reference.shape[0] < 2:
        raise ValueError("reference samples must be a two-dimensional matrix with at least two rows")
    squared = _squared_distances(reference, reference)
    upper = squared[np.triu_indices(reference.shape[0], k=1)]
    positive = upper[upper > 0]
    if positive.size == 0:
        raise ValueError("reference samples have zero pairwise distance")
    bandwidth = float(np.median(positive))
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("reference median bandwidth is not positive and finite")
    return bandwidth


def _deterministic_subsample(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if count <= 1:
        raise ValueError("metric_samples must be at least two")
    actual = min(count, reference.shape[0], candidate.shape[0])
    if actual < 2:
        raise ValueError("at least two posterior samples are required")
    rng = np.random.default_rng(seed)
    reference_index = rng.choice(reference.shape[0], actual, replace=False)
    candidate_index = rng.choice(candidate.shape[0], actual, replace=False)
    return reference[reference_index], candidate[candidate_index]


def _approx_wasserstein(reference: np.ndarray, candidate: np.ndarray) -> float:
    from scipy.optimize import linear_sum_assignment

    costs = np.sqrt(_squared_distances(reference, candidate))
    rows, columns = linear_sum_assignment(costs)
    return float(costs[rows, columns].mean())


def _biased_mmd_squared(
    reference: np.ndarray,
    candidate: np.ndarray,
    bandwidth_squared: float,
) -> float:
    denominator = 2.0 * bandwidth_squared
    kernel_rr = np.exp(-_squared_distances(reference, reference) / denominator)
    kernel_cc = np.exp(-_squared_distances(candidate, candidate) / denominator)
    kernel_rc = np.exp(-_squared_distances(reference, candidate) / denominator)
    value = float(kernel_rr.mean() + kernel_cc.mean() - 2.0 * kernel_rc.mean())
    return max(0.0, value)


def posterior_metrics(
    reference_samples: np.ndarray,
    candidate_samples: np.ndarray,
    *,
    metric_samples: int,
    seed: int,
) -> dict[str, float | int | str]:
    reference = np.asarray(reference_samples, dtype=np.float64)
    candidate = np.asarray(candidate_samples, dtype=np.float64)
    if reference.ndim != 2 or candidate.ndim != 2:
        raise ValueError("posterior samples must be two-dimensional")
    if reference.shape[1] != candidate.shape[1]:
        raise ValueError("posterior dimensions do not match")
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("posterior samples contain non-finite values")
    reference, candidate = _deterministic_subsample(
        reference, candidate, count=metric_samples, seed=seed
    )
    bandwidth_squared = reference_bandwidth_squared(reference)
    return {
        "metric_samples": int(reference.shape[0]),
        "approx_wasserstein": _approx_wasserstein(reference, candidate),
        "mmd_squared": _biased_mmd_squared(reference, candidate, bandwidth_squared),
        "bandwidth_squared": bandwidth_squared,
        "mmd_estimator": "biased_nonnegative",
        "bandwidth_rule": "reference_only_median_pairwise_squared_distance",
    }


def _load_json(path: Path) -> dict[str, object]:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read valid JSON from {path}: {exc}") from exc


def compute_rows(
    input_root: Path,
    reference_path: Path,
    *,
    metric_samples: int,
    metric_seed: int,
) -> list[dict[str, object]]:
    reference = validate_bh_samples(reference_path)
    rows: list[dict[str, object]] = []
    for seed_dir in sorted(input_root.glob("seed_*")):
        try:
            seed = int(seed_dir.name.split("_", 1)[1])
        except ValueError:
            continue
        for method in VALID_METHODS:
            sample_path = seed_dir / method_sample_filename(method)
            metadata_path = seed_dir / f"{method}_metadata.json"
            if not sample_path.exists() and not metadata_path.exists():
                continue
            if not sample_path.exists() or not metadata_path.exists():
                raise ValueError(f"incomplete V2 output under {seed_dir} for {method}")
            metadata = _load_json(metadata_path)
            validate_metadata(metadata)
            if int(metadata.get("seed", -1)) != seed or metadata.get("method") != method:
                raise ValueError(f"metadata identity mismatch in {metadata_path}")
            candidate = validate_bh_samples(
                sample_path, expected_rows=int(metadata["posterior_samples"])
            )
            metrics = posterior_metrics(
                reference,
                candidate,
                metric_samples=metric_samples,
                seed=metric_seed + seed,
            )
            rows.append(
                {
                    "method_version": METHOD_VERSION,
                    "seed": seed,
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "simulation_budget": metadata["simulation_budget"],
                    "training_seconds": metadata["training_seconds"],
                    "reference_path": str(reference_path),
                    "sample_path": str(sample_path),
                    **metrics,
                }
            )
    if not rows:
        raise ValueError(f"no complete {METHOD_VERSION} outputs found under {input_root}")
    return rows


def summarise_rows(rows: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    summary: list[dict[str, object]] = []
    for method in VALID_METHODS:
        selected = [row for row in rows if row["method"] == method]
        if not selected:
            continue
        for metric in ("approx_wasserstein", "mmd_squared", "training_seconds"):
            values = np.asarray([float(row[metric]) for row in selected], dtype=float)
            summary.append(
                {
                    "method_version": METHOD_VERSION,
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


def write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    materialized = list(rows)
    if not materialized:
        raise ValueError(f"no rows to write to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(materialized[0]))
        writer.writeheader()
        writer.writerows(materialized)


def draw_boxplot(rows: Sequence[dict[str, object]], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    colors = ["#1B9E77", "#8BC5A4"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for axis, metric, label in zip(
        axes,
        ("approx_wasserstein", "mmd_squared"),
        ("Approx. Wasserstein distance", r"Biased MMD$^2$"),
    ):
        values = [
            [float(row[metric]) for row in rows if row["method"] == method]
            for method in VALID_METHODS
        ]
        box = axis.boxplot(values, patch_artist=True, widths=0.55)
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        axis.set_xticks(range(1, len(VALID_METHODS) + 1), [METHOD_LABELS[m] for m in VALID_METHODS])
        axis.tick_params(axis="x", rotation=20)
        axis.set_ylabel(label)
        axis.grid(axis="y", color="#E6E6E6", linewidth=0.6)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.metric_samples < 2:
        raise ValueError("metric-samples must be at least two")
    rows = compute_rows(
        args.input_root,
        args.reference_samples,
        metric_samples=args.metric_samples,
        metric_seed=args.metric_seed,
    )
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_root / "gradspace_v2_metrics.csv", rows)
    write_csv(args.output_root / "gradspace_v2_summary.csv", summarise_rows(rows))
    draw_boxplot(rows, args.output_root / "gradspace_v2_boxplot.pdf")
    config = {
        "method_version": METHOD_VERSION,
        "input_root": str(args.input_root),
        "reference_samples": str(args.reference_samples),
        "metric_samples": args.metric_samples,
        "metric_seed": args.metric_seed,
        "mmd_estimator": "biased_nonnegative",
        "bandwidth_rule": "reference_only_median_pairwise_squared_distance",
    }
    (args.output_root / "analysis_config.json").write_text(json.dumps(config, indent=2))
    print(f"wrote {len(rows)} validated metric rows to {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
