from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from gradspace_v2 import METHOD_VERSION
from gradspace_v2_analysis import posterior_metrics, validate_metadata
from gradspace_v2_runner import validate_bh_samples
from analysis_common import (
    METHODS,
    draw_metric_boxplots,
    paired_tests,
    summarise_rows,
    write_csv,
)


WORKSPACE_ROOT = Path(__file__).resolve().parent
DEFAULT_V2_ROOT = WORKSPACE_ROOT / "outputs" / f"{METHOD_VERSION}-bh-beta60"
DEFAULT_BASELINE_ROOT = WORKSPACE_ROOT / "outputs" / "fullft_lora_multiseed"
DEFAULT_REFERENCE = WORKSPACE_ROOT / "reference" / "gt_beta60_posterior.txt"
DEFAULT_OUTPUT_ROOT = WORKSPACE_ROOT / "outputs" / "bh-analysis"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build common-metric BH manuscript results.")
    parser.add_argument("--v2-root", type=Path, default=DEFAULT_V2_ROOT)
    parser.add_argument("--baseline-root", type=Path, default=DEFAULT_BASELINE_ROOT)
    parser.add_argument("--reference-samples", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--metric-samples", type=int, default=1000)
    parser.add_argument("--metric-seed", type=int, default=90210)
    return parser


def available_complete_seeds(v2_root: Path, baseline_root: Path) -> list[int]:
    seeds: list[int] = []
    for seed_dir in sorted(v2_root.glob("seed_*")):
        if not seed_dir.is_dir():
            continue
        try:
            seed = int(seed_dir.name.split("_", 1)[1])
        except ValueError:
            continue
        baseline_dir = baseline_root / f"seed_{seed}"
        required = [
            baseline_dir / "samples_fullft.txt",
            baseline_dir / "samples_lora.txt",
            seed_dir / "samples_gradspace_ttt_v2.txt",
            seed_dir / "samples_gradspace_pea_v2.txt",
            seed_dir / "gradspace_ttt_v2_metadata.json",
            seed_dir / "gradspace_pea_v2_metadata.json",
        ]
        if all(path.is_file() for path in required):
            seeds.append(seed)
    return seeds


def _load_json(path: Path) -> dict[str, object]:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read valid JSON from {path}: {exc}") from exc


def _training_seconds(root: Path, seed: int, method: str) -> float | str:
    path = root / f"seed_{seed}" / f"{method}_metadata.json"
    if not path.is_file():
        return ""
    value = _load_json(path).get("training_seconds", "")
    return "" if value == "" else float(value)


def compute_rows(
    *, v2_root: Path, baseline_root: Path, reference_path: Path,
    metric_samples: int, metric_seed: int,
) -> list[dict[str, object]]:
    reference = validate_bh_samples(reference_path)
    seeds = available_complete_seeds(v2_root, baseline_root)
    if not seeds:
        raise ValueError("no complete common-seed BH outputs were found")
    rows: list[dict[str, object]] = []
    for seed in seeds:
        paths = {
            "fullft": baseline_root / f"seed_{seed}" / "samples_fullft.txt",
            "lora": baseline_root / f"seed_{seed}" / "samples_lora.txt",
            "gradspace_ttt_v2": v2_root / f"seed_{seed}" / "samples_gradspace_ttt_v2.txt",
            "gradspace_pea_v2": v2_root / f"seed_{seed}" / "samples_gradspace_pea_v2.txt",
        }
        for method in METHODS[2:]:
            metadata = _load_json(v2_root / f"seed_{seed}" / f"{method}_metadata.json")
            validate_metadata(metadata)
            if int(metadata.get("seed", -1)) != seed or metadata.get("method") != method:
                raise ValueError(f"metadata identity mismatch for seed={seed}, method={method}")
        for method, sample_path in paths.items():
            candidate = validate_bh_samples(sample_path)
            metrics = posterior_metrics(
                reference, candidate, metric_samples=metric_samples,
                seed=metric_seed + seed,
            )
            time_root = baseline_root if method in METHODS[:2] else v2_root
            rows.append(
                {
                    "method_version": METHOD_VERSION if method in METHODS[2:] else "validated_baseline",
                    "seed": seed,
                    "method": method,
                    "method_label": {
                        "fullft": "SNPE-TTT",
                        "lora": "SNPE-LoRA",
                        "gradspace_ttt_v2": "GradSubspace-TTT",
                        "gradspace_pea_v2": "GradSubspace-PEA",
                    }[method],
                    "simulation_budget": 2500,
                    "metric_samples": metrics["metric_samples"],
                    "wasserstein": metrics["approx_wasserstein"],
                    "mmd_squared": metrics["mmd_squared"],
                    "bandwidth_squared": metrics["bandwidth_squared"],
                    "training_seconds": _training_seconds(time_root, seed, method),
                    "sample_path": str(sample_path),
                    "reference_path": str(reference_path),
                }
            )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    rows = compute_rows(
        v2_root=args.v2_root,
        baseline_root=args.baseline_root,
        reference_path=args.reference_samples,
        metric_samples=args.metric_samples,
        metric_seed=args.metric_seed,
    )
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_root / "bh_v2_multiseed_metrics.csv", rows)
    write_csv(args.output_root / "bh_v2_multiseed_summary.csv", summarise_rows(rows))
    write_csv(args.output_root / "bh_v2_paired_tests.csv", paired_tests(rows))
    draw_metric_boxplots(rows, args.output_root, "bh_v2")
    config = {
        "method_version": METHOD_VERSION,
        "v2_root": str(args.v2_root),
        "baseline_root": str(args.baseline_root),
        "reference_path": str(args.reference_samples),
        "metric_samples": args.metric_samples,
        "metric_seed": args.metric_seed,
        "wasserstein": "equal_weight_assignment_mean_euclidean_cost",
        "mmd_estimator": "biased_nonnegative_mmd_squared",
        "bandwidth_rule": "reference_only_median_pairwise_squared_distance",
        "multiple_testing": "Holm correction within each metric over three predeclared comparisons",
    }
    (args.output_root / "analysis_config.json").write_text(json.dumps(config, indent=2))
    print(f"wrote {len(rows)} common-metric rows to {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
