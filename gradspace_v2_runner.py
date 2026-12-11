from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from gradspace_v2 import (
    METHOD_VERSION,
    ParameterRegistry,
    ReducedCoordinateAdam,
    SubspaceAudit,
    eligible_layer_plans,
    install_pea_adapters,
)


WORKSPACE_ROOT = Path(__file__).resolve().parent
DEFAULT_PROJECT_ROOT = WORKSPACE_ROOT
DEFAULT_OUTPUT_ROOT = WORKSPACE_ROOT / "outputs" / f"{METHOD_VERSION}-bh-beta60"
DEFAULT_SEEDS = [
    123,
    456,
    789,
    1011,
    1213,
    1415,
    1617,
    1819,
    2021,
    2223,
    2425,
    2627,
    2829,
    3031,
    3233,
    3435,
    3637,
    3839,
    4041,
    4243,
]
VALID_METHODS = ("gradspace_ttt_v2", "gradspace_pea_v2")
EXPECTED_BH_DIM = 4


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run corrected GradSubspace V2 sequential-SNPE experiments."
    )
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--source-task", default="bh_beta120")
    parser.add_argument("--target-task", default="bh_beta60")
    parser.add_argument("--methods", nargs="+", choices=VALID_METHODS, default=list(VALID_METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--n-sims", nargs="+", type=int, default=[500, 500, 500, 1000])
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--basis-batches", type=int, default=4)
    parser.add_argument("--posterior-samples", type=int, default=5000)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--sampler", default=None)
    parser.add_argument("--z-score-x", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def validate_protocol(args: argparse.Namespace) -> None:
    if not args.n_sims or any(value <= 0 for value in args.n_sims):
        raise ValueError("every n-sims value must be positive")
    if args.rank <= 0 or args.basis_batches <= 0:
        raise ValueError("rank and basis batches must be positive")
    if args.posterior_samples <= 0 or args.learning_rate <= 0:
        raise ValueError("posterior-samples and learning-rate must be positive")
    first_round_training_rows = int(0.9 * args.n_sims[0])
    if first_round_training_rows < args.basis_batches:
        raise ValueError(
            "the first round does not provide enough training rows for the requested "
            f"basis batches: {first_round_training_rows} < {args.basis_batches}"
        )


def method_sample_filename(method: str) -> str:
    if method not in VALID_METHODS:
        raise ValueError(f"unknown V2 method: {method}")
    return f"samples_{method}.txt"


def run_directory(output_root: Path, seed: int) -> Path:
    return output_root / f"seed_{seed}"


def activate_project_package(project_root: Path) -> None:
    package_dir = project_root / "sbi4abm1"
    if not package_dir.is_dir():
        raise FileNotFoundError(f"cannot find project package: {package_dir}")
    for name in list(sys.modules):
        if name == "sbi4abm" or name.startswith("sbi4abm."):
            del sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        "sbi4abm",
        package_dir / "__init__.py",
        submodule_search_locations=[str(package_dir)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load package from {package_dir}")
    package = importlib.util.module_from_spec(spec)
    sys.modules["sbi4abm"] = package
    spec.loader.exec_module(package)


def source_checkpoint_path(
    project_root: Path, source_task: str, explicit: Path | None
) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    folders = {
        "bh_beta120": "Beta120SNPE",
        "bh_beta60": "Beta60SNPE",
        "bh_beta60GTC": "Beta60GTCSNPE",
        "bh_beta120GTC": "Beta120GTCSNPE",
    }
    if source_task not in folders:
        raise ValueError(f"no default checkpoint mapping for {source_task!r}")
    return (
        project_root
        / "sbi4abm1"
        / "utils"
        / folders[source_task]
        / f"{source_task}_SNPE_posterior_net.pt"
    )


def set_all_seeds(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_obs_tensor(values):
    import torch

    tensor = torch.as_tensor(np.asarray(values, dtype=np.float32))
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    return tensor.unsqueeze(-1)


def sim_postprocess(values):
    import torch

    tensor = torch.as_tensor(values, dtype=torch.float32)
    if tensor.ndim in (1, 2):
        tensor = tensor.unsqueeze(-1)
    return tensor


def validate_bh_samples(path: Path, expected_rows: int | None = None) -> np.ndarray:
    samples = np.loadtxt(path)
    if samples.ndim == 1:
        samples = samples.reshape(1, -1)
    if samples.ndim != 2 or samples.shape[1] != EXPECTED_BH_DIM:
        raise ValueError(f"{path} must have shape (N, 4), got {samples.shape}")
    if expected_rows is not None and samples.shape[0] != expected_rows:
        raise ValueError(f"{path} expected {expected_rows} rows, got {samples.shape[0]}")
    if not np.isfinite(samples).all():
        raise ValueError(f"{path} contains non-finite values")
    return np.asarray(samples, dtype=np.float64)


def build_density_context(checkpoint_path: Path):
    import torch
    from sbi4abm.inference import neural

    embedding_kwargs = {
        "input_dim": 1,
        "hidden_dim": 32,
        "hidden_out_dim": -1,
        "num_layers": 2,
        "mlp_dims": 16,
        "flavour": "gru",
        "N": -1,
    }
    builder, z_score_x = neural.create_density_estimator(embedding_kwargs, "maf")
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    return builder, state_dict, bool(z_score_x)


@dataclass
class ReducedAdamFactory:
    registry: ParameterRegistry
    audit: SubspaceAudit
    rank: int
    basis_batches: int
    learning_rate: float

    def __call__(self, params, **kwargs):
        options = dict(kwargs)
        options.setdefault("lr", self.learning_rate)
        return ReducedCoordinateAdam(
            params,
            rank=self.rank,
            basis_batches=self.basis_batches,
            audit=self.audit,
            registry=self.registry,
            **options,
        )


def _configure_ttt_network(net, rank: int, registry: ParameterRegistry) -> dict[str, object]:
    plans = eligible_layer_plans(net, rank)
    if not plans:
        raise ValueError("network has no eligible V2 gradient-subspace layers")
    for name, parameter in net.named_parameters():
        parameter.requires_grad = name in plans
    registry.bind(
        (name, parameter)
        for name, parameter in net.named_parameters()
        if name in plans
    )
    return {name: plan.to_dict() for name, plan in plans.items()}


def make_density_estimator(
    *,
    method: str,
    checkpoint_path: Path,
    rank: int,
    basis_batches: int,
    device: str,
    registry: ParameterRegistry,
    audit: SubspaceAudit,
    plan_holder: dict[str, object],
):
    builder, state_dict, _ = build_density_context(checkpoint_path)

    def density_estimator(batch_theta, batch_x):
        net = builder(batch_theta, batch_x)
        net.load_state_dict(state_dict)
        net.to(device)
        theta_device = batch_theta.to(device)
        x_device = batch_x.to(device)
        if method == "gradspace_ttt_v2":
            plan_holder.update(_configure_ttt_network(net, rank, registry))
        elif method == "gradspace_pea_v2":
            plans = eligible_layer_plans(net, rank)
            plan_holder.update({name: plan.to_dict() for name, plan in plans.items()})
            install_pea_adapters(
                net,
                theta_device,
                x_device,
                rank=rank,
                basis_batches=basis_batches,
                audit=audit,
            )
        else:
            raise ValueError(f"unknown method: {method}")
        trainable = sum(parameter.numel() for parameter in net.parameters() if parameter.requires_grad)
        if trainable <= 0:
            raise RuntimeError(f"{method} produced no trainable parameters")
        print(f"[{method}] trainable parameters: {trainable}")
        return net

    return density_estimator


def expected_metadata(args, method: str, seed: int) -> dict[str, object]:
    return {
        "method_version": METHOD_VERSION,
        "method": method,
        "seed": int(seed),
        "source_task": args.source_task,
        "target_task": args.target_task,
        "n_sims": list(args.n_sims),
        "rank": int(args.rank),
        "basis_batches": int(args.basis_batches),
        "posterior_samples": int(args.posterior_samples),
    }


def metadata_matches(metadata: dict[str, object], args, method: str, seed: int) -> bool:
    expected = expected_metadata(args, method, seed)
    return all(metadata.get(key) == value for key, value in expected.items())


def _load_json(path: Path) -> dict[str, object]:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read valid metadata from {path}: {exc}") from exc


def run_method(
    *,
    args: argparse.Namespace,
    method: str,
    seed: int,
    checkpoint_path: Path,
    prior,
    simulator_wrapper,
    y_target,
    z_score_x: bool,
    device: str,
) -> dict[str, object]:
    from sbi4abm.inference import neural

    seed_dir = run_directory(args.output_root, seed)
    seed_dir.mkdir(parents=True, exist_ok=True)
    sample_path = seed_dir / method_sample_filename(method)
    metadata_path = seed_dir / f"{method}_metadata.json"
    if (sample_path.exists() or metadata_path.exists()) and not args.overwrite:
        if not sample_path.exists() or not metadata_path.exists():
            raise ValueError(
                f"incomplete existing run for seed={seed}, method={method}; "
                "use a new output root or pass --overwrite"
            )
        samples = validate_bh_samples(sample_path, args.posterior_samples)
        metadata = _load_json(metadata_path)
        if not metadata_matches(metadata, args, method, seed):
            raise ValueError(
                f"incompatible existing run for seed={seed}, method={method}; "
                "use a new output root or pass --overwrite"
            )
        print(f"[skip] seed={seed} method={method}: validated existing V2 output")
        return {**metadata, "status": "skipped_existing", "samples_shape": list(samples.shape)}

    set_all_seeds(seed)
    registry = ParameterRegistry()
    audit = SubspaceAudit()
    plan_holder: dict[str, object] = {}
    density_estimator = make_density_estimator(
        method=method,
        checkpoint_path=checkpoint_path,
        rank=args.rank,
        basis_batches=args.basis_batches,
        device=device,
        registry=registry,
        audit=audit,
        plan_holder=plan_holder,
    )
    optimizer = None
    optimizer_kwargs = None
    if method == "gradspace_ttt_v2":
        optimizer = ReducedAdamFactory(
            registry=registry,
            audit=audit,
            rank=args.rank,
            basis_batches=args.basis_batches,
            learning_rate=args.learning_rate,
        )
        optimizer_kwargs = {}

    started = time.perf_counter()
    posteriors, samples = neural.sbi_training(
        simulator=simulator_wrapper,
        prior=prior,
        y=y_target,
        method="SNPE",
        density_estimator=density_estimator,
        n_samples=args.posterior_samples,
        n_sims=list(args.n_sims),
        sim_postprocess=sim_postprocess,
        start=None,
        scale=0.1,
        sampler=args.sampler,
        num_workers=args.num_workers,
        z_score_x=z_score_x,
        outloc=None,
        optimizer=optimizer,
        optimizer_kwargs=optimizer_kwargs,
    )
    elapsed = time.perf_counter() - started
    samples_np = samples.detach().cpu().numpy() if hasattr(samples, "detach") else np.asarray(samples)
    np.savetxt(sample_path, samples_np)
    loaded = validate_bh_samples(sample_path, args.posterior_samples)
    metadata = {
        **expected_metadata(args, method, seed),
        "status": "completed",
        "simulation_budget": int(sum(args.n_sims)),
        "learning_rate": args.learning_rate,
        "num_rounds": len(posteriors),
        "training_seconds": elapsed,
        "sample_path": str(sample_path),
        "samples_shape": list(loaded.shape),
        "eligible_layer_plans": plan_holder,
        "subspace_audit": audit.to_dict(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))
    return metadata


def validate_real_inputs(args: argparse.Namespace) -> dict[str, object]:
    import torch
    from sbi4abm.utils import io

    checkpoint = source_checkpoint_path(args.project_root, args.source_task, args.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"cannot find source checkpoint: {checkpoint}")
    _, prior_source, source_obs, _ = io.load_task(args.source_task)
    _, _, target_obs, target_theta = io.load_task(args.target_task)
    builder, state_dict, z_score_default = build_density_context(checkpoint)
    theta_probe = prior_source.sample((8,))
    source_tensor = make_obs_tensor(source_obs)
    x_probe = source_tensor.repeat(8, 1, 1)
    net = builder(theta_probe, x_probe)
    net.load_state_dict(state_dict)
    plans = eligible_layer_plans(net, args.rank)
    if not plans:
        raise ValueError("source network has no eligible V2 layers")
    total_parameters = sum(parameter.numel() for parameter in net.parameters())
    return {
        "checkpoint": checkpoint,
        "source_observation_shape": list(np.asarray(source_obs).shape),
        "target_observation_shape": list(np.asarray(target_obs).shape),
        "target_theta": np.asarray(target_theta).reshape(-1).tolist(),
        "total_parameters": total_parameters,
        "eligible_layer_plans": {name: plan.to_dict() for name, plan in plans.items()},
        "z_score_x_default_from_builder": z_score_default,
    }


def run_experiment(args: argparse.Namespace, validated: dict[str, object]) -> list[dict[str, object]]:
    import torch
    from sbi4abm.utils import io

    simulator, prior, target_obs, target_theta = io.load_task(args.target_task)
    y_target = make_obs_tensor(target_obs)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    y_target = y_target.to(device)

    def simulator_wrapper(theta_tensor):
        return simulator(theta_tensor.detach().cpu().numpy())

    args.output_root.mkdir(parents=True, exist_ok=True)
    config = {
        "method_version": METHOD_VERSION,
        "project_root": str(args.project_root),
        "output_root": str(args.output_root),
        "source_task": args.source_task,
        "target_task": args.target_task,
        "methods": list(args.methods),
        "seeds": list(args.seeds),
        "n_sims": list(args.n_sims),
        "rank": args.rank,
        "basis_batches": args.basis_batches,
        "posterior_samples": args.posterior_samples,
        "learning_rate": args.learning_rate,
        "z_score_x": bool(args.z_score_x),
        "device": device,
        "target_theta": np.asarray(target_theta).reshape(-1).tolist(),
        "validated": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in validated.items()
        },
    }
    (args.output_root / "config.json").write_text(json.dumps(config, indent=2))
    rows: list[dict[str, object]] = []
    for seed in args.seeds:
        for method in args.methods:
            print(f"\n=== {METHOD_VERSION} | seed={seed} | method={method} ===")
            rows.append(
                run_method(
                    args=args,
                    method=method,
                    seed=seed,
                    checkpoint_path=Path(validated["checkpoint"]),
                    prior=prior,
                    simulator_wrapper=simulator_wrapper,
                    y_target=y_target,
                    z_score_x=bool(args.z_score_x),
                    device=device,
                )
            )
            (args.output_root / "training_runs.json").write_text(json.dumps(rows, indent=2))
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    validate_protocol(args)
    activate_project_package(args.project_root)
    validated = validate_real_inputs(args)
    if args.dry_run:
        print(json.dumps({**validated, "status": "validated"}, indent=2, default=str))
        return 0
    rows = run_experiment(args, validated)
    print(f"wrote {len(rows)} V2 run records under {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
