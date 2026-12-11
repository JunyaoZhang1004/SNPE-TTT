from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_PROJECT_ROOT = REPO_ROOT
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "fullft_lora_multiseed"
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

_PICKLEABLE_LORA_LINEAR_CLASS = None


def activate_project_package(project_root: Path) -> None:
    package_dir = project_root / "sbi4abm1"
    if not package_dir.is_dir():
        raise FileNotFoundError(f"Cannot find package directory: {package_dir}")
    for name in list(sys.modules):
        if name == "sbi4abm" or name.startswith("sbi4abm."):
            del sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        "sbi4abm",
        package_dir / "__init__.py",
        submodule_search_locations=[str(package_dir)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load sbi4abm package from {package_dir}")
    package = importlib.util.module_from_spec(spec)
    sys.modules["sbi4abm"] = package
    spec.loader.exec_module(package)


def set_all_seeds(seed: int) -> None:
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_obs_tensor(x_np):
    import torch

    x = torch.from_numpy(np.asarray(x_np, dtype=np.float32))
    if x.ndim == 1:
        x = x.unsqueeze(0)
    return x.unsqueeze(-1)


def sim_postprocess(x_np_batch):
    import torch

    x = torch.as_tensor(x_np_batch, dtype=torch.float32)
    if x.ndim in (1, 2):
        x = x.unsqueeze(-1)
    return x


def inject_lora_to_module(module, lora_linear_cls, *, rank: int, alpha: float) -> None:
    import torch.nn as nn

    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, lora_linear_cls(child, r=rank, alpha=alpha))
        else:
            inject_lora_to_module(child, lora_linear_cls, rank=rank, alpha=alpha)


def has_unwrapped_linear(module, lora_linear_cls) -> bool:
    import torch.nn as nn

    if isinstance(module, lora_linear_cls):
        return False
    if isinstance(module, nn.Linear):
        return True
    return any(has_unwrapped_linear(child, lora_linear_cls) for child in module.children())


def build_lora_linear_class():
    global _PICKLEABLE_LORA_LINEAR_CLASS
    if _PICKLEABLE_LORA_LINEAR_CLASS is not None:
        return _PICKLEABLE_LORA_LINEAR_CLASS
    import torch
    import torch.nn as nn

    class LoRALinear(nn.Module):
        def __init__(self, linear_layer: nn.Linear, r: int = 8, alpha: float = 8.0):
            super().__init__()
            self.linear = linear_layer
            for parameter in self.linear.parameters():
                parameter.requires_grad = False
            self.r = int(r)
            self.alpha = float(alpha)
            self.scaling = self.alpha / self.r
            out_features = linear_layer.out_features
            in_features = linear_layer.in_features
            self.lora_A = nn.Parameter(torch.randn(out_features, self.r) * 0.01)
            self.lora_B = nn.Parameter(torch.zeros(self.r, in_features))

        def forward(self, x):
            update = (x @ self.lora_B.t()) @ self.lora_A.t()
            return self.linear(x) + self.scaling * update

    LoRALinear.__name__ = "PickleableLoRALinear"
    LoRALinear.__qualname__ = "PickleableLoRALinear"
    LoRALinear.__module__ = __name__
    globals()["PickleableLoRALinear"] = LoRALinear
    _PICKLEABLE_LORA_LINEAR_CLASS = LoRALinear
    return LoRALinear


def create_density_builders(
    *,
    checkpoint_path: Path,
    lora_rank: int,
    lora_alpha: float,
):
    import torch
    import torch.nn as nn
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
    base_builder, z_score_x = neural.create_density_estimator(embedding_kwargs, "maf")
    checkpoint_state = torch.load(checkpoint_path, map_location="cpu")
    lora_linear_cls = build_lora_linear_class()

    def density_estimator_fullft(batch_theta, batch_x):
        net = base_builder(batch_theta, batch_x)
        net.load_state_dict(checkpoint_state)
        return net

    def density_estimator_lora(batch_theta, batch_x):
        net = base_builder(batch_theta, batch_x)
        net.load_state_dict(checkpoint_state)
        for parameter in net.parameters():
            parameter.requires_grad = False
        inject_lora_to_module(net, lora_linear_cls, rank=lora_rank, alpha=lora_alpha)
        trainable = sum(parameter.numel() for parameter in net.parameters() if parameter.requires_grad)
        if trainable <= 0:
            raise RuntimeError("LoRA injection produced no trainable parameters")
        if has_unwrapped_linear(net, lora_linear_cls):
            raise RuntimeError("LoRA injection left an unwrapped Linear layer")
        return net

    return density_estimator_fullft, density_estimator_lora, z_score_x


def run_method(
    *,
    method: str,
    seed: int,
    density_estimator,
    prior_target,
    simulator_wrapper,
    y_target,
    n_sims: Sequence[int],
    n_posterior_samples: int,
    z_score_x,
    outloc: Path,
) -> dict[str, float | int | str]:
    import torch
    from sbi4abm.inference import neural

    set_all_seeds(seed)
    started = time.perf_counter()
    posteriors, samples = neural.sbi_training(
        simulator=simulator_wrapper,
        prior=prior_target,
        y=y_target,
        method="SNPE",
        density_estimator=density_estimator,
        n_samples=n_posterior_samples,
        n_sims=list(n_sims),
        sim_postprocess=sim_postprocess,
        start=None,
        scale=0.1,
        sampler=None,
        num_workers=1,
        z_score_x=z_score_x,
        outloc=str(outloc),
    )
    posterior = posteriors[-1]
    posterior.set_default_x(y_target)
    with torch.no_grad():
        final_samples = posterior.sample((n_posterior_samples,)).detach().cpu().numpy()
    sample_path = outloc / f"samples_{method}.txt"
    np.savetxt(sample_path, final_samples)
    elapsed = time.perf_counter() - started
    return {
        "seed": seed,
        "method": method,
        "simulation_budget": int(sum(n_sims)),
        "training_seconds": float(elapsed),
        "sample_path": str(sample_path),
        "samples_shape": list(final_samples.shape),
    }


def run_seed(args: argparse.Namespace, seed: int) -> list[dict[str, float | int | str]]:
    import torch
    from sbi4abm.utils import io

    seed_out = args.output_root / f"seed_{seed}"
    seed_out.mkdir(parents=True, exist_ok=True)
    sim_source, prior_source, x_obs_source_np, true_theta_source = io.load_task(args.source_task)
    sim_target, prior_target, x_obs_target_np, true_theta_target = io.load_task(args.target_task)
    y_target = make_obs_tensor(x_obs_target_np)

    def simulator_wrapper(theta_tensor):
        return sim_target(theta_tensor.detach().cpu().numpy())

    fullft_builder, lora_builder, z_score_x = create_density_builders(
        checkpoint_path=args.checkpoint,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
    )
    rows = []
    if "fullft" in args.methods:
        rows.append(
            run_method(
                method="fullft",
                seed=seed,
                density_estimator=fullft_builder,
                prior_target=prior_target,
                simulator_wrapper=simulator_wrapper,
                y_target=y_target.to("cuda" if torch.cuda.is_available() else "cpu"),
                n_sims=args.n_sims,
                n_posterior_samples=args.posterior_samples,
                z_score_x=z_score_x,
                outloc=seed_out,
            )
        )
    if "lora" in args.methods:
        rows.append(
            run_method(
                method="lora",
                seed=seed + 100_000,
                density_estimator=lora_builder,
                prior_target=prior_target,
                simulator_wrapper=simulator_wrapper,
                y_target=y_target.to("cuda" if torch.cuda.is_available() else "cpu"),
                n_sims=args.n_sims,
                n_posterior_samples=args.posterior_samples,
                z_score_x=False,
                outloc=seed_out,
            )
        )
    config = {
        "seed": seed,
        "source_task": args.source_task,
        "target_task": args.target_task,
        "checkpoint": str(args.checkpoint),
        "n_sims": list(args.n_sims),
        "posterior_samples": args.posterior_samples,
        "methods": args.methods,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "true_theta_source": np.asarray(true_theta_source).reshape(-1).tolist(),
        "true_theta_target": np.asarray(true_theta_target).reshape(-1).tolist(),
    }
    with open(seed_out / "config.json", "w") as handle:
        json.dump(config, handle, indent=2)
    with open(seed_out / "run_summary.json", "w") as handle:
        json.dump(rows, handle, indent=2)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FullFT-SNPE and LoRA-SNPE over multiple seeds.")
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--source-task", default="bh_beta120")
    parser.add_argument("--target-task", default="bh_beta60")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--n-sims", type=int, nargs="+", default=[500, 500, 500, 1000])
    parser.add_argument("--posterior-samples", type=int, default=5000)
    parser.add_argument("--methods", choices=["fullft", "lora"], nargs="+", default=["fullft", "lora"])
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=8.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.project_root = args.project_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    if args.checkpoint is None:
        args.checkpoint = args.project_root / "sbi4abm1" / "utils" / "Beta120SNPE" / "bh_beta120_SNPE_posterior_net.pt"
    args.checkpoint = args.checkpoint.expanduser().resolve()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    activate_project_package(args.project_root)
    args.output_root.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for seed in args.seeds:
        all_rows.extend(run_seed(args, seed))
    with open(args.output_root / "training_runs.json", "w") as handle:
        json.dump(all_rows, handle, indent=2)
    print(f"Wrote seed outputs under {args.output_root}")


if __name__ == "__main__":
    main()
